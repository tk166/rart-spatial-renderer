//! `PLAN25 Phase 0` 库化重构硬门禁测试：
//!
//! 1. **热切换引擎 + 替换音轨 + 实时控制面全程零堆分配硬闸**：
//!    在 `RealtimeCallback::fill_interleaved` 触发 30 ms 等功率交叉淡变、归还旧引擎、
//!    以及动态调节音量/静音/暂停/跳转期间，音频回调线程 `allocs == 0 && deallocs == 0`；
//! 2. **交叉淡变波形无阶跃咔哒**：切听点/切声源期间输出平滑连续、无 NaN/爆音；
//! 3. **`SceneRebuildWorker` 后台高频请求合并与旧引擎回收闭环**；
//! 4. **`TrackerHandle` 原子零锁四元数 (`AtomicPose`) + 异步两步点头轴系标定命令闭环**。

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rart_core::bundle::{
    Bundle, Geometry, Manifest, Material, Materials, Poles, Topology, FORMAT_VERSION,
};
use rart_core::hrtf::Map;
use rart_core::pose::math::{Quat, Vec3};
use rart_core::runtime::{pose_channel, PoseStamp};
use rart_spatial::{
    engine_swap_channel, AudioEngine, CalibrationStatus, HotSwapPayload, MultiSourceEngine,
    PitchAxisCalibrationStatus, RealtimeCallback, RealtimeConfig, RealtimeControls, RealtimeStats,
    Scene, SceneRebuildWorker, SceneUpdateRequest, Source, TrackAudio, TrackerConfig, TrackerEvent,
    TrackerProcessor,
};

struct ThreadCountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static DEALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn reset_alloc_counters() {
    ALLOCS.with(|c| c.set(0));
    DEALLOCS.with(|c| c.set(0));
}

fn read_alloc_counters() -> (usize, usize) {
    (ALLOCS.with(|c| c.get()), DEALLOCS.with(|c| c.get()))
}

unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(|c| c.get()) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING.with(|c| c.get()) {
            DEALLOCS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: ThreadCountingAlloc = ThreadCountingAlloc;

fn box_bundle() -> Bundle {
    let (x, y, z) = (5.0f32, 4.0f32, 3.0f32);
    let v = [
        0.0, 0.0, 0.0, x, 0.0, 0.0, x, y, 0.0, 0.0, y, 0.0,
        0.0, 0.0, z, x, 0.0, z, x, y, z, 0.0, y, z,
    ];
    let mut tri: Vec<u32> = vec![
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        3, 2, 6, 3, 6, 7,
        0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2,
    ];
    for c in tri.chunks_exact_mut(3) {
        c.swap(1, 2);
    }
    let mut materials = BTreeMap::new();
    materials.insert(
        "wall".to_string(),
        Material {
            absorption: vec![0.18, 0.20, 0.24, 0.28, 0.32, 0.36],
            scattering: vec![0.15; 6],
            transmission_loss: vec![],
        },
    );
    Bundle {
        manifest: Manifest {
            version: FORMAT_VERSION,
            created_at: "phase0_test".into(),
            generator: "phase0_session".into(),
            files: Default::default(),
            recipe: Default::default(),
        },
        geometry: Geometry {
            vertices: v.to_vec(),
            triangles: tri,
            normals: vec![0.0; 12 * 3],
            patch_ids: vec![0; 12],
            material_ids: vec![0; 12],
        },
        materials: Materials {
            band_centers_hz: vec![125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0],
            materials,
        },
        poles: Poles {
            modes: vec![],
            modes_per_band: Default::default(),
            band_summary: Vec::new(),
            paths: None,
        },
        kernels: None,
        fem_modes: None,
        topology: Topology {
            open_edges: 0,
            nonmanifold_edges: 0,
            degenerate_triangles: 0,
            surface_m2: 2.0 * (x as f64 * y as f64 + y as f64 * z as f64 + x as f64 * z as f64),
            volume_m3: x as f64 * y as f64 * z as f64,
            normals_inward: true,
            mean_absorption: vec![0.25; 6],
        },
    }
}

fn hrtf() -> Map {
    Map::parse(include_bytes!("assets/sadie2_d1_az30_el15.sahrf")).expect("HRTF fixture")
}

fn sine_track(fs: f64, freq_hz: f64, dur_s: f64, amp: f32) -> Vec<f32> {
    let n = (fs * dur_s).round() as usize;
    (0..n)
        .map(|i| amp * (2.0 * std::f64::consts::PI * freq_hz * (i as f64) / fs).sin() as f32)
        .collect()
}

fn scene_1src(listener: [f64; 3], src: [f64; 3]) -> Scene {
    Scene {
        listener,
        sources: vec![Source {
            name: "s0".into(),
            pos: src,
            gain_db: 0.0,
        }],
    }
}

fn scene_2src(listener: [f64; 3]) -> Scene {
    Scene {
        listener,
        sources: vec![
            Source {
                name: "s0".into(),
                pos: [1.0, 1.2, 1.4],
                gain_db: 0.0,
            },
            Source {
                name: "s1".into(),
                pos: [1.2, 2.8, 1.4],
                gain_db: -3.0,
            },
        ],
    }
}

#[test]
fn hot_swap_engine_and_tracks_zero_alloc_and_clickless() {
    let bundle = box_bundle();
    let map = hrtf();
    let fs = map.fs as f64;
    let block = 128usize;

    let s1 = scene_1src([3.5, 2.0, 1.5], [1.2, 1.5, 1.4]);
    let s2 = scene_2src([3.0, 2.2, 1.5]);
    let s3 = scene_1src([2.8, 1.8, 1.5], [1.5, 2.5, 1.4]);

    let eng1 = MultiSourceEngine::new(&bundle, &s1, &map, fs, block).unwrap();
    let eng2 = MultiSourceEngine::new(&bundle, &s2, &map, fs, block).unwrap();
    let eng3 = MultiSourceEngine::new(&bundle, &s3, &map, fs, block).unwrap();

    let (mut pose_tx, pose_rx) = pose_channel(256);
    let (swap_tx, swap_rx) = engine_swap_channel();
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(0.5, true);

    let trk1 = sine_track(fs, 330.0, 1.0, 0.35);
    let trk2_a = sine_track(fs, 330.0, 1.0, 0.25);
    let trk2_b = sine_track(fs, 440.0, 1.0, 0.20);

    let cfg = RealtimeConfig {
        gain: 0.5,
        looping: true,
        ..Default::default()
    };
    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng1),
        pose_rx,
        vec![trk1],
        cfg,
        Arc::clone(&stats),
        Arc::clone(&controls),
        Some(swap_rx),
    );

    // 预分配所有宿主回调与载荷，在开启零分配计数前准备好
    let payload_2 = Box::new(HotSwapPayload::with_tracks(
        AudioEngine::Multi(eng2),
        vec![trk2_a, trk2_b],
    ));
    let payload_3 = Box::new(HotSwapPayload::engine_only(AudioEngine::Multi(eng3)));

    let mut out = vec![0.0f32; 193 * 2]; // 故意用非 2 的幂帧长
    let mut history_l = Vec::with_capacity(4096);

    // 预热 10 帧，建立稳态正弦与混响
    for k in 0..10 {
        let _ = pose_tx.try_push(PoseStamp {
            t_us: k * 4000,
            q: Quat::from_ypr_deg((k as f64) * 1.5, 0.0, 0.0),
        });
        cb.fill_interleaved(&mut out, 2);
    }

    // ── 硬门禁区间 1：发布多声源 + 音轨热切换（30 ms 交叉淡变），验证音频回调零分配 ──
    swap_tx.publish(payload_2);

    reset_alloc_counters();

    let mut max_step_diff = 0.0f32;
    let mut prev_l = out[out.len() - 2];

    for i in 0..25 {
        if i == 5 {
            controls.set_master_gain_db(-4.0);
            controls.set_source_gain_db(1, -6.0);
        }
        if i == 15 {
            controls.set_source_mute(1, true);
        }
        COUNTING.with(|c| c.set(true));
        cb.fill_interleaved(&mut out, 2);
        COUNTING.with(|c| c.set(false));

        for f in out.chunks_exact(2) {
            assert!(f[0].is_finite() && f[1].is_finite(), "交叉淡变产生非有限值");
            let d = (f[0] - prev_l).abs();
            if d > max_step_diff {
                max_step_diff = d;
            }
            prev_l = f[0];
            history_l.push(f[0]);
        }
    }

    let (allocs1, deallocs1) = read_alloc_counters();
    assert_eq!(allocs1, 0, "热切换交叉淡变期间音频回调发生堆分配");
    assert_eq!(deallocs1, 0, "热切换交叉淡变期间音频回调发生堆释放");
    assert_eq!(stats.swaps_completed.load(Ordering::Relaxed), 1, "首次热切换未完成");
    assert!(
        max_step_diff < 0.25,
        "热切换交叉淡变出现明显阶跃咔哒: max_step_diff = {max_step_diff:.4}"
    );
    assert!(
        swap_tx.reclaim_garbage(),
        "音频线程应将旧引擎与旧音轨移交后台垃圾槽释放"
    );

    // ── 硬门禁区间 2：再次仅换引擎（多源 → 单源）+ 暂停/恢复/跳转 ──
    swap_tx.publish(payload_3);
    reset_alloc_counters();

    for i in 0..25 {
        if i == 14 {
            controls.set_playing(false);
        }
        if i == 19 {
            controls.request_seek_sample(1024);
            controls.set_playing(true);
        }
        COUNTING.with(|c| c.set(true));
        cb.fill_interleaved(&mut out, 2);
        COUNTING.with(|c| c.set(false));
    }

    let (allocs2, deallocs2) = read_alloc_counters();
    assert_eq!(allocs2, 0, "二次热切换/暂停恢复期间发生堆分配");
    assert_eq!(deallocs2, 0, "二次热切换/暂停恢复期间发生堆释放");
    assert_eq!(stats.swaps_completed.load(Ordering::Relaxed), 2, "二次热切换未完成");
    assert!(swap_tx.reclaim_garbage(), "二次旧引擎应成功回收");
    assert!(
        history_l.iter().any(|v| v.abs() > 1e-3),
        "输出不应全为静音"
    );
}

#[test]
fn scene_rebuild_worker_coalesces_and_swaps() {
    let bundle = Arc::new(box_bundle());
    let map = Arc::new(hrtf());
    let fs = map.fs as f64;
    let block = 128usize;

    let init_scene = scene_1src([2.0, 2.0, 1.5], [1.0, 1.0, 1.4]);
    let eng0 = MultiSourceEngine::new(&bundle, &init_scene, &map, fs, block).unwrap();

    let (_pose_tx, pose_rx) = pose_channel(64);
    let (swap_tx, swap_rx) = engine_swap_channel();
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(0.5, true);

    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng0),
        pose_rx,
        vec![sine_track(fs, 220.0, 1.0, 0.3)],
        RealtimeConfig {
            gain: 0.5,
            looping: true,
            ..Default::default()
        },
        Arc::clone(&stats),
        controls,
        Some(swap_rx),
    );

    let mut worker = SceneRebuildWorker::spawn(
        Arc::clone(&bundle),
        Arc::clone(&map),
        init_scene,
        vec![],
        fs,
        block,
        swap_tx,
    );

    // 模拟 15 次连续高频拖动听者位置（后台自动合并为最新态，不阻塞）
    for step in 1..=15 {
        let x = 2.0 + 0.1 * step as f64;
        worker
            .request(SceneUpdateRequest::scene_only(
                scene_1src([x, 2.0, 1.5], [1.0, 1.0, 1.4]),
                None,
            ))
            .unwrap();
    }

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut out = vec![0.0f32; 256 * 2];
    while stats.swaps_completed.load(Ordering::Relaxed) < 1 && Instant::now() < deadline {
        cb.fill_interleaved(&mut out, 2);
        std::thread::sleep(Duration::from_millis(5));
    }

    assert!(
        worker.rebuilds_completed() >= 1,
        "后台线程应至少完成一次场景重建"
    );
    assert!(
        worker.last_error().is_none(),
        "后台场景重建不应报错: {:?}",
        worker.last_error()
    );
    assert!(
        stats.swaps_completed.load(Ordering::Relaxed) >= 1,
        "音频回调应在淡变结束后完成热切换"
    );

    // 再提交一次带新音轨的更新
    worker
        .request(SceneUpdateRequest::tracks_only(vec![TrackAudio::new(
            sine_track(fs, 550.0, 0.5, 0.25),
            fs,
        )]))
        .unwrap();
    let target_swaps = stats.swaps_completed.load(Ordering::Relaxed) + 1;
    let deadline2 = Instant::now() + Duration::from_secs(5);
    while stats.swaps_completed.load(Ordering::Relaxed) < target_swaps && Instant::now() < deadline2
    {
        cb.fill_interleaved(&mut out, 2);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        stats.swaps_completed.load(Ordering::Relaxed) >= target_swaps,
        "音轨热替换应顺利完成"
    );
    worker.shutdown();
}

#[test]
fn tracker_handle_atomic_pose_and_two_step_pitch_calibration() {
    let mut cfg = TrackerConfig::default();
    cfg.output_hz = 400.0;
    cfg.recenter_on_start = false;
    cfg.live_3axis_bias_tracking = false;
    let (mut proc, handle) = TrackerProcessor::new(cfg);

    // 真实贴装姿态：任意三维旋转 + 非零三轴陀螺零偏
    let mount_true = Quat::from_ypr_deg(37.0, -12.0, 8.0);
    let inv_mount = mount_true.conj();
    let bias_true: Vec3 = [0.45, -0.30, 0.25];
    let dt_us: u32 = 1000; // 1 kHz 合成流
    let mut head_us: u64 = 0;

    // 1) 启动静止零偏标定
    handle.start_bias_calibration(0.6, false).unwrap();
    let g_head_still: Vec3 = [0.0, 0.0, 1.0];
    let a_sensor_still = inv_mount.rotate(g_head_still);

    for _ in 0..700 {
        head_us += dt_us as u64;
        let _ = proc.process_event(TrackerEvent::RawImu {
            head_us,
            dt_us,
            accel_g: a_sensor_still,
            gyro_dps: bias_true,
            temp_c: Some(26.0),
            host_ns: head_us * 1000,
        });
    }
    let snap1 = handle.snapshot();
    assert!(
        matches!(snap1.calibration_status, CalibrationStatus::Completed { .. }),
        "步骤 1 静止零偏标定应通过，实际: {:?}",
        snap1.calibration_status
    );

    // 2) 启动点头轴系标定：模拟先向前低头 30°（绕 +Y_head 正角速度）再抬回正前方
    handle.start_pitch_axis_calibration().unwrap();
    let total_steps = 800usize;
    let half = total_steps / 2;
    let rate_dps = 75.0; // 0.4 s × 75 dps = 30°
    for i in 0..total_steps {
        head_us += dt_us as u64;
        let (pitch_deg, wy_head) = if i < half {
            let frac = (i as f64 + 0.5) / half as f64;
            (30.0 * frac, rate_dps)
        } else {
            let frac = ((i - half) as f64 + 0.5) / half as f64;
            (30.0 * (1.0 - frac), -rate_dps)
        };
        // 头部低头 pitch_deg 时，世界重力 [0,0,1] 投影到头体系为 [-sin(p), 0, cos(p)]
        let pr = pitch_deg.to_radians();
        let a_head = [-pr.sin(), 0.0, pr.cos()];
        let a_sensor = inv_mount.rotate(a_head);
        let g_sensor_rot = inv_mount.rotate([0.0, wy_head, 0.0]);
        let g_sensor = [
            g_sensor_rot[0] + bias_true[0],
            g_sensor_rot[1] + bias_true[1],
            g_sensor_rot[2] + bias_true[2],
        ];
        let _ = proc.process_event(TrackerEvent::RawImu {
            head_us,
            dt_us,
            accel_g: a_sensor,
            gyro_dps: g_sensor,
            temp_c: Some(26.0),
            host_ns: head_us * 1000,
        });
    }

    handle.finish_pitch_axis_calibration().unwrap();
    proc.drain_commands();
    let snap2 = handle.snapshot();
    match &snap2.pitch_axis_status {
        PitchAxisCalibrationStatus::Completed(res) => {
            assert!(res.accel_sign_agreed, "首拍陀螺与加速度极性必须一致");
            assert!(res.planarity > 0.95, "平面度应接近 1.0");
            // 核验解出的安装旋转与真值误差 < 2°
            let q_est = snap2.calibration.mount_quat();
            let q_err = q_est.mul(mount_true.conj()).normalize();
            let err_deg = 2.0 * q_err.w.abs().clamp(0.0, 1.0).acos().to_degrees();
            assert!(
                err_deg < 2.0,
                "拟合三维安装外参与真值误差过大: {err_deg:.2}° (est={:?}, true={:?})",
                res.mount_ypr_deg,
                mount_true.to_ypr_deg()
            );
        }
        other => panic!("步骤 2 点头轴系标定应成功，实际: {other:?}"),
    }

    // 3) 校验 SetReferenceYawDeg + AtomicPose 零锁直读与快照 quat_wxyz 一致
    handle.set_reference_yaw_deg(90.0).unwrap();
    for _ in 0..40 {
        head_us += dt_us as u64;
        let _ = proc.process_event(TrackerEvent::RawImu {
            head_us,
            dt_us,
            accel_g: a_sensor_still,
            gyro_dps: bias_true,
            temp_c: Some(26.0),
            host_ns: head_us * 1000,
        });
    }
    proc.publish_snapshot();
    let latest = handle.latest_pose();
    let snap3 = handle.snapshot();
    let (yaw_atomic, _, _) = latest.q.to_ypr_deg();
    assert!(
        (yaw_atomic - 90.0).abs() < 2.0,
        "AtomicPose 应反映最新参考偏航 90°，实际 {yaw_atomic:.2}°"
    );
    assert!((snap3.quat_wxyz[0] - latest.q.w).abs() < 1e-6);
    assert!((snap3.reference_yaw_deg - 90.0).abs() < 1e-6);
}

#[test]
fn continuous_movement_three_stage_zero_alloc_and_fdn_never_resets() {
    let fs = 48_000.0;
    let block = 128usize;
    let bundle = box_bundle();
    let map = hrtf();

    // 10 ms 宽带脉冲起振 + 后续静音，确保 60 ms 后仅剩晚期 FDN 混响尾自然衰减
    let mut track = vec![0.0f32; (fs * 1.5) as usize];
    for (i, s) in track.iter_mut().enumerate().take(480) {
        let t = i as f64 / fs;
        *s = (0.4 * (2.0 * std::f64::consts::PI * 620.0 * t).sin()
            + 0.3 * (2.0 * std::f64::consts::PI * 1470.0 * t).sin()) as f32;
    }

    let scene_a = scene_1src([3.0, 2.0, 1.5], [1.2, 2.0, 1.5]);
    let scene_b = scene_1src([3.5, 2.3, 1.5], [1.2, 2.0, 1.5]);

    let eng_a = MultiSourceEngine::new(&bundle, &scene_a, &map, fs, block).unwrap();
    let eng_b = MultiSourceEngine::new(&bundle, &scene_b, &map, fs, block).unwrap();

    let (_pose_tx, pose_rx) = pose_channel(128);
    let (swap_tx, swap_rx) = engine_swap_channel();
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(1.0, false);

    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng_a),
        pose_rx,
        vec![track],
        RealtimeConfig {
            initial_pose: Quat::IDENTITY,
            gain: 1.0,
            looping: false,
            tail_drain_s: 2.0,
            ..RealtimeConfig::default()
        },
        Arc::clone(&stats),
        Arc::clone(&controls),
        Some(swap_rx),
    );

    let mut out = vec![0.0f32; 256 * 2];
    // 先跑 ~90 ms（直达与一阶早反早已过去，此时房间内仅有旺盛的晚期 FDN 混响尾）
    for _ in 0..17 {
        cb.fill_interleaved(&mut out, 2);
    }
    let rms_before = (out.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
        / out.len() as f64)
        .sqrt();
    assert!(
        rms_before > 1e-4,
        "热切换前应存在清晰可测的晚期 FDN 混响尾，实测 rms={rms_before:.3e}"
    );

    // 在混响尾进行中投递同房间位移热切换（100 ms 早反长淡化），并开启零分配硬闸
    let mut payload = Box::new(HotSwapPayload::engine_only(AudioEngine::Multi(eng_b)));
    payload.crossfade_s = 0.100;
    swap_tx.publish(payload);

    reset_alloc_counters();
    COUNTING.with(|c| c.set(true));

    let mut post_rms = [0.0f64; 24];
    for step in 0..24 {
        let u = step as f64 / 23.0;
        controls.set_listener_pos([3.0 + 0.5 * u, 2.0 + 0.3 * u, 1.5]);
        cb.fill_interleaved(&mut out, 2);
        let r = (out.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / out.len() as f64)
            .sqrt();
        post_rms[step] = r;
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = read_alloc_counters();
    assert_eq!(allocs, 0, "三段式连续漫游与状态移交期间音频回调发生堆分配: {allocs}");
    assert_eq!(deallocs, 0, "三段式连续漫游与状态移交期间音频回调发生堆释放: {deallocs}");

    // 关键硬门禁：若 FDN 被冷重置，切入后的前 20 ms 能量会骤跌 > 20 dB；
    // 常驻移交下，刚切换后的 20 ms 内 RMS 应保持在同一衰减包络上（相对切换前跌幅 < 6 dB）。
    let rms_after_early = post_rms[..4].iter().sum::<f64>() / 4.0;
    let drop_db = 20.0 * (rms_after_early / rms_before).max(1e-12).log10();
    assert!(
        drop_db > -6.0,
        "同房间位移热切换后晚期 FDN 混响尾不应抽空跌落：before={rms_before:.3e}, after={rms_after_early:.3e} ({drop_db:+.2} dB)"
    );
    assert!(
        stats.swaps_completed.load(Ordering::Relaxed) >= 1,
        "100 ms 早反长淡化应在 24×256 帧内顺利完成"
    );
    swap_tx.reclaim_garbage();
}

#[test]
fn live_listener_position_pans_direct_sound_continuously_without_rebuild() {
    let fs = 48_000.0;
    let block = 128usize;
    let bundle = box_bundle();
    let map = hrtf();

    // 声源位于 [2.5, 2.0, 1.5]，听者初始朝向 +X（+Y 在左耳，-Y 在右耳）
    let scene = scene_1src([1.5, 2.0, 1.5], [2.5, 2.0, 1.5]);
    let eng = MultiSourceEngine::new(&bundle, &scene, &map, fs, block).unwrap();
    // 采用宽带确定性噪声激励，避免单频 1.2 kHz 正弦在混响小盒内随 FDN 相位产生单点驻波相消
    let n_tr = (fs * 2.0) as usize;
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    let track: Vec<f32> = (0..n_tr)
        .map(|_| {
            prng ^= prng >> 12;
            prng ^= prng << 25;
            prng ^= prng >> 27;
            let u = (prng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
            ((u * 2.0 - 1.0) * 0.25) as f32
        })
        .collect();

    let (_pose_tx, pose_rx) = pose_channel(64);
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(1.0, true);

    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng),
        pose_rx,
        vec![track],
        RealtimeConfig {
            initial_pose: Quat::IDENTITY,
            gain: 1.0,
            looping: true,
            tail_drain_s: 0.5,
            ..RealtimeConfig::default()
        },
        Arc::clone(&stats),
        Arc::clone(&controls),
        None, // 故意不接 swap_rx，纯靠 Layer 1 每块直驱验证连续平动声像！
    );

    let mut out = vec![0.0f32; 256 * 2];
    // 听者在声源右侧 (y=0.9 < 2.0) ⇒ 声源在听者左方 (+Y) ⇒ 左耳能量 > 右耳能量
    controls.set_listener_pos([2.5, 0.9, 1.5]);
    for _ in 0..12 {
        cb.fill_interleaved(&mut out, 2);
    }
    let (mut l_sq_1, mut r_sq_1) = (0.0f64, 0.0f64);
    for ch in out.chunks_exact(2) {
        l_sq_1 += (ch[0] as f64).powi(2);
        r_sq_1 += (ch[1] as f64).powi(2);
    }
    assert!(
        l_sq_1 > r_sq_1 * 1.15,
        "声源在听者左侧时左耳应明显更响：L={l_sq_1:.3e}, R={r_sq_1:.3e}"
    );

    // 不重建引擎，连续平动跨过声源至另一侧 (y=3.1 > 2.0) ⇒ 声源变为在听者右方 (-Y) ⇒ 右耳更响
    reset_alloc_counters();
    COUNTING.with(|c| c.set(true));

    for step in 0..24 {
        let u = (step + 1) as f64 / 24.0;
        controls.set_listener_pos([2.5, 0.9 + 2.2 * u, 1.5]);
        cb.fill_interleaved(&mut out, 2);
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = read_alloc_counters();
    assert_eq!(allocs, 0, "连续更新直达声不应触发堆分配");
    assert_eq!(deallocs, 0, "连续更新直达声不应触发堆释放");

    let (mut l_sq_2, mut r_sq_2) = (0.0f64, 0.0f64);
    for ch in out.chunks_exact(2) {
        l_sq_2 += (ch[0] as f64).powi(2);
        r_sq_2 += (ch[1] as f64).powi(2);
    }
    assert!(
        r_sq_2 > l_sq_2 * 1.15,
        "跨过声源后声源位于听者右侧，右耳应明显更响：L={l_sq_2:.3e}, R={r_sq_2:.3e}"
    );
}

#[test]
fn four_source_line_array_crossover_dsp_is_zero_alloc() {
    use rart_core::render::directivity::Directivity;
    use rart_spatial::{CrossoverFilter, PeqBand, PeqKind, SourceDspSpec};

    let b = box_bundle();
    let map = hrtf();
    let (fs, block) = (48_000.0, 128);
    let scene = Scene {
        listener: [3.2, 1.5, 1.2],
        sources: vec![
            Source { name: "arr_l".into(), pos: [0.6, 0.8, 2.2], gain_db: 0.0 },
            Source { name: "arr_r".into(), pos: [0.6, 2.2, 2.2], gain_db: 0.0 },
            Source { name: "sub_l".into(), pos: [0.6, 0.8, 0.4], gain_db: 0.0 },
            Source { name: "sub_r".into(), pos: [0.6, 2.2, 0.4], gain_db: 0.0 },
        ],
    };
    let omni = Directivity::omni();
    let dirs = [
        (&omni, [1.0, 0.0, 0.0]),
        (&omni, [1.0, 0.0, 0.0]),
        (&omni, [1.0, 0.0, 0.0]),
        (&omni, [1.0, 0.0, 0.0]),
    ];
    let dsp = vec![
        SourceDspSpec {
            crossover: CrossoverFilter::Lr4HighPass(80.0),
            peq: vec![PeqBand { kind: PeqKind::HighShelf, freq_hz: 4000.0, q: 0.707, gain_db: 1.5 }],
            gain_db: 0.0,
            delay_ms: 0.0,
            invert_polarity: false,
        },
        SourceDspSpec {
            crossover: CrossoverFilter::Lr4HighPass(80.0),
            peq: vec![PeqBand { kind: PeqKind::HighShelf, freq_hz: 4000.0, q: 0.707, gain_db: 1.5 }],
            gain_db: 0.0,
            delay_ms: 0.0,
            invert_polarity: false,
        },
        SourceDspSpec {
            crossover: CrossoverFilter::Lr4LowPass(80.0),
            peq: Vec::new(),
            gain_db: 2.0,
            delay_ms: 1.8,
            invert_polarity: false,
        },
        SourceDspSpec {
            crossover: CrossoverFilter::Lr4LowPass(80.0),
            peq: Vec::new(),
            gain_db: 2.0,
            delay_ms: 1.8,
            invert_polarity: false,
        },
    ];

    let eng = MultiSourceEngine::new_with_sources_and_dsp(&b, &scene, &map, fs, block, &dirs, &dsp)
        .expect("4-source DSP engine");
    let (_, pose_rx) = pose_channel(64);
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(1.0, true);
    let trk = sine_track(fs, 220.0, 1.0, 0.25);
    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng),
        pose_rx,
        vec![trk.clone(), trk.clone(), trk.clone(), trk],
        RealtimeConfig { gain: 1.0, looping: true, tail_drain_s: 0.5, ..RealtimeConfig::default() },
        Arc::clone(&stats),
        Arc::clone(&controls),
        None,
    );

    let mut out = vec![0.0f32; 256 * 2];
    cb.fill_interleaved(&mut out, 2); // 预热

    reset_alloc_counters();
    COUNTING.with(|c| c.set(true));
    for _ in 0..16 {
        cb.fill_interleaved(&mut out, 2);
    }
    COUNTING.with(|c| c.set(false));

    let (allocs, deallocs) = read_alloc_counters();
    assert_eq!(allocs, 0, "4 路分频+PEQ+延迟线阵热路径不应堆分配");
    assert_eq!(deallocs, 0, "4 路分频+PEQ+延迟线阵热路径不应堆释放");
    let rms: f64 = (out.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / out.len() as f64).sqrt();
    assert!(rms > 1e-4 && rms.is_finite(), "4 路分频输出应有有效能量: {rms}");
}

#[test]
fn output_upsampler_48k_to_192k_is_zero_alloc_and_preserves_tone() {
    use rart_core::render::directivity::Directivity;

    let b = box_bundle();
    let map = hrtf();
    let (eng_fs, out_fs, block) = (48_000.0, 192_000.0, 128);
    let scene = Scene {
        listener: [3.2, 1.5, 1.2],
        sources: vec![Source { name: "s0".into(), pos: [0.6, 1.5, 1.2], gain_db: 0.0 }],
    };
    let omni = Directivity::omni();
    let eng = MultiSourceEngine::new_with_sources(&b, &scene, &map, eng_fs, block, &[(&omni, [1.0, 0.0, 0.0])])
        .expect("48k engine");
    let (_, pose_rx) = pose_channel(64);
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(1.0, true);
    let trk = sine_track(eng_fs, 1000.0, 1.0, 0.3);
    let mut cb = RealtimeCallback::new_live_with_output_fs(
        AudioEngine::Multi(eng),
        pose_rx,
        vec![trk],
        RealtimeConfig { gain: 1.0, looping: true, tail_drain_s: 0.5, ..RealtimeConfig::default() },
        Arc::clone(&stats),
        Arc::clone(&controls),
        None,
        out_fs,
    );

    let mut out = vec![0.0f32; 512 * 2]; // 512 frames @ 192 kHz = 2.67 ms
    for _ in 0..4 {
        cb.fill_interleaved(&mut out, 2);
    }

    reset_alloc_counters();
    COUNTING.with(|c| c.set(true));
    for _ in 0..16 {
        cb.fill_interleaved(&mut out, 2);
    }
    COUNTING.with(|c| c.set(false));

    let (allocs, deallocs) = read_alloc_counters();
    assert_eq!(allocs, 0, "48->192 kHz 末端升采样热路径不应堆分配");
    assert_eq!(deallocs, 0, "48->192 kHz 末端升采样热路径不应堆释放");
    assert_eq!(stats.last_budget_us.load(Ordering::Relaxed), 2667);
    let rms: f64 = (out.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / out.len() as f64).sqrt();
    assert!(rms > 1e-3 && rms.is_finite(), "48->192 kHz 升采样输出能量异常: {rms}");

    // 验证 1 kHz 主频精确保持在 192 kHz 输出上，无 48 kHz 镜像杂散（Goertzel 能量比 > 40 dB）
    let left: Vec<f64> = out.chunks_exact(2).map(|c| c[0] as f64).collect();
    let tone_energy = |f_hz: f64| -> f64 {
        let w = 2.0 * std::f64::consts::PI * f_hz / out_fs;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &x) in left.iter().enumerate() {
            let win = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / left.len() as f64).cos();
            re += x * win * (w * i as f64).cos();
            im += x * win * (w * i as f64).sin();
        }
        re * re + im * im
    };
    let e_sig = tone_energy(1000.0);
    let e_img = tone_energy(47_000.0) + tone_energy(49_000.0);
    let snr_db = 10.0 * (e_sig / e_img.max(1e-30)).log10();
    assert!(snr_db > 55.0, "48->192 kHz 镜像抑制应 >55 dB，实测 {snr_db:.1} dB");
}
