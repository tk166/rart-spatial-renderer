//! 实时音频回调硬门禁测试（`PLAN22_6 Phase 4` / `PLAN21 §4.1`）：
//!
//! 1. **零堆分配硬闸**：`RealtimeCallback::fill_interleaved` 在非 2 的幂宿主缓冲、
//!    并发无锁 SPSC 头追转动、触发多次 HRTF IR crossfade 期间 `allocs == 0 && deallocs == 0`；
//! 2. **变长回调分块不变性**：任意奇数/非对齐帧长序列与逐块离线渲染逐样本一致；
//! 3. **有限输入 + 混响尾排空**：非循环模式播完干声并排空混响尾后置 `finished`；
//! 4. **重采样精度**：44.1 kHz → 48 kHz 正弦波幅频保真；
//! 5. **JSONL 位姿行解析与默认构建特性门禁**。

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use rart_core::bundle::{
    Bundle, Geometry, Manifest, Material, Materials, Poles, Topology, FORMAT_VERSION,
};
use rart_core::hrtf::Map;
use rart_core::pose::math::Quat;
use rart_core::runtime::{pose_channel, PoseStamp};
use rart_spatial::{
    parse_pose_jsonl_line, resample_mono, BinauralEngine, RealtimeCallback, RealtimeConfig,
    RealtimeStats, Scene,
};

struct ThreadCountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static TL_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TL_DEALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn reset_tl_alloc_counts() {
    TL_ALLOCS.with(|c| c.set(0));
    TL_DEALLOCS.with(|c| c.set(0));
}

fn tl_alloc_counts() -> (usize, usize) {
    (TL_ALLOCS.with(|c| c.get()), TL_DEALLOCS.with(|c| c.get()))
}

unsafe impl GlobalAlloc for ThreadCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(|c| c.get()) {
            TL_ALLOCS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING.with(|c| c.get()) {
            TL_DEALLOCS.with(|c| c.set(c.get() + 1));
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: ThreadCountingAlloc = ThreadCountingAlloc;

fn box_bundle() -> Bundle {
    let (x, y, z) = (4.0f32, 3.0f32, 2.5f32);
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
            absorption: vec![0.15, 0.15, 0.2, 0.25, 0.3, 0.35],
            scattering: vec![0.1; 6],
            transmission_loss: vec![],
        },
    );
    Bundle {
        manifest: Manifest {
            version: FORMAT_VERSION,
            created_at: "test".into(),
            generator: "realtime_callback".into(),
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
            mean_absorption: vec![0.2; 6],
        },
    }
}

fn hrtf() -> Map {
    Map::parse(include_bytes!("assets/sadie2_d1_az30_el15.sahrf")).expect("HRTF fixture")
}

fn make_engine(fs: f64, block: usize) -> BinauralEngine {
    let b = box_bundle();
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s".into(),
            pos: [0.5, 0.5, 0.5],
            gain_db: 0.0,
        }],
    };
    BinauralEngine::new(&b, &scene, &hrtf(), 0, fs, block).expect("engine")
}

fn tone_pcm(n: usize, fs: f64, freq: f64) -> Vec<f32> {
    (0..n)
        .map(|i| 0.25 * (2.0 * std::f64::consts::PI * freq * i as f64 / fs).sin() as f32)
        .collect()
}

#[test]
fn realtime_callback_is_strictly_zero_alloc_under_rotation_and_odd_buffers() {
    let fs = 48000.0;
    let block = 128;
    let eng = make_engine(fs, block);
    let (mut pose_tx, pose_rx) = pose_channel(512);
    let stats = RealtimeStats::new();
    let pcm = tone_pcm(4800, fs, 440.0);
    let cfg = RealtimeConfig {
        pose_buffer_us: 3000,
        max_turn_dps: 800.0,
        initial_pose: Quat::IDENTITY,
        gain: 0.8,
        looping: true,
        tail_drain_s: 0.0,
    };
    let mut cb = RealtimeCallback::new(eng, pose_rx, pcm, cfg, stats.clone());

    // 预热 2 个回调，然后开启线程局部零分配计数
    let mut buf = vec![0.0f32; 512 * 2];
    cb.fill_interleaved(&mut buf[..128 * 2], 2);
    cb.fill_interleaved(&mut buf[..128 * 2], 2);

    // 预先推入一批平滑转动位姿（0° → 90°，每 2 ms 一帧，触发多次 2° IR crossfade）
    for k in 0..200u64 {
        let t_us = k * 2000;
        let yaw = 0.5 * k as f64;
        assert!(pose_tx.try_push(PoseStamp {
            t_us,
            q: Quat::from_ypr_deg(yaw, 0.0, 0.0),
        }));
    }

    let host_sizes = [64usize, 137, 256, 480, 19, 512, 97, 300];
    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));

    let mut energy = 0.0f64;
    for round in 0..6 {
        for &nf in &host_sizes {
            let slice = &mut buf[..nf * 2];
            cb.fill_interleaved(slice, 2);
            for &s in slice.iter() {
                assert!(s.is_finite());
                energy += (s as f64) * (s as f64);
            }
        }
        // 在回调之间再推一批位姿（模拟实时生产者线程持续推流）
        COUNTING.with(|c| c.set(false));
        let base_k = 200 + round * 30;
        for j in 0..30u64 {
            let k = base_k + j;
            let _ = pose_tx.try_push(PoseStamp {
                t_us: k * 2000,
                q: Quat::from_ypr_deg(0.5 * k as f64, 0.0, 0.0),
            });
        }
        COUNTING.with(|c| c.set(true));
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();

    let poses = stats.poses_consumed.load(Ordering::Relaxed);
    let updates = stats.ir_updates.load(Ordering::Relaxed);
    assert_eq!(allocs, 0, "音频回调内发生 {allocs} 次堆分配！");
    assert_eq!(deallocs, 0, "音频回调内发生 {deallocs} 次堆释放！");
    assert!(poses >= 200, "SPSC 位姿应被消费，实际 {poses}");
    assert!(updates >= 5, "转动 90° 应触发多次 IR crossfade，实际 {updates}");
    assert!(energy > 1e-3, "回调输出不应为静音");
}

#[test]
fn multi_source_shared_fdn_is_strictly_zero_alloc_under_rotation() {
    let fs = 48000.0;
    let block = 128;
    let b = box_bundle();
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![
            rart_spatial::Source { name: "s0".into(), pos: [2.0, 2.5, 1.25], gain_db: 0.0 },
            rart_spatial::Source { name: "s1".into(), pos: [2.0, 0.5, 1.25], gain_db: -3.0 },
        ],
    };
    let map = hrtf();
    let mut eng = rart_spatial::MultiSourceEngine::new(&b, &scene, &map, fs, block).unwrap();
    let x0 = tone_pcm(block, fs, 440.0);
    let x1 = tone_pcm(block, fs, 880.0);
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];

    // 预热 2 块后清零计数器，连续旋转 64 块（每块转 3°，触发持续 HRIR crossfade）
    for _ in 0..2 {
        eng.render_block_into(&[&x0, &x1], Quat::IDENTITY, &mut ol, &mut or);
    }

    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));

    let mut energy = 0.0f64;
    for k in 0..64 {
        let q = rart_spatial::StaticPose::yaw_deg(k as f64 * 3.0).0;
        eng.render_block_into(&[&x0, &x1], q, &mut ol, &mut or);
        for i in 0..block {
            energy += (ol[i] as f64).powi(2) + (or[i] as f64).powi(2);
        }
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "MultiSourceEngine 热路径发生 {allocs} 次堆分配！");
    assert_eq!(deallocs, 0, "MultiSourceEngine 热路径发生 {deallocs} 次堆释放！");
    assert!(energy > 1e-3, "MultiSourceEngine 输出不应为静音");
}

#[test]
fn variable_host_buffer_sizes_match_block_render_bit_for_bit() {
    let fs = 48000.0;
    let block = 128;
    let total_frames = 1024;
    let pcm = tone_pcm(total_frames, fs, 600.0);

    // 参考：直接按 128 块调用 BinauralEngine::render_block_into
    let mut ref_eng = make_engine(fs, block);
    let mut ref_interleaved = Vec::with_capacity(total_frames * 2);
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];
    for chunk in pcm.chunks(block) {
        ref_eng.render_block_into(chunk, Quat::IDENTITY, &mut ol, &mut or);
        for i in 0..block {
            ref_interleaved.push(ol[i].clamp(-0.99, 0.99));
            ref_interleaved.push(or[i].clamp(-0.99, 0.99));
        }
    }

    // 待测：用不规则宿主缓冲尺寸拉取同样 1024 帧
    let rt_eng = make_engine(fs, block);
    let (_tx, rx) = pose_channel(32);
    let stats = RealtimeStats::new();
    let cfg = RealtimeConfig {
        gain: 1.0,
        looping: false,
        tail_drain_s: 0.0,
        ..Default::default()
    };
    let mut cb = RealtimeCallback::new(rt_eng, rx, pcm, cfg, stats);
    let chunks = [37usize, 128, 19, 256, 111, 473]; // sum = 1024
    let mut got = Vec::with_capacity(total_frames * 2);
    for &nf in &chunks {
        let mut tmp = vec![0.0f32; nf * 2];
        cb.fill_interleaved(&mut tmp, 2);
        got.extend_from_slice(&tmp);
    }

    assert_eq!(got.len(), ref_interleaved.len());
    let max_diff = got
        .iter()
        .zip(&ref_interleaved)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-7,
        "变长宿主回调与定长块渲染不一致：max_diff = {max_diff}"
    );
}

#[test]
fn non_looping_drains_reverb_tail_then_marks_finished() {
    let fs = 48000.0;
    let eng = make_engine(fs, 128);
    let (_tx, rx) = pose_channel(32);
    let stats = RealtimeStats::new();
    let cfg = RealtimeConfig {
        looping: false,
        tail_drain_s: 0.05, // 2400 样本排空
        ..Default::default()
    };
    let mut cb = RealtimeCallback::new(eng, rx, tone_pcm(512, fs, 500.0), cfg, stats.clone());
    let mut buf = vec![0.0f32; 256 * 2];

    // 前 2 块（512 样本）刚播完干声，仍在排空混响尾，不应 finished
    cb.fill_interleaved(&mut buf, 2);
    cb.fill_interleaved(&mut buf, 2);
    assert!(!stats.is_finished(), "混响尾尚未排空，不应提前结束");

    // 继续拉取约 3000 样本，应完成排空
    for _ in 0..14 {
        cb.fill_interleaved(&mut buf, 2);
    }
    assert!(stats.is_finished(), "干声 + 混响尾排空后应置 finished");
}

#[test]
fn resample_mono_preserves_sine_wave_across_44100_to_48000() {
    let src_fs = 44100.0;
    let dst_fs = 48000.0;
    let f = 1000.0;
    let src = tone_pcm(4410, src_fs, f);
    let dst = resample_mono(&src, src_fs, dst_fs);
    assert_eq!(dst.len(), 4800);
    // 避开首尾各 8 个样本边界，校验与解析 1 kHz 正弦波误差
    let max_err = (16..dst.len() - 16)
        .map(|i| {
            let want = 0.25 * (2.0 * std::f64::consts::PI * f * i as f64 / dst_fs).sin() as f32;
            (dst[i] - want).abs()
        })
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-3, "重采样误差过大: {max_err}");
}

#[test]
fn parse_pose_jsonl_line_validates_format() {
    let s = parse_pose_jsonl_line(r#"{"t_us": 12000, "q": [1.0, 0.0, 0.0, 0.0]}"#).unwrap();
    assert_eq!(s.t_us, 12000);
    assert!(s.q.angle_to(Quat::IDENTITY) < 1e-9);
    assert!(parse_pose_jsonl_line(r#"{"t_us": 1, "q": [1.0, 0.0]}"#).is_err());
}

#[test]
fn yaw_orbit_around_z_pans_left_and_right_ear_energy() {
    // 声源在正前方（中矢面 y=0，距离 0.5 m 在临界距离内）：
    // 绕 +Z 水平转头 +90°（头向左转 ⇒ 声源落右耳）vs -90°（头向右转 ⇒ 声源落左耳）
    let b = box_bundle();
    let scene = Scene {
        listener: [1.5, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "front".into(),
            pos: [2.0, 1.5, 1.25],
            gain_db: 0.0,
        }],
    };
    let fs = 48000.0;
    let block = 128;
    // 用宽带噪声避免单频正弦落在 FDN 梳状峰上造成单点统计偏置
    let mut st = 0x1234_5678u64;
    let pcm: Vec<f32> = (0..8192)
        .map(|_| {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            let u = (st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
            ((u * 2.0 - 1.0) * 0.25) as f32
        })
        .collect();

    let eval_ild_db = |yaw_deg: f64| -> f64 {
        let eng = BinauralEngine::new(&b, &scene, &hrtf(), 0, fs, block).expect("engine");
        let (_tx, rx) = pose_channel(16);
        let stats = RealtimeStats::new();
        let cfg = RealtimeConfig {
            initial_pose: rart_spatial::StaticPose::yaw_deg(yaw_deg).0,
            looping: false,
            tail_drain_s: 0.0,
            ..Default::default()
        };
        let mut cb = RealtimeCallback::new(eng, rx, pcm.clone(), cfg, stats);
        let mut out = vec![0.0f32; 8192 * 2];
        cb.fill_interleaved(&mut out, 2);
        let (mut el, mut er) = (0.0f64, 0.0f64);
        for f in out.chunks_exact(2).skip(256) {
            el += (f[0] as f64).powi(2);
            er += (f[1] as f64).powi(2);
        }
        10.0 * (el / er.max(1e-30)).log10()
    };

    let ild_center = eval_ild_db(0.0);
    let ild_left_turn = eval_ild_db(90.0);   // 头左转 +90° ⇒ 声源在右侧 ⇒ 右耳更响（L/R < 0 dB）
    let ild_right_turn = eval_ild_db(-90.0); // 头右转 -90° ⇒ 声源在左侧 ⇒ 左耳更响（L/R > 0 dB）
    println!("宽带 ILD：yaw=0° {ild_center:+.2} dB | yaw=+90° {ild_left_turn:+.2} dB | yaw=-90° {ild_right_turn:+.2} dB");
    assert!(ild_center.abs() < 1.5, "正前声源左右应基本平衡，实际 {ild_center:+.2} dB");
    assert!(
        ild_left_turn < -3.0 && ild_right_turn > 3.0,
        "水平转头未产生左右耳头影声像移动：yaw+90 ILD={ild_left_turn:+.2} dB, yaw-90 ILD={ild_right_turn:+.2} dB"
    );
}

#[cfg(not(feature = "realtime"))]
#[test]
fn play_subcommand_without_realtime_feature_exits_2_with_hint() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rart-spatial"))
        .arg("play")
        .output()
        .expect("run rart-spatial play");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("--features realtime"),
        "expected feature hint, got: {stderr}"
    );
}

/// **Phase A 门禁 (`S-P0-3`)**：外部 IMU 使用非零 Unix Epoch 时间戳且存在 +100 ppm 晶振漂移时，
/// 音频回调时钟同步器必须零分配锚定并准确追踪旋转姿态，不出现永久滞后或失锁。
#[test]
fn clock_sync_tracks_nonzero_imu_epoch_and_drift_zero_alloc() {
    let fs = 48000.0;
    let block = 128;
    let eng = make_engine(fs, block);
    let (mut pose_tx, pose_rx) = pose_channel(512);
    let stats = RealtimeStats::new();
    let pcm = tone_pcm(48000, fs, 440.0);
    let cfg = RealtimeConfig {
        pose_buffer_us: 3000,
        max_turn_dps: 800.0,
        initial_pose: Quat::IDENTITY,
        gain: 0.8,
        looping: true,
        tail_drain_s: 0.0,
    };
    let mut cb = RealtimeCallback::new(eng, pose_rx, pcm, cfg, stats);

    // 模拟 Unix epoch 微秒起点（1.7e15 µs）+ 90°/s 旋转 + +100 ppm 晶振漂移
    let epoch_us: u64 = 1_700_000_000_000_000;
    let dps = 90.0f64;
    let mut buf = vec![0.0f32; block * 2];

    // 预热 2 块（发送初始 IMU 帧完成锚定）
    for k in 0..2usize {
        let t_audio_us = ((k * block) as f64 / fs * 1e6).round() as u64;
        let t_imu = epoch_us + t_audio_us;
        assert!(pose_tx.try_push(PoseStamp {
            t_us: t_imu,
            q: Quat::from_ypr_deg(dps * (t_audio_us as f64 * 1e-6), 0.0, 0.0),
        }));
        cb.fill_interleaved(&mut buf, 2);
    }

    // 开启硬零分配监测，推进 0.5 秒（~188 块），IMU 时钟比音频时钟快 +100 ppm
    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));

    let total_blocks = 188usize;
    for k in 2..total_blocks {
        let t_audio_us = ((k * block) as f64 / fs * 1e6).round() as u64;
        let t_imu = epoch_us + ((t_audio_us as f64) * 1.0001).round() as u64;
        let yaw = dps * (t_audio_us as f64 * 1e-6);
        assert!(pose_tx.try_push(PoseStamp {
            t_us: t_imu,
            q: Quat::from_ypr_deg(yaw, 0.0, 0.0),
        }));
        cb.fill_interleaved(&mut buf, 2);
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "时钟同步热路径发生了 {allocs} 次堆分配");
    assert_eq!(deallocs, 0, "时钟同步热路径发生了 {deallocs} 次堆释放");

    // 0.5 s 时理论旋转约 45°（扣 3 ms buffer ≈ 44.7°）；未锚定旧代码会卡在 0°！
    let expected_s = ((total_blocks - 1) * block) as f64 / fs - 0.003;
    let expected_q = Quat::from_ypr_deg(dps * expected_s, 0.0, 0.0);
    let err_deg = cb.current_pose().angle_to(expected_q);
    println!("Epoch IMU +100ppm 漂移追踪：角度误差 {err_deg:.2}°（预期 < 2.0°）");
    assert!(
        err_deg < 2.0,
        "非零 IMU 时间戳未正确锚定/同步：误差 {err_deg:.2}°"
    );
}

#[test]
fn rp2040_real_capture_through_tracker_to_callback_is_zero_alloc() {
    use std::path::Path;
    use std::time::Duration;
    use rart_spatial::{
        open_backend, BackendConfig, CalibrationStatus, TrackerConfig, TrackerProcessor,
    };

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rart-core/tests/fixtures/link_1600hz_3mbaud.bin");
    assert!(
        fixture.exists(),
        "缺少实板抓包测试固件 {}",
        fixture.display()
    );

    let mut tcfg = TrackerConfig {
        backend: BackendConfig::Rp2040Bin {
            path: fixture.to_string_lossy().into_owned(),
            realtime_pacing: false,
        },
        output_hz: 400.0,
        startup_bias_cal_s: Some(0.5),
        ..Default::default()
    };
    tcfg.calibration.mount_ypr_deg = [0.0, 5.0, -3.0];

    let mut backend = open_backend(&tcfg.backend).expect("open Rp2040BinBackend");
    let (mut proc, handle) = TrackerProcessor::new(tcfg);

    let fs = 48000.0;
    let block = 128;
    let eng = make_engine(fs, block);
    let (mut pose_tx, pose_rx) = pose_channel(512);
    let stats = RealtimeStats::new();
    let pcm = tone_pcm(48000, fs, 440.0);
    let cfg = RealtimeConfig {
        pose_buffer_us: 3000,
        max_turn_dps: 800.0,
        initial_pose: Quat::IDENTITY,
        gain: 0.8,
        looping: true,
        tail_drain_s: 0.0,
    };
    let mut cb = RealtimeCallback::new(eng, pose_rx, pcm, cfg, stats.clone());
    let mut buf = vec![0.0f32; block * 2];

    // 预热 2 个音频回调
    cb.fill_interleaved(&mut buf, 2);
    cb.fill_interleaved(&mut buf, 2);

    let mut events = Vec::with_capacity(64);
    let mut recentered = false;
    let mut total_audio_calls = 0usize;
    let mut max_allocs = 0usize;
    let mut max_deallocs = 0usize;

    while backend
        .poll(Duration::from_millis(10), &mut events)
        .expect("poll bin")
    {
        let mut pushed_now = 0usize;
        for ev in events.drain(..) {
            if let Some(stamp) = proc.process_event(ev) {
                let _ = pose_tx.try_push(stamp);
                pushed_now += 1;
            }
        }
        if !recentered && proc.last_mode().is_some() {
            handle.recenter().expect("send recenter");
            recentered = true;
        }
        if pushed_now > 0 {
            reset_tl_alloc_counts();
            COUNTING.with(|c| c.set(true));
            cb.fill_interleaved(&mut buf, 2);
            COUNTING.with(|c| c.set(false));
            let (a, d) = tl_alloc_counts();
            max_allocs = max_allocs.max(a);
            max_deallocs = max_deallocs.max(d);
            total_audio_calls += 1;
        }
    }

    assert_eq!(max_allocs, 0, "RP2040 实时回调路径发生堆分配");
    assert_eq!(max_deallocs, 0, "RP2040 实时回调路径发生堆释放");
    assert!(total_audio_calls >= 50, "应驱动至少 50 次音频回调，实际 {total_audio_calls}");

    let snap = handle.snapshot();
    assert_eq!(snap.telemetry.bad_crc, 0, "实板抓包不应出现 CRC 错帧");
    assert!(snap.poses_emitted > 500, "应产出节流后 ~400 Hz 位姿，实际 {}", snap.poses_emitted);
    assert!(snap.recenter_count >= 1, "GUI/Handle 重锚应生效");
    assert!(
        matches!(snap.calibration_status, CalibrationStatus::Completed { .. }),
        "启动 0.5 s 静止零偏校准应在 10 s 实板抓包上完成，实际 {:?}",
        snap.calibration_status
    );
    assert!(
        stats.poses_consumed.load(Ordering::Relaxed) >= 100,
        "音频线程应消费到真实 IMU 位姿"
    );

    // 验证断流 tick 保护（P1-2，验证硬件任意开机时基与静默时长解耦）
    let stale_out = proc
        .tick_silence(200.0)
        .expect("tick_silence should transition to Frozen");
    assert!(
        matches!(stale_out.mode, rart_core::pose::mode::TrackMode::Frozen),
        "长时间断流后 tick_silence 应切入 Frozen，实际 {:?}",
        stale_out.mode
    );
}

#[test]
fn airpods_fused_jsonl_through_tracker_with_mount_and_recenter() {
    use rart_spatial::{parse_tracker_jsonl_line, TrackerConfig, TrackerProcessor};

    let mut tcfg = TrackerConfig::default();
    tcfg.output_hz = 1000.0;
    tcfg.calibration.mount_ypr_deg = [0.0, 0.0, 0.0];
    let (mut proc, handle) = TrackerProcessor::new(tcfg);

    let q30 = Quat::from_ypr_deg(30.0, 0.0, 0.0);
    // 首帧建立基准（ModeSelector 契约首帧 STATIC），次帧进入 TRACKING 并输出 30°
    let line0 = format!(
        r#"{{"t_us":5000,"q":[{},{},{},{}]}}"#,
        q30.w, q30.x, q30.y, q30.z
    );
    let _ = proc.process_event(parse_tracker_jsonl_line(&line0, 5_000, 5_000_000).unwrap());

    let line1 = format!(
        r#"{{"t_us":10000,"q":[{},{},{},{}]}}"#,
        q30.w, q30.x, q30.y, q30.z
    );
    let ev1 = parse_tracker_jsonl_line(&line1, 10_000, 10_000_000).expect("parse fused jsonl");
    let st1 = proc.process_event(ev1).expect("emit pose 1");
    let (yaw1, _, _) = st1.q.to_ypr_deg();
    assert!((yaw1 - 30.0).abs() < 0.2, "初始偏航应为 30°，实际 {yaw1:.2}°");

    // 经开放 JSONL 控制命令触发一键重锚（模拟 AirPods / GUI 归零）
    let ev_cmd = parse_tracker_jsonl_line(r#"{"cmd":"recenter"}"#, 15_000, 15_000_000)
        .expect("parse cmd");
    let _ = proc.process_event(ev_cmd);

    let line2 = format!(
        r#"{{"t_us":20000,"q":[{},{},{},{}]}}"#,
        q30.w, q30.x, q30.y, q30.z
    );
    let ev2 = parse_tracker_jsonl_line(&line2, 20_000, 20_000_000).expect("parse fused jsonl 2");
    let st2 = proc.process_event(ev2).expect("emit pose 2");
    let (yaw2, _, _) = st2.q.to_ypr_deg();
    assert!(yaw2.abs() < 0.2, "recenter 后同方向应归零为 0°，实际 {yaw2:.2}°");

    let snap = handle.snapshot();
    assert_eq!(snap.recenter_count, 1);
    assert_eq!(snap.mode, "TRACKING");
}

#[test]
fn clock_sync_recovers_from_1s_deadzone_step_and_timestamp_rewind_zero_alloc() {
    let fs = 48000.0;
    let block = 128;
    let eng = make_engine(fs, block);
    let (mut pose_tx, pose_rx) = pose_channel(512);
    let stats = RealtimeStats::new();
    let pcm = tone_pcm(48000, fs, 440.0);
    let cfg = RealtimeConfig {
        pose_buffer_us: 3000,
        max_turn_dps: 800.0,
        initial_pose: Quat::IDENTITY,
        gain: 0.8,
        looping: true,
        tail_drain_s: 0.0,
    };
    let mut cb = RealtimeCallback::new(eng, pose_rx, pcm, cfg, stats);
    let mut buf = vec![0.0f32; block * 2];

    // 预热并在 t = 10_000_000 µs 建立初始锚定
    let mut t_imu = 10_000_000u64;
    for _ in 0..4 {
        t_imu += 2667;
        assert!(pose_tx.try_push(PoseStamp {
            t_us: t_imu,
            q: Quat::from_ypr_deg(10.0, 0.0, 0.0),
        }));
        cb.fill_interleaved(&mut buf, 2);
    }

    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));

    // 1) 注入 +1.0 s 偏移（恰好落入旧代码 [0.5 s, 2.0 s] 永久失锁死区）并转头到 +60°
    t_imu += 1_000_000;
    for _ in 0..20 {
        t_imu += 2667;
        let _ = pose_tx.try_push(PoseStamp {
            t_us: t_imu,
            q: Quat::from_ypr_deg(60.0, 0.0, 0.0),
        });
        cb.fill_interleaved(&mut buf, 2);
    }
    let err_1s = cb.current_pose().angle_to(Quat::from_ypr_deg(60.0, 0.0, 0.0));

    // 2) 注入时间戳倒退归零（模拟外部源重启 t_us=0）并转头到 -45°
    t_imu = 10_000;
    for _ in 0..40 {
        t_imu += 2667;
        let _ = pose_tx.try_push(PoseStamp {
            t_us: t_imu,
            q: Quat::from_ypr_deg(-45.0, 0.0, 0.0),
        });
        cb.fill_interleaved(&mut buf, 2);
    }
    let err_rewind = cb.current_pose().angle_to(Quat::from_ypr_deg(-45.0, 0.0, 0.0));

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "时钟重锚/倒退恢复期间发生堆分配");
    assert_eq!(deallocs, 0, "时钟重锚/倒退恢复期间发生堆释放");
    assert!(err_1s < 2.0, "1.0 s 死区跳变应恢复锁相跟踪 +60°，实测误差 {err_1s:.2}°");
    assert!(err_rewind < 2.0, "时间戳归零倒退应清空队列并跟踪 -45°，实测误差 {err_rewind:.2}°");
}

#[test]
fn listener_snapshots_are_coherent_with_multiple_writers() {
    let controls = rart_spatial::RealtimeControls::new(1.0, false);
    assert_eq!(controls.listener_pos(), None);
    let barrier = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        for sign in [-1.0, 1.0] {
            let (c, start) = (&controls, &barrier);
            scope.spawn(move || {
                start.wait();
                for i in 1..50001 {
                    let x = sign * i as f64;
                    c.set_listener_pos([x, -x, x * 2.0]);
                }
            });
        }
        barrier.wait();
        for _ in 0..100000 {
            if let Some([x, y, z]) = controls.listener_pos() {
                assert_eq!((y, z), (-x, x * 2.0));
            }
        }
    });
    let last = controls.listener_pos().unwrap();
    controls.set_listener_pos([f64::NAN; 3]);
    assert_eq!(controls.listener_pos(), Some(last));
}

#[test]
fn moving_foa_snapshot_swap_is_zero_alloc_and_near_gain_is_stable() {
    use rart_core::render::directivity::Directivity;
    use rart_spatial::{MultiSourceEngine, RenderProfile, RoomAcousticsCache, Source};
    let bundle = box_bundle();
    let cache = RoomAcousticsCache::new(&bundle).unwrap();
    let scene = Scene {
        listener: [2.0, 1.4, 1.25],
        sources: vec![
            Source { name: "a".into(), pos: [2.0, 1.3, 1.25], gain_db: 0.0 },
            Source { name: "b".into(), pos: [2.0, 1.7, 1.25], gain_db: 0.0 },
        ],
    };
    let omni = Directivity::omni();
    let map = hrtf();
    let build = || MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
        &bundle, &cache, &scene, &map, 48000.0, 128, &[(&omni, [1., 0., 0.]); 2],
        &[], Quat::IDENTITY, RenderProfile::wasm_optimized(),
    ).unwrap();
    let mut engine = build();
    let mut reference = build();
    engine.update_listener_live(scene.listener);
    let x = tone_pcm(128, 48000., 440.);
    let (mut l, mut r, mut a, mut b) = ([0.; 128], [0.; 128], [0.; 128], [0.; 128]);
    for _ in 0..8 {
        engine.render_block_into(&[&x, &x], Quat::IDENTITY, &mut l, &mut r);
        reference.render_block_into(&[&x, &x], Quat::IDENTITY, &mut a, &mut b);
        for (u, v) in l.iter().chain(&r).zip(a.iter().chain(&b)) {
            assert!((u - v).abs() < 1e-5);
        }
    }
    let snap = engine.compute_early_move_snapshot(&cache, scene.listener);
    assert!(snap.sources_early.iter().all(|list| !list.is_empty()));
    let mut oversized = snap.clone();
    oversized.sources_early[1].resize(1000, snap.sources_early[1][0].clone());
    assert!(!engine.apply_early_move_snapshot(&oversized, 0.01));
    assert!(!engine.is_early_fading());
    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));
    for listener in [[2., 1.6, 1.25], scene.listener] {
        engine.update_listener_live(listener);
        assert!(engine.apply_early_move_snapshot(&snap, 0.01));
        assert!(engine.is_early_fading());
        for _ in 0..20 {
            engine.render_block_into(&[&x, &x], Quat::IDENTITY, &mut l, &mut r);
        }
        assert!(!engine.is_early_fading());
    }
    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0);
    assert_eq!(deallocs, 0);
    assert!(l.iter().chain(&r).all(|s| s.is_finite()));
}

/// **Phase 1A 硬门禁**：12 声源（7.1.4）@ 48 kHz 零堆分配 + 实时 CPU 负载校验（同时覆盖音轨回放与实时虚拟声卡捕获路由模式）。
#[test]
fn twelve_source_7_1_4_48khz_zero_alloc_and_rt_cpu_budget_track_and_live_input() {
    use std::sync::Arc;
    use std::time::Instant;

    use rart_core::render::directivity::Directivity;
    use rart_spatial::{
        live_input_channel, live_input_swap_channel, AudioEngine, CrossoverFilter,
        EarlySpatialMode, MultiSourceEngine, RealtimeControls, RenderProfile, RoomAcousticsCache,
        Source, SourceDspSpec, MAX_LIVE_SOURCES,
    };

    assert_eq!(MAX_LIVE_SOURCES, 24);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let p4 = RenderProfile::adaptive(4);
        assert_eq!(p4.early_mode, EarlySpatialMode::PerReflectionHrtf);
        assert!(!p4.sub_fast_path);
        let p5 = RenderProfile::adaptive(5);
        assert_eq!(p5.early_mode, EarlySpatialMode::FoAmbisonics);
        assert!(p5.sub_fast_path);
    }

    let fs = 48_000.0;
    let block = 128usize;
    let bundle = box_bundle();
    let cache = RoomAcousticsCache::new(&bundle).unwrap();
    let map = hrtf();

    // 7.1.4 布局（12 声源：L, R, C, LFE, Ls, Rs, Lrs, Rrs, Ltf, Rtf, Ltr, Rtr）
    let scene = Scene {
        listener: [2.0, 1.5, 1.2],
        sources: vec![
            Source { name: "L".into(), pos: [3.2, 2.2, 1.2], gain_db: 0.0 },
            Source { name: "R".into(), pos: [3.2, 0.8, 1.2], gain_db: 0.0 },
            Source { name: "C".into(), pos: [3.3, 1.5, 1.2], gain_db: 0.0 },
            Source { name: "LFE".into(), pos: [3.2, 1.5, 0.35], gain_db: 0.0 },
            Source { name: "Ls".into(), pos: [2.0, 2.6, 1.2], gain_db: 0.0 },
            Source { name: "Rs".into(), pos: [2.0, 0.4, 1.2], gain_db: 0.0 },
            Source { name: "Lrs".into(), pos: [0.8, 2.3, 1.2], gain_db: 0.0 },
            Source { name: "Rrs".into(), pos: [0.8, 0.7, 1.2], gain_db: 0.0 },
            Source { name: "Ltf".into(), pos: [2.7, 2.2, 2.2], gain_db: 0.0 },
            Source { name: "Rtf".into(), pos: [2.7, 0.8, 2.2], gain_db: 0.0 },
            Source { name: "Ltr".into(), pos: [1.3, 2.2, 2.2], gain_db: 0.0 },
            Source { name: "Rtr".into(), pos: [1.3, 0.8, 2.2], gain_db: 0.0 },
        ],
    };
    let n_src = scene.sources.len();
    assert_eq!(n_src, 12);

    let omni = Directivity::omni();
    let dirs: Vec<(&Directivity, [f64; 3])> = vec![(&omni, [-1.0, 0.0, 0.0]); n_src];
    let mut dsp_specs = vec![SourceDspSpec::bypass(); n_src];
    dsp_specs[3].crossover = CrossoverFilter::Lr4LowPass(120.0); // LFE 启用超低快路径

    let eng = MultiSourceEngine::new_with_cache_dsp_and_pose(
        &bundle,
        &cache,
        &scene,
        &map,
        fs,
        block,
        &dirs,
        &dsp_specs,
        Quat::IDENTITY,
    )
    .expect("build 12-source 7.1.4 engine");
    assert_eq!(
        eng.profile.early_mode,
        EarlySpatialMode::FoAmbisonics,
        "12 声源自适应档位应自动启用共享 FOA 早反"
    );
    assert!(eng.profile.sub_fast_path, "12 声源自适应档位应开启超低快路径");

    let tracks: Vec<Vec<f32>> = (0..n_src)
        .map(|i| tone_pcm(4800, fs, 180.0 + 90.0 * i as f64))
        .collect();
    let (mut pose_tx, pose_rx) = pose_channel(512);
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(0.4, true);
    let (live_tx, live_rx) = live_input_swap_channel();

    let cfg = RealtimeConfig {
        pose_buffer_us: 3000,
        max_turn_dps: 800.0,
        initial_pose: Quat::IDENTITY,
        gain: 0.4,
        looping: true,
        tail_drain_s: 0.0,
    };
    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng),
        pose_rx,
        tracks,
        cfg,
        Arc::clone(&stats),
        Arc::clone(&controls),
        None,
    )
    .with_live_input_rx(live_rx);

    let mut out = vec![0.0f32; block * 2];
    // 预热 4 块
    for _ in 0..4 {
        cb.fill_interleaved(&mut out, 2);
    }

    // ── A) 12 声源音轨播放模式：零分配 + RT CPU ──
    for k in 0..120u64 {
        let _ = pose_tx.try_push(PoseStamp {
            t_us: k * 2667,
            q: Quat::from_ypr_deg((k as f64) * 0.4, 0.0, 0.0),
        });
    }

    let n_blocks = 120usize;
    let audio_dur_s = (n_blocks * block) as f64 / fs;
    reset_tl_alloc_counts();
    let t_track = Instant::now();
    COUNTING.with(|c| c.set(true));

    let mut energy_track = 0.0f64;
    for _ in 0..n_blocks {
        cb.fill_interleaved(&mut out, 2);
        for &s in &out {
            assert!(s.is_finite());
            energy_track += (s as f64) * (s as f64);
        }
    }

    COUNTING.with(|c| c.set(false));
    let track_cpu_pct = t_track.elapsed().as_secs_f64() / audio_dur_s * 100.0;
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "12 声源音轨播放回调发生堆分配");
    assert_eq!(deallocs, 0, "12 声源音轨播放回调发生堆释放");
    assert!(energy_track > 1e-3, "12 声源音轨输出不应静音");

    // ── B) 12 声源实时输入捕获 + 无锁热挂接 + 路由矩阵：零分配 + RT CPU ──
    let (mut live_prod, live_cons) = live_input_channel(n_src, fs, fs).unwrap();
    let live_stats = Arc::clone(live_cons.stats());

    // 构造 12 路交错输入块并预填至目标水位（1024 帧）
    let chunk_frames = 128usize;
    let mut in_interleaved = vec![0.0f32; chunk_frames * n_src];
    let mut sample_cursor = 0usize;
    let fill_chunk = |buf: &mut [f32], start: &mut usize| {
        for f in 0..chunk_frames {
            let t = (*start + f) as f64 / fs;
            for ch in 0..n_src {
                let freq = 220.0 + 75.0 * ch as f64;
                buf[f * n_src + ch] =
                    (0.15 * (2.0 * std::f64::consts::PI * freq * t).sin()) as f32;
            }
        }
        *start += chunk_frames;
    };
    for _ in 0..9 {
        fill_chunk(&mut in_interleaved, &mut sample_cursor);
        assert_eq!(live_prod.push_interleaved(&in_interleaved), chunk_frames);
    }

    // 预生成 12 路交错输入块表（不将测试正弦发生器的 sin() 算力计入音频回调 RT CPU）
    let mut pregen_chunks: Vec<Vec<f32>> = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        let mut buf = vec![0.0f32; chunk_frames * n_src];
        fill_chunk(&mut buf, &mut sample_cursor);
        pregen_chunks.push(buf);
    }

    // 验证自定义通道路由（交换 L/R 通道并静音 LFE 外的测试路后再恢复）
    controls.set_channel_route(0, Some(1));
    controls.set_channel_route(1, Some(0));
    assert_eq!(controls.channel_route(0), Some(1));
    assert_eq!(controls.channel_route(1), Some(0));

    // 无锁挂接实时输入消费者（在开启零分配计数前发布，由回调内零分配/零释放完成交换）
    live_tx.attach(live_cons);
    controls.set_live_input_enabled(true);

    reset_tl_alloc_counts();
    let t_live = Instant::now();
    COUNTING.with(|c| c.set(true));

    let mut energy_live = 0.0f64;
    for chunk in &pregen_chunks {
        live_prod.push_interleaved(chunk);
        cb.fill_interleaved(&mut out, 2);
        for &s in &out {
            assert!(s.is_finite());
            energy_live += (s as f64) * (s as f64);
        }
    }

    COUNTING.with(|c| c.set(false));
    let live_cpu_pct = t_live.elapsed().as_secs_f64() / audio_dur_s * 100.0;
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "12 声源实时输入热挂接与拉流发生堆分配");
    assert_eq!(deallocs, 0, "12 声源实时输入热挂接与拉流发生堆释放");
    assert!(energy_live > 1e-3, "12 声源实时输入输出不应静音");
    assert_eq!(live_stats.underruns.load(Ordering::Relaxed), 0);
    assert_eq!(live_stats.overruns.load(Ordering::Relaxed), 0);

    // 验证运行期无锁卸载实时输入也严格零分配/零释放（旧消费者由后台 reclaim_garbage 释放）
    live_tx.detach();
    controls.set_live_input_enabled(false);
    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));
    cb.fill_interleaved(&mut out, 2);
    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "实时输入热卸载回调发生堆分配");
    assert_eq!(deallocs, 0, "实时输入热卸载回调发生堆释放");
    assert!(live_tx.reclaim_garbage(), "后台应成功回收卸载的 LiveInputConsumer");

    println!(
        "12-source (7.1.4) 48 kHz RT CPU: track={track_cpu_pct:.2}%, live_input={live_cpu_pct:.2}% (budget < 25%)"
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(
            track_cpu_pct < 25.0,
            "12 声源音轨播放 RT CPU 超标: {track_cpu_pct:.2}% >= 25%"
        );
        assert!(
            live_cpu_pct < 25.0,
            "12 声源实时输入 RT CPU 超标: {live_cpu_pct:.2}% >= 25%"
        );
    }
}

/// **Phase 2A 硬门禁**：
/// a) 16 声源（9.1.6）@ 48 kHz 在 `RenderProfile::adaptive(16)` 下稳态零堆分配、有限立体声输出与 RT CPU 预算（release `< 35%`）；
/// b) 运行期经 `EngineSwapTx` 热切换声源数 `2 → 16 → 6`（配套音轨与 `source_dsp`，含 index 3 LFE 低通），
///    验证零 panic、零音频线程分配/释放、等功率交叉淡变无突变/NaN 以及后台垃圾干净回收。
#[test]
fn sixteen_source_9_1_6_48khz_zero_alloc_and_count_hotswap() {
    use std::sync::Arc;
    use std::time::Instant;

    use rart_core::render::directivity::Directivity;
    use rart_spatial::{
        engine_swap_channel, AudioEngine, CrossoverFilter, EarlySpatialMode, HotSwapPayload,
        MultiSourceEngine, RealtimeControls, RenderProfile, RoomAcousticsCache, Source,
        SourceDspSpec,
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let p2 = RenderProfile::adaptive(2);
        assert_eq!(p2.early_mode, EarlySpatialMode::PerReflectionHrtf);
        assert!(!p2.sub_fast_path);
        let p16 = RenderProfile::adaptive(16);
        assert_eq!(p16.early_mode, EarlySpatialMode::FoAmbisonics);
        assert!(p16.sub_fast_path);
        let p6 = RenderProfile::adaptive(6);
        assert_eq!(p6.early_mode, EarlySpatialMode::FoAmbisonics);
        assert!(p6.sub_fast_path);
    }

    let fs = 48_000.0;
    let block = 128usize;
    let bundle = box_bundle();
    let cache = RoomAcousticsCache::new(&bundle).unwrap();
    let map = hrtf();
    let omni = Directivity::omni();
    // 非全向心形/非对称吸顶指向性，确保 9.1.6 的 6 路顶置通道在构建与渲染中真正走过陡倾指向性路径
    let ceiling_dir = Directivity::from_json(
        r#"{
            "source": "ceiling_cardioid_9_1_6",
            "az_deg": [-180, -90, 0, 90, 180],
            "el_deg": [-90, 0, 90],
            "gains_db": [
                [[-18,-18,-18,-18,-18,-18],[-12,-12,-12,-12,-12,-12],[-6,-6,-6,-6,-6,-6],[-12,-12,-12,-12,-12,-12],[-18,-18,-18,-18,-18,-18]],
                [[-15,-15,-15,-15,-15,-15],[-8,-8,-8,-8,-8,-8],[0,0,0,0,0,0],[-5,-5,-5,-5,-5,-5],[-15,-15,-15,-15,-15,-15]],
                [[-18,-18,-18,-18,-18,-18],[-10,-10,-10,-10,-10,-10],[-4,-4,-4,-4,-4,-4],[-10,-10,-10,-10,-10,-10],[-18,-18,-18,-18,-18,-18]]
            ]
        }"#,
    )
    .expect("parse ceiling directivity");

    // 2-source stereo layout
    let scene_2 = Scene {
        listener: [2.0, 1.5, 1.2],
        sources: vec![
            Source { name: "L".into(), pos: [3.2, 2.2, 1.2], gain_db: 0.0 },
            Source { name: "R".into(), pos: [3.2, 0.8, 1.2], gain_db: 0.0 },
        ],
    };

    // 16-source 9.1.6 layout (L, R, C, LFE, Lw, Rw, Ls, Rs, Lrs, Rrs + 6 overhead heights)
    let scene_16 = Scene {
        listener: [2.0, 1.5, 1.2],
        sources: vec![
            Source { name: "L".into(), pos: [3.2, 2.2, 1.2], gain_db: 0.0 },
            Source { name: "R".into(), pos: [3.2, 0.8, 1.2], gain_db: 0.0 },
            Source { name: "C".into(), pos: [3.3, 1.5, 1.2], gain_db: 0.0 },
            Source { name: "LFE".into(), pos: [3.2, 1.5, 0.35], gain_db: 0.0 },
            Source { name: "Lw".into(), pos: [2.8, 2.6, 1.2], gain_db: 0.0 },
            Source { name: "Rw".into(), pos: [2.8, 0.4, 1.2], gain_db: 0.0 },
            Source { name: "Ls".into(), pos: [2.0, 2.6, 1.2], gain_db: 0.0 },
            Source { name: "Rs".into(), pos: [2.0, 0.4, 1.2], gain_db: 0.0 },
            Source { name: "Lrs".into(), pos: [0.8, 2.3, 1.2], gain_db: 0.0 },
            Source { name: "Rrs".into(), pos: [0.8, 0.7, 1.2], gain_db: 0.0 },
            Source { name: "Ltf".into(), pos: [2.7, 2.2, 2.25], gain_db: 0.0 },
            Source { name: "Rtf".into(), pos: [2.7, 0.8, 2.25], gain_db: 0.0 },
            Source { name: "Ltm".into(), pos: [2.0, 2.2, 2.25], gain_db: 0.0 },
            Source { name: "Rtm".into(), pos: [2.0, 0.8, 2.25], gain_db: 0.0 },
            Source { name: "Ltr".into(), pos: [1.3, 2.2, 2.25], gain_db: 0.0 },
            Source { name: "Rtr".into(), pos: [1.3, 0.8, 2.25], gain_db: 0.0 },
        ],
    };
    assert_eq!(scene_16.sources.len(), 16);

    // 6-source 5.1 layout (L, R, C, LFE, Ls, Rs)
    let scene_6 = Scene {
        listener: [2.0, 1.5, 1.2],
        sources: vec![
            Source { name: "L".into(), pos: [3.2, 2.2, 1.2], gain_db: 0.0 },
            Source { name: "R".into(), pos: [3.2, 0.8, 1.2], gain_db: 0.0 },
            Source { name: "C".into(), pos: [3.3, 1.5, 1.2], gain_db: 0.0 },
            Source { name: "LFE".into(), pos: [3.2, 1.5, 0.35], gain_db: 0.0 },
            Source { name: "Ls".into(), pos: [2.0, 2.6, 1.2], gain_db: 0.0 },
            Source { name: "Rs".into(), pos: [2.0, 0.4, 1.2], gain_db: 0.0 },
        ],
    };
    assert_eq!(scene_6.sources.len(), 6);

    let make_dirs_and_dsp = |n: usize| -> (Vec<(&Directivity, [f64; 3])>, Vec<SourceDspSpec>) {
        let mut dirs = vec![(&omni, [-1.0, 0.0, 0.0]); n];
        // 9.1.6 顶置吸顶声道（后 6 路）使用非全向指向性与垂直/陡倾向下朝向
        if n == 16 {
            for d in &mut dirs[10..16] {
                *d = (&ceiling_dir, [0.02, 0.0, -0.9998]);
            }
            dirs[12].1 = [0.0, 0.0, -1.0];
            dirs[13].1 = [0.0, 0.0, -1.0];
        }
        let mut dsp = vec![SourceDspSpec::bypass(); n];
        if n > 3 {
            dsp[3].crossover = CrossoverFilter::Lr4LowPass(120.0);
        }
        (dirs, dsp)
    };
    let make_tracks = |n: usize| -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| tone_pcm(4800, fs, 160.0 + 70.0 * i as f64))
            .collect()
    };

    let (dirs_2, dsp_2) = make_dirs_and_dsp(2);
    let eng_2 = MultiSourceEngine::new_with_cache_dsp_and_pose(
        &bundle,
        &cache,
        &scene_2,
        &map,
        fs,
        block,
        &dirs_2,
        &dsp_2,
        Quat::IDENTITY,
    )
    .expect("build 2-source engine");

    let (mut pose_tx, pose_rx) = pose_channel(1024);
    let (swap_tx, swap_rx) = engine_swap_channel();
    let stats = RealtimeStats::new();
    let controls = RealtimeControls::new(0.20, true);
    let cfg = RealtimeConfig {
        pose_buffer_us: 3000,
        max_turn_dps: 800.0,
        initial_pose: Quat::IDENTITY,
        gain: 0.20,
        looping: true,
        tail_drain_s: 0.0,
    };

    let mut cb = RealtimeCallback::new_live(
        AudioEngine::Multi(eng_2),
        pose_rx,
        make_tracks(2),
        cfg,
        Arc::clone(&stats),
        Arc::clone(&controls),
        Some(swap_rx),
    );

    let mut out = vec![0.0f32; block * 2];
    for _ in 0..4 {
        cb.fill_interleaved(&mut out, 2);
    }
    let mut prev_l = out[(block - 1) * 2];
    let mut prev_r = out[(block - 1) * 2 + 1];

    // ── Phase B1: 热切换 2 → 16 (9.1.6) ──
    let (dirs_16, dsp_16) = make_dirs_and_dsp(16);
    let eng_16 = MultiSourceEngine::new_with_cache_dsp_and_pose(
        &bundle,
        &cache,
        &scene_16,
        &map,
        fs,
        block,
        &dirs_16,
        &dsp_16,
        Quat::IDENTITY,
    )
    .expect("build 16-source 9.1.6 engine");
    assert_eq!(eng_16.profile.early_mode, EarlySpatialMode::FoAmbisonics);
    assert!(eng_16.profile.sub_fast_path);

    swap_tx.publish(Box::new(HotSwapPayload {
        engine: AudioEngine::Multi(eng_16),
        tracks: Some(make_tracks(16)),
        crossfade_s: 0.030,
    }));

    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));

    let mut max_step_2_to_16 = 0.0f32;
    let mut energy_xfade_1 = 0.0f64;
    for _ in 0..24 {
        cb.fill_interleaved(&mut out, 2);
        for frame in out.chunks_exact(2) {
            let (l, r) = (frame[0], frame[1]);
            assert!(l.is_finite() && r.is_finite(), "2→16 淡变出现非有限值");
            max_step_2_to_16 = max_step_2_to_16.max((l - prev_l).abs()).max((r - prev_r).abs());
            prev_l = l;
            prev_r = r;
            energy_xfade_1 += (l as f64).powi(2) + (r as f64).powi(2);
        }
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "2→16 热切换回调发生堆分配");
    assert_eq!(deallocs, 0, "2→16 热切换回调发生堆释放");
    assert_eq!(stats.swaps_completed.load(Ordering::Relaxed), 1);
    assert!(energy_xfade_1 > 1e-3, "2→16 淡变输出不应静音");
    assert!(
        max_step_2_to_16 < 0.5,
        "2→16 等功率淡变出现异常突变跳点: max_step={max_step_2_to_16}"
    );
    assert!(
        swap_tx.reclaim_garbage(),
        "2→16 切换后后台应成功回收旧 2 声源引擎"
    );

    // ── Phase A: 16 声源 (9.1.6) @ 48 kHz 稳态头追零分配与 RT CPU 门禁 ──
    for k in 0..120u64 {
        let _ = pose_tx.try_push(PoseStamp {
            t_us: (28 + k) * 2667,
            q: Quat::from_ypr_deg((k as f64) * 0.4, 0.0, 0.0),
        });
    }

    let n_blocks = 120usize;
    let audio_dur_s = (n_blocks * block) as f64 / fs;
    reset_tl_alloc_counts();
    let t_steady = Instant::now();
    COUNTING.with(|c| c.set(true));

    let mut energy_16 = 0.0f64;
    for _ in 0..n_blocks {
        cb.fill_interleaved(&mut out, 2);
        for frame in out.chunks_exact(2) {
            let (l, r) = (frame[0], frame[1]);
            assert!(l.is_finite() && r.is_finite(), "16 声源稳态输出出现非有限值");
            prev_l = l;
            prev_r = r;
            energy_16 += (l as f64).powi(2) + (r as f64).powi(2);
        }
    }

    COUNTING.with(|c| c.set(false));
    let cpu_16_pct = t_steady.elapsed().as_secs_f64() / audio_dur_s * 100.0;
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "16 声源稳态回调发生堆分配");
    assert_eq!(deallocs, 0, "16 声源稳态回调发生堆释放");
    assert!(energy_16 > 1e-3, "16 声源稳态输出不应静音");

    // ── Phase B2: 热切换 16 → 6 (5.1) ──
    let (dirs_6, dsp_6) = make_dirs_and_dsp(6);
    let eng_6 = MultiSourceEngine::new_with_cache_dsp_and_pose(
        &bundle,
        &cache,
        &scene_6,
        &map,
        fs,
        block,
        &dirs_6,
        &dsp_6,
        cb.current_pose(),
    )
    .expect("build 6-source 5.1 engine");
    assert_eq!(eng_6.profile.early_mode, EarlySpatialMode::FoAmbisonics);
    assert!(eng_6.profile.sub_fast_path);

    swap_tx.publish(Box::new(HotSwapPayload {
        engine: AudioEngine::Multi(eng_6),
        tracks: Some(make_tracks(6)),
        crossfade_s: 0.030,
    }));

    reset_tl_alloc_counts();
    COUNTING.with(|c| c.set(true));

    let mut max_step_16_to_6 = 0.0f32;
    let mut energy_xfade_2 = 0.0f64;
    for _ in 0..24 {
        cb.fill_interleaved(&mut out, 2);
        for frame in out.chunks_exact(2) {
            let (l, r) = (frame[0], frame[1]);
            assert!(l.is_finite() && r.is_finite(), "16→6 淡变出现非有限值");
            max_step_16_to_6 = max_step_16_to_6.max((l - prev_l).abs()).max((r - prev_r).abs());
            prev_l = l;
            prev_r = r;
            energy_xfade_2 += (l as f64).powi(2) + (r as f64).powi(2);
        }
    }

    COUNTING.with(|c| c.set(false));
    let (allocs, deallocs) = tl_alloc_counts();
    assert_eq!(allocs, 0, "16→6 热切换回调发生堆分配");
    assert_eq!(deallocs, 0, "16→6 热切换回调发生堆释放");
    assert_eq!(stats.swaps_completed.load(Ordering::Relaxed), 2);
    assert!(energy_xfade_2 > 1e-3, "16→6 淡变输出不应静音");
    assert!(
        max_step_16_to_6 < 0.5,
        "16→6 等功率淡变出现异常突变跳点: max_step={max_step_16_to_6}"
    );
    assert!(
        swap_tx.reclaim_garbage(),
        "16→6 切换后后台应成功回收旧 16 声源引擎"
    );

    println!(
        "16-source (9.1.6) 48 kHz RT CPU={cpu_16_pct:.2}% (budget < 35%) | max_step 2→16={max_step_2_to_16:.4}, 16→6={max_step_16_to_6:.4}"
    );
    #[cfg(not(debug_assertions))]
    {
        assert!(
            cpu_16_pct < 35.0,
            "16 声源 (9.1.6) 48 kHz RT CPU 超标: {cpu_16_pct:.2}% >= 35%"
        );
    }
}
