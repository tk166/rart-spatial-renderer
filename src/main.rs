//! `rart-spatial` 命令行骨架。
//!
//! 目前只有**离线**路径（不需要音频设备，CI 可跑）。
//! 实时播放与 3D 漫游见 `PLAN21 §4.4`（M4），本轮未接。

use rart_spatial::wav::{read_wav, write_wav_16, Audio};
use rart_spatial::{BinauralEngine, PoseSource, ReplayPose, Scene, StaticPose};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("info") => cmd_info(&args),
        Some("render") => cmd_render(&args),
        Some("scene") => cmd_scene(),
        Some("tracker-config") => cmd_tracker_config(),
        Some("calibrate") => cmd_calibrate(&args),
        Some("devices") => cmd_devices(),
        Some("play") => cmd_play(&args),
        Some("-h" | "--help" | "help") => {
            print!("{}", usage_text());
            0
        }
        _ => {
            eprint!("{}", usage_text());
            2
        }
    };
    std::process::exit(code);
}

fn usage_text() -> &'static str {
    "rart-spatial —— 空间音频实时渲染\n\
     \n\
     用法:\n\
     \x20 rart-spatial info    <bundle_dir>\n\
     \x20 rart-spatial scene             # 打印示例场景 JSON\n\
     \x20 rart-spatial tracker-config    # 打印示例开放头追与标定配置 JSON\n\
     \x20 rart-spatial calibrate --imu <auto|/dev/cu.usbmodem*> [--out <cal.json>]\n\
     \x20                      # 交互式三步标定（静止零偏/重力 → 点头三维轴系 → 左右摇头核验）\n\
     \x20 rart-spatial render  --bundle <dir> --hrtf <x.sahrf> [--scene <scene.json>]\n\
     \x20                      --in <in.wav> --out <out.wav> [--pose <poses.jsonl>]\n\
     \x20                      [--yaw-deg <deg>] [--src 0]\n\
     \x20 rart-spatial devices           # 列出系统音频输出设备（需 --features realtime）\n\
     \x20 rart-spatial play    --bundle <dir> --hrtf <x.sahrf> --in <in.wav> [--scene <scene.json>]\n\
     \x20                      [--imu <auto|/dev/cu.usbmodem*> | --imu-bin <cap.bin> |\n\
     \x20                       --tracker-config <cfg.json> | --pose <poses.jsonl> |\n\
     \x20                       --orbit-dps <dps> | --pose-stdin | --yaw-deg <deg>]\n\
     \x20                      [--calibration <cal.json>] [--mount-ypr <y,p,r>]\n\
     \x20                      [--calibrate-wizard] [--calibrate-bias-s <sec>] [--calibrate-mount]\n\
     \x20                      [--face-source] [--auto-yaw-recenter] [--save-calibration <cal.json>]\n\
     \x20                      [--src 0] [--block 128] [--pose-buffer-ms 3.0] [--gain-db 0.0]\n\
     \x20                      [--loop] [--device <name>] [--duration-s <sec>]\n\
     \n\
     说明:\n\
     \x20 默认构建仅含离线渲染（零外部动态库依赖）。开启实时播放请用：\n\
     \x20   cargo run --release --features realtime -- play ...\n"
}

fn arg<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn validate_flags(args: &[String], value_flags: &[&str], bool_flags: &[&str]) -> Result<(), String> {
    let mut i = 1usize;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            if i + 1 >= args.len() {
                return Err(format!("参数 `{a}` 缺少取值"));
            }
            i += 2;
        } else if bool_flags.contains(&a) {
            i += 1;
        } else if a.starts_with('-') {
            return Err(format!("未知参数 `{a}`"));
        } else {
            i += 1;
        }
    }
    Ok(())
}

fn parse_opt<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    match args.iter().position(|a| a == flag) {
        None => Ok(default),
        Some(i) => {
            let v = args.get(i + 1).ok_or_else(|| format!("参数 `{flag}` 缺少取值"))?;
            v.parse::<T>().map_err(|e| format!("参数 `{flag}` 取值 `{v}` 非法: {e}"))
        }
    }
}

fn cmd_scene() -> i32 {
    println!("{}", Scene::default().to_json_pretty());
    0
}

fn cmd_tracker_config() -> i32 {
    let example = rart_spatial::TrackerConfig {
        backend: rart_spatial::BackendConfig::Rp2040Serial {
            port: "auto".into(),
        },
        ..Default::default()
    };
    match serde_json::to_string_pretty(&example) {
        Ok(s) => {
            println!("{s}");
            0
        }
        Err(e) => {
            eprintln!("❌ 序列化示例配置失败: {e}");
            1
        }
    }
}

fn wait_enter_sync(prompt: &str) -> Result<(), String> {
    use std::io::Write;
    print!("{prompt}");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let n = std::io::stdin()
        .read_line(&mut line)
        .map_err(|e| format!("读取终端输入失败: {e}"))?;
    if n == 0 {
        return Err("标准输入已关闭（EOF），退出交互式标定".into());
    }
    Ok(())
}

/// 返回 `Ok(true)` 表示用户按下回车，`Ok(false)` 表示 stdin EOF。
fn spawn_wait_enter() -> std::sync::mpsc::Receiver<bool> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut line = String::new();
        let ok = matches!(std::io::stdin().read_line(&mut line), Ok(n) if n > 0);
        let _ = tx.send(ok);
    });
    rx
}

fn drain_backend(backend: &mut dyn rart_spatial::HeadTrackerBackend, dur: std::time::Duration) {
    let t0 = std::time::Instant::now();
    let mut evs = Vec::with_capacity(64);
    while t0.elapsed() < dur {
        evs.clear();
        let _ = backend.poll(std::time::Duration::from_millis(20), &mut evs);
    }
}

/// 交互式三步三维头追标定向导：
/// 1) 静止 2.0 s → 三轴陀螺零偏 + 重力上方向 `+Z`；
/// 2) 先向前低头再抬回正前方 → 完整 3D 安装旋转外参 `mount_q`（确定 `X前/Y左/Z上` 三正交轴）；
/// 3) 左右摇头实时显示 `yaw/pitch/roll` 核验方向，摆正朝向后按回车确认并立即保存档案。
fn run_interactive_imu_calibration(
    port_spec: &str,
    stationary_s: f64,
    save_path: Option<&str>,
    will_play: bool,
) -> Result<(rart_spatial::CalibrationProfile, String), String> {
    use std::io::Write;
    use std::time::{Duration, Instant};
    use rart_spatial::{
        CalibrationProfile, CalibrationStatus, HeadTrackerBackend, PitchAxisCalibrator,
        Rp2040SerialBackend, StationaryCalibrator, TrackerConfig, TrackerEvent, TrackerProcessor,
    };

    let resolved_port = if port_spec.eq_ignore_ascii_case("auto") || port_spec.is_empty() {
        rart_spatial::autodetect_rp2040_port()?
            .to_string_lossy()
            .into_owned()
    } else {
        port_spec.to_string()
    };
    let mut backend = Rp2040SerialBackend::open(&resolved_port)?;
    let mut profile = CalibrationProfile {
        device_id: "rp2040-icm45686".into(),
        ..Default::default()
    };

    println!("\n================ 头追交互式三维标定向导 ================");
    println!("设备端口   {resolved_port}");
    println!("坐标系约定 X前 / Y左 / Z上（左转 yaw+，低头 pitch+，右歪 roll+）\n");

    // ── 步骤 1/3：静止标定（三轴零偏 + 重力上方向 +Z）────────────────────────
    let z_sensor = loop {
        wait_enter_sync(&format!(
            "【标定 1/3 · 静止基准】请戴好耳机、正对前方保持头部静止，按【回车】开始采集（{stationary_s:.1} s）..."
        ))?;
        drain_backend(&mut backend, Duration::from_millis(150));

        let mut stat = StationaryCalibrator::new();
        stat.start(stationary_s, true, 0.0);
        let mut evs = Vec::with_capacity(64);
        let mut last_print = Instant::now();
        let mut last_sample = Instant::now();
        let mut ok_flag = None;

        while ok_flag.is_none() {
            evs.clear();
            backend.poll(Duration::from_millis(50), &mut evs)?;
            for ev in evs.drain(..) {
                if let TrackerEvent::RawImu {
                    head_us,
                    accel_g,
                    gyro_dps,
                    temp_c,
                    ..
                } = ev
                {
                    last_sample = Instant::now();
                    if let Some(ok) =
                        stat.feed(head_us as f64 * 1e-6, accel_g, gyro_dps, temp_c, &mut profile)
                    {
                        ok_flag = Some(ok);
                        break;
                    }
                }
            }
            if last_sample.elapsed() > Duration::from_secs(5) {
                return Err("步骤 1 超过 5 s 未收到 IMU 样本（串口可能已断开）".into());
            }
            if last_print.elapsed() >= Duration::from_millis(120) {
                if let CalibrationStatus::Collecting { progress, samples } = stat.status() {
                    print!("\r  采集中 {:3.0}%（{} 帧）...", progress * 100.0, samples);
                    let _ = std::io::stdout().flush();
                }
                last_print = Instant::now();
            }
        }
        println!();

        if ok_flag == Some(true) {
            let z = stat
                .mean_accel_g()
                .ok_or_else(|| "静止标定缺少加速度均值".to_string())?;
            let b = profile.gyro_bias_dps;
            println!(
                "  ✅ 静止标定成功：三轴零偏=[{:+.3}, {:+.3}, {:+.3}] dps | 重力方向=[{:+.3}, {:+.3}, {:+.3}] g",
                b[0], b[1], b[2], z[0], z[1], z[2]
            );
            break z;
        } else {
            if let CalibrationStatus::Rejected { reason } = stat.status() {
                println!("  ⚠️ 静止标定未通过：{reason}");
            }
            println!("  请重新保持静止后重试。\n");
        }
    };

    // ── 步骤 2/3：点头轴系标定（完整 3D 安装旋转外参 X前/Y左/Z上）──────────────
    println!();
    loop {
        wait_enter_sync(
            "【标定 2/3 · 三维轴系】按【回车】开始后，请【先向前低头约 30° 看桌面，再抬回正前方】（可做 1–2 次）...",
        )?;
        drain_backend(&mut backend, Duration::from_millis(120));

        let mut pcal = PitchAxisCalibrator::new(z_sensor, profile.gyro_bias_dps)?;
        let enter_rx = spawn_wait_enter();
        let mut evs = Vec::with_capacity(64);
        let mut last_print = Instant::now();

        println!("  👉 现在请【先向前低头约 30° 再抬回正前方】，动作完成后按【回车】结束采集...");
        loop {
            match enter_rx.try_recv() {
                Ok(true) => break,
                Ok(false) => return Err("标准输入已关闭（EOF），退出交互式标定".into()),
                Err(_) => {}
            }
            evs.clear();
            backend.poll(Duration::from_millis(50), &mut evs)?;
            for ev in evs.drain(..) {
                if let TrackerEvent::RawImu {
                    head_us,
                    accel_g,
                    gyro_dps,
                    ..
                } = ev
                {
                    pcal.feed(head_us as f64 * 1e-6, accel_g, gyro_dps);
                }
            }
            if last_print.elapsed() >= Duration::from_millis(100) {
                print!(
                    "\r  已检测到点头幅度 {:5.1}°（建议 ≥20°）| 完成后按【回车】...   ",
                    pcal.progress_deg()
                );
                let _ = std::io::stdout().flush();
                last_print = Instant::now();
            }
        }
        println!();

        match pcal.finish(&mut profile) {
            Ok(res) => {
                let m = res.mount_ypr_deg;
                println!(
                    "  ✅ 三维轴系标定成功：mount_ypr=[{:+.1}, {:+.1}, {:+.1}]° | 幅度 {:.1}° | 平面度 {:.0}% | 极性核验 {}",
                    m[0],
                    m[1],
                    m[2],
                    res.excursion_deg,
                    res.planarity * 100.0,
                    if res.accel_sign_agreed { "✅ 一致" } else { "⚠️ 仅陀螺定号" }
                );
                break;
            }
            Err(e) => {
                println!("  ⚠️ 轴系标定未通过：{e}");
                println!("  请重新执行步骤 2。\n");
            }
        }
    }

    // ── 步骤 3/3：左右摇头实时核验 + 正对声源按回车确认 ───────────────────────
    println!();
    println!(
        "【标定 3/3 · 左右摇头核验】请左右摇头/轻点头确认屏幕角度方向（左转 yaw+ / 右转 yaw- / 低头 pitch+）；"
    );
    println!(
        "  确认无误后，请【正对前方声源】并按【回车】{}...",
        if will_play { "立即开始播放" } else { "完成保存" }
    );
    drain_backend(&mut backend, Duration::from_millis(100));

    let preview_cfg = TrackerConfig {
        output_hz: 100.0,
        calibration: profile.clone(),
        recenter_on_start: true,
        reference_yaw_deg: 0.0,
        ..Default::default()
    };
    let (mut proc, _handle) = TrackerProcessor::new(preview_cfg);
    let enter_rx = spawn_wait_enter();
    let mut evs = Vec::with_capacity(64);
    let mut last_print = Instant::now();
    let mut last_ypr = [0.0f64; 3];

    loop {
        match enter_rx.try_recv() {
            Ok(true) => break,
            Ok(false) => return Err("标准输入已关闭（EOF），退出交互式标定".into()),
            Err(_) => {}
        }
        evs.clear();
        backend.poll(Duration::from_millis(50), &mut evs)?;
        for ev in evs.drain(..) {
            if let Some(st) = proc.process_event(ev) {
                let (y, p, r) = st.q.to_ypr_deg();
                last_ypr = [y, p, r];
            }
        }
        if last_print.elapsed() >= Duration::from_millis(70) {
            let dir_hint = if last_ypr[0] > 5.0 {
                "左转"
            } else if last_ypr[0] < -5.0 {
                "右转"
            } else {
                "正前"
            };
            print!(
                "\r  实时姿态: yaw={:+6.1}°({})  pitch={:+5.1}°  roll={:+5.1}° | 正对前方按【回车】...   ",
                last_ypr[0], dir_hint, last_ypr[1], last_ypr[2]
            );
            let _ = std::io::stdout().flush();
            last_print = Instant::now();
        }
    }
    println!();

    // 标定确认即刻落盘，不依赖播放正常退出（防 Ctrl+C 丢档案）
    if let Some(path) = save_path {
        profile.to_json_file(path)?;
        println!("  💾 标定档案已保存至 {path}");
    }
    println!("========================================================\n");

    Ok((profile, resolved_port))
}

fn cmd_calibrate(args: &[String]) -> i32 {
    if let Err(e) = validate_flags(args, &["--imu", "--out", "--stationary-s"], &[]) {
        eprintln!("❌ {e}");
        return 2;
    }
    let port = arg(args, "--imu").unwrap_or("auto");
    let out = arg(args, "--out");
    let stat_s: f64 = match parse_opt(args, "--stationary-s", 2.0f64) {
        Ok(v) if v.is_finite() && v >= 0.5 => v,
        Ok(v) => { eprintln!("❌ --stationary-s 须 ≥ 0.5（实际 {v}）"); return 2 }
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    match run_interactive_imu_calibration(port, stat_s, out, false) {
        Ok((prof, _)) => {
            if out.is_none() {
                if let Ok(s) = serde_json::to_string_pretty(&prof) {
                    println!("{s}");
                }
            }
            0
        }
        Err(e) => {
            eprintln!("❌ 标定失败: {e}");
            1
        }
    }
}

fn cmd_info(args: &[String]) -> i32 {
    if let Err(e) = validate_flags(args, &[], &[]) {
        eprintln!("❌ {e}");
        return 2;
    }
    let Some(dir) = args.get(1) else { eprintln!("用法: rart-spatial info <bundle_dir>"); return 2 };
    let b = match rart_core::bundle::Bundle::read(dir) {
        Ok(b) => b,
        Err(e) => { eprintln!("❌ 读产物失败: {e}"); return 1 }
    };
    let n_tri = b.geometry.num_triangles();
    println!("=== {dir} ===");
    println!("产物版本   v{}（生成者 {}）", b.manifest.version, b.manifest.generator);
    println!("几何       {n_tri} 三角形 / {} patch", b.geometry.num_patches());
    println!("表面积     {:.2} m²   体积 {:.2} m³", b.topology.surface_m2, b.topology.volume_m3);
    println!("材质       {} 个：{}", b.materials.materials.len(),
             b.materials.materials.keys().cloned().collect::<Vec<_>>().join(", "));
    println!("极点       {} 个（{} 个带）", b.poles.modes.len(),
             b.poles.modes.iter().map(|m| m.band).collect::<std::collections::BTreeSet<_>>().len());
    // `[S1-B / Phase C]` 产物里的 `band_summary`（EDC）优先；老产物无 summary 时按统一
    // `band_t60_summary(..., SlowestPole, None)` 降级并明示非 ISO 口径（杜绝调和平均与 band==0 下溢）。
    if b.poles.band_summary.is_empty() {
        let pairs: Vec<(usize, f64)> = b
            .poles
            .modes
            .iter()
            .filter_map(|m| (m.band as usize).checked_sub(1).map(|bi| (bi, m.t60)))
            .collect();
        let summary = rart_core::render::late::band_t60_summary(
            &pairs,
            rart_core::T60Summary::SlowestPole,
            None,
        );
        println!("逐带 T60    {}（⚠️ slowest-pole 降级，缺 band_summary，非 ISO 口径）",
                 (0..6).map(|i| if summary[i].t60.is_finite() { format!("{:.2}s/{}", summary[i].t60, summary[i].count) } else { "—".into() })
                     .collect::<Vec<_>>().join(" "));
    } else {
        let cells: Vec<String> = b.poles.band_summary.iter().map(|s| {
            match s.t30_s {
                Some(v) if !s.record_short => format!("{v:.2}s"),
                Some(_) => format!("({:.2}s)", s.t30_s.unwrap_or(f64::NAN)), // 记录不足
                None => "—".into(),
            }
        }).collect();
        let methods: Vec<&str> = b.poles.band_summary.iter().map(|s| s.method.as_str()).collect();
        println!("逐带 T30    {}", cells.join(" "));
        println!("T30 口径    {methods:?}{}", if methods.iter().all(|m| *m == "edc") {
            "（EDC，ISO 3382-1 同口径）"
        } else { "（⚠️ 非 EDC，不可用于验收）" });
        if b.poles.band_summary.iter().any(|s| s.record_short) {
            println!("⚠️ 有的带记录不足（`H6` 闸），括号内数值不可测");
        }
    }
    if !b.topology.normals_inward { println!("⚠️ 法向可能朝外（REF01：会让 T60 差几个数量级）") }
    if b.topology.open_edges > 0 { println!("⚠️ {} 条开放边（会漏能量）", b.topology.open_edges) }
    0
}

fn cmd_render(args: &[String]) -> i32 {
    if let Err(e) = validate_flags(
        args,
        &["--bundle", "--hrtf", "--in", "--out", "--scene", "--pose", "--yaw-deg", "--src", "--tail-s"],
        &[],
    ) {
        eprintln!("❌ {e}");
        return 2;
    }
    let (Some(bundle_dir), Some(hrtf), Some(inp), Some(outp)) =
        (arg(args, "--bundle"), arg(args, "--hrtf"), arg(args, "--in"), arg(args, "--out"))
    else {
        eprintln!("用法: rart-spatial render --bundle <dir> --hrtf <x.sahrf> --in <in.wav> --out <out.wav> [--scene <scene.json>] [--pose <poses.jsonl>] [--yaw-deg <deg>] [--src 0] [--tail-s 1.0]");
        return 2;
    };
    let scene = match arg(args, "--scene") {
        Some(p) => match Scene::from_json_file(p) {
            Ok(s) => s,
            Err(e) => { eprintln!("❌ {e}"); return 1 }
        },
        None => Scene::default(),
    };
    let src_idx: usize = match parse_opt(args, "--src", 0usize) {
        Ok(v) => v,
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    let yaw: f64 = match parse_opt(args, "--yaw-deg", 0.0f64) {
        Ok(v) if v.is_finite() => v,
        Ok(v) => { eprintln!("❌ --yaw-deg 必须为有限数（实际 {v}）"); return 2 }
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    let tail_s: f64 = match parse_opt(args, "--tail-s", 1.0f64) {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        Ok(v) => { eprintln!("❌ --tail-s 必须为非负有限数（实际 {v}）"); return 2 }
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };

    let b = match rart_core::bundle::Bundle::read(bundle_dir) {
        Ok(b) => b,
        Err(e) => { eprintln!("❌ 读产物失败: {e}"); return 1 }
    };
    let map = match rart_core::hrtf::Map::from_file(hrtf) {
        Ok(m) => m,
        Err(e) => { eprintln!("❌ 读 HRTF 失败: {e}"); return 1 }
    };
    let input = match std::fs::read(inp) {
        Ok(v) => v,
        Err(e) => { eprintln!("❌ 读 {inp} 失败: {e}"); return 1 }
    };
    let audio = match read_wav(&input) {
        Ok(a) => a,
        Err(e) => { eprintln!("❌ 解析 WAV 失败: {e}"); return 1 }
    };
    let fs = audio.fs;
    let block = 128usize;

    let mut eng = match BinauralEngine::new(&b, &scene, &map, src_idx, fs, block) {
        Ok(e) => e,
        Err(e) => { eprintln!("❌ 建引擎失败: {e}"); return 1 }
    };
    println!("=== 渲染 ===");
    println!("声源 {} @ {:?} ⇒ 听者 {:?}", scene.sources[src_idx].name, scene.sources[src_idx].pos, scene.listener);
    println!("平面组 {} / 一阶反射 {} 条 / 直达延迟 {:.2} ms",
             eng.diag.n_groups, eng.diag.n_early, eng.diag.direct_delay_ms);
    println!("逐带 Sabine T60 {:.2?} s", eng.diag.t60_sabine);
    for w in &eng.diag.warnings { println!("⚠️ {w}") }

    // 位姿：JSONL 回放 或 静止 yaw
    let replay = match arg(args, "--pose") {
        Some(p) => match ReplayPose::from_jsonl(p) {
            Ok(r) => { println!("位姿回放 {} 帧 / {:.1} ms", r.n_frames(), r.duration_us() as f64 / 1e3); Some(r) },
            Err(e) => { eprintln!("❌ {e}"); return 1 }
        },
        None => None,
    };
    let stat = StaticPose::yaw_deg(yaw);

    let mut mono = audio.mono();
    let tail_samples = (tail_s * fs).round() as usize;
    if tail_samples > 0 {
        mono.resize(mono.len() + tail_samples, 0.0);
    }
    let mut l = Vec::with_capacity(mono.len());
    let mut r = Vec::with_capacity(mono.len());
    let mut x_buf = vec![0.0f32; block];
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];
    let mut t_us: u64 = 0;
    let step_us = (block as f64 / fs * 1e6) as u64;
    for chunk in mono.chunks(block) {
        x_buf[..chunk.len()].copy_from_slice(chunk);
        if chunk.len() < block {
            x_buf[chunk.len()..].fill(0.0); // 最后一块补齐（BinauralConvolver 要求等长）
        }
        let q = match &replay {
            Some(rp) => rp.at(t_us).q,
            None => stat.at(t_us).q,
        };
        eng.render_block_into(&x_buf, q, &mut ol, &mut or);
        l.extend_from_slice(&ol[..chunk.len()]);
        r.extend_from_slice(&or[..chunk.len()]);
        t_us += step_us;
    }

    let raw_peak = l.iter().chain(r.iter()).fold(0.0f32, |a, v| a.max(v.abs()));
    // 16-bit PCM 会削波 ⇒ 超了就整体缩到 0.99，并**明确打印**缩了多少（不偷偷改电平）
    let mut applied_db = 0.0f64;
    if raw_peak > 0.99 {
        let g = 0.99 / raw_peak;
        applied_db = 20.0 * (g as f64).log10();
        for v in l.iter_mut().chain(r.iter_mut()) { *v *= g }
    }
    let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, v| a.max(v.abs()));
    println!("输出 {:.2} s，峰值 {:.1} dBFS（原始 {:.1} dBFS{}）",
             l.len() as f64 / fs, 20.0 * (peak.max(1e-9) as f64).log10(),
             20.0 * (raw_peak.max(1e-9) as f64).log10(),
             if applied_db != 0.0 { format!("，为防削波缩了 {applied_db:.1} dB") } else { String::new() });
    println!("⚠️ 绝对电平口径未标定（源标定常数见 PLAN18 §15/§16），此处只保证不削波");
    let out = Audio { fs, channels: vec![l, r] };
    match write_wav_16(&out, std::path::Path::new(outp)) {
        Ok(()) => { println!("已写入 {outp}"); 0 }
        Err(e) => { eprintln!("❌ {e}"); 1 }
    }
}

#[cfg(not(feature = "realtime"))]
fn cmd_devices() -> i32 {
    eprintln!("❌ 当前构建未启用 `realtime` 特性（cpal 音频设备后端）。");
    eprintln!("   请改用：cargo run --release --features realtime -- devices");
    2
}

#[cfg(not(feature = "realtime"))]
fn cmd_play(_args: &[String]) -> i32 {
    eprintln!("❌ 当前构建未启用 `realtime` 特性（cpal 音频设备后端）。");
    eprintln!("   请改用：cargo run --release --features realtime -- play ...");
    2
}

#[cfg(feature = "realtime")]
fn cmd_devices() -> i32 {
    match rart_spatial::realtime::cpal_out::list_output_devices() {
        Ok(list) => {
            if list.is_empty() {
                println!("（未发现可用音频输出设备）");
                return 0;
            }
            println!("可用音频输出设备（{}）：", list.len());
            for d in list {
                let mark = if d.is_default { "* " } else { "  " };
                println!("{mark}{}  [{} Hz, {} ch]", d.name, d.default_fs, d.channels);
            }
            0
        }
        Err(e) => {
            eprintln!("❌ {e}");
            1
        }
    }
}

#[cfg(feature = "realtime")]
fn parse_ypr_csv(s: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(format!("--mount-ypr 须为 3 个逗号分隔角度 yaw,pitch,roll（实际 `{s}`）"));
    }
    let mut out = [0.0f64; 3];
    for (i, p) in parts.iter().enumerate() {
        let v: f64 = p
            .parse()
            .map_err(|e| format!("--mount-ypr 第 {} 项 `{p}` 非法: {e}", i + 1))?;
        if !v.is_finite() {
            return Err(format!("--mount-ypr 第 {} 项必须为有限数", i + 1));
        }
        out[i] = v;
    }
    Ok(out)
}

#[cfg(feature = "realtime")]
fn cmd_play(args: &[String]) -> i32 {
    if let Err(e) = validate_flags(
        args,
        &[
            "--bundle", "--hrtf", "--in", "--scene", "--pose", "--orbit-dps",
            "--yaw-deg", "--src", "--block", "--pose-buffer-ms", "--gain-db",
            "--device", "--duration-s", "--imu", "--imu-bin", "--tracker-config",
            "--calibration", "--mount-ypr", "--calibrate-bias-s", "--save-calibration",
        ],
        &[
            "--pose-stdin",
            "--loop",
            "--calibrate-mount",
            "--calibrate-wizard",
            "--face-source",
            "--auto-yaw-recenter",
        ],
    ) {
        eprintln!("❌ {e}");
        return 2;
    }
    let (Some(bundle_dir), Some(hrtf), Some(inp)) =
        (arg(args, "--bundle"), arg(args, "--hrtf"), arg(args, "--in"))
    else {
        eprintln!(
            "用法: rart-spatial play --bundle <dir> --hrtf <x.sahrf> --in <in.wav> [--scene <scene.json>]\n\
             \x20     [--imu <auto|/dev/cu.usbmodem*> | --imu-bin <cap.bin> | --tracker-config <cfg.json> |\n\
             \x20      --pose <poses.jsonl> | --orbit-dps <dps> | --pose-stdin | --yaw-deg <deg>]\n\
             \x20     [--calibration <cal.json>] [--mount-ypr <y,p,r>] [--calibrate-wizard]\n\
             \x20     [--calibrate-bias-s <sec>] [--calibrate-mount] [--face-source]\n\
             \x20     [--auto-yaw-recenter] [--save-calibration <cal.json>]\n\
             \x20     [--src 0] [--block 128] [--pose-buffer-ms 3.0] [--gain-db 0.0]\n\
             \x20     [--loop] [--device <name>] [--duration-s <sec>]"
        );
        return 2;
    };

    let scene = match arg(args, "--scene") {
        Some(p) => match Scene::from_json_file(p) {
            Ok(s) => s,
            Err(e) => { eprintln!("❌ {e}"); return 1 }
        },
        None => Scene::default(),
    };
    let src_idx: usize = match parse_opt(args, "--src", 0usize) {
        Ok(v) => v,
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    let block: usize = match parse_opt(args, "--block", 128usize) {
        Ok(v) => v,
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    if !block.is_power_of_two() || block < 32 {
        eprintln!("❌ --block 必须是 ≥32 的 2 的幂（实际 {block}）");
        return 2;
    }
    let pose_buffer_ms: f64 = match parse_opt(args, "--pose-buffer-ms", 3.0f64) {
        Ok(v) if v.is_finite() && v >= 0.0 => v,
        Ok(v) => { eprintln!("❌ --pose-buffer-ms 必须为非负有限数（实际 {v}）"); return 2 }
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    let gain_db: f64 = match parse_opt(args, "--gain-db", 0.0f64) {
        Ok(v) if v.is_finite() => v,
        Ok(v) => { eprintln!("❌ --gain-db 必须为有限数（实际 {v}）"); return 2 }
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };
    let looping = args.iter().any(|a| a == "--loop");
    let max_duration_s: Option<f64> = match arg(args, "--duration-s") {
        None => None,
        Some(s) => match s.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => Some(v),
            _ => { eprintln!("❌ --duration-s 必须为正有限数（实际 `{s}`）"); return 2 }
        },
    };
    let yaw: f64 = match parse_opt(args, "--yaw-deg", 0.0f64) {
        Ok(v) if v.is_finite() => v,
        Ok(v) => { eprintln!("❌ --yaw-deg 必须为有限数（实际 {v}）"); return 2 }
        Err(e) => { eprintln!("❌ {e}"); return 2 }
    };

    let calibrate_bias_s: Option<f64> = match arg(args, "--calibrate-bias-s") {
        None => None,
        Some(s) => match s.parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 => Some(v),
            _ => { eprintln!("❌ --calibrate-bias-s 必须为正有限数（实际 `{s}`）"); return 2 }
        },
    };
    let calibrate_mount = args.iter().any(|a| a == "--calibrate-mount");
    let calibrate_wizard = args.iter().any(|a| a == "--calibrate-wizard");
    let face_source = args.iter().any(|a| a == "--face-source");
    let auto_yaw_recenter = args.iter().any(|a| a == "--auto-yaw-recenter");
    let source_yaw_deg = if let Some(s) = scene.sources.get(src_idx) {
        (s.pos[1] - scene.listener[1])
            .atan2(s.pos[0] - scene.listener[0])
            .to_degrees()
    } else {
        yaw
    };
    let effective_yaw = if face_source { source_yaw_deg } else { yaw };
    let has_tracker_opts = arg(args, "--imu").is_some()
        || arg(args, "--imu-bin").is_some()
        || arg(args, "--tracker-config").is_some()
        || arg(args, "--calibration").is_some()
        || arg(args, "--mount-ypr").is_some()
        || calibrate_bias_s.is_some()
        || calibrate_wizard
        || arg(args, "--save-calibration").is_some();

    let driver = if has_tracker_opts {
        let mut tcfg = match arg(args, "--tracker-config") {
            Some(p) => match rart_spatial::TrackerConfig::from_json_file(p) {
                Ok(c) => c,
                Err(e) => { eprintln!("❌ {e}"); return 1 }
            },
            None => rart_spatial::TrackerConfig::default(),
        };
        if let Some(port) = arg(args, "--imu") {
            tcfg.backend = rart_spatial::BackendConfig::Rp2040Serial {
                port: port.to_string(),
            };
        } else if let Some(path) = arg(args, "--imu-bin") {
            tcfg.backend = rart_spatial::BackendConfig::Rp2040Bin {
                path: path.to_string(),
                realtime_pacing: true,
            };
        } else if args.iter().any(|a| a == "--pose-stdin") {
            tcfg.backend = rart_spatial::BackendConfig::JsonlStdin;
        } else if let Some(p) = arg(args, "--pose") {
            tcfg.backend = rart_spatial::BackendConfig::ReplayJsonl {
                path: p.to_string(),
            };
        } else if let Some(dps) = arg(args, "--orbit-dps") {
            match dps.parse::<f64>() {
                Ok(v) => tcfg.backend = rart_spatial::BackendConfig::Orbit { dps: v },
                Err(e) => { eprintln!("❌ --orbit-dps 解析失败: {e}"); return 2 }
            }
        } else if arg(args, "--tracker-config").is_none() {
            tcfg.backend = rart_spatial::BackendConfig::Static {
                yaw_deg: effective_yaw,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            };
        }
        if let Some(cal_path) = arg(args, "--calibration") {
            match rart_spatial::CalibrationProfile::from_json_file(cal_path) {
                Ok(c) => tcfg.calibration = c,
                Err(e) => { eprintln!("❌ {e}"); return 1 }
            }
        }
        if let Some(ypr_s) = arg(args, "--mount-ypr") {
            match parse_ypr_csv(ypr_s) {
                Ok(ypr) => tcfg.calibration.mount_ypr_deg = ypr,
                Err(e) => { eprintln!("❌ {e}"); return 2 }
            }
        }
        if calibrate_wizard {
            let port_spec = match &tcfg.backend {
                rart_spatial::BackendConfig::Rp2040Serial { port } => port.clone(),
                _ => {
                    eprintln!("❌ --calibrate-wizard 仅支持 --imu 实机串口模式");
                    return 2;
                }
            };
            let stat_s = calibrate_bias_s.unwrap_or(2.0);
            match run_interactive_imu_calibration(
                &port_spec,
                stat_s,
                arg(args, "--save-calibration"),
                true,
            ) {
                Ok((prof, resolved_port)) => {
                    tcfg.calibration = prof;
                    tcfg.backend = rart_spatial::BackendConfig::Rp2040Serial {
                        port: resolved_port,
                    };
                    tcfg.startup_bias_cal_s = None;
                    tcfg.recenter_on_start = true;
                }
                Err(e) => {
                    eprintln!("❌ 交互式标定失败: {e}");
                    return 1;
                }
            }
        } else if let Some(sec) = calibrate_bias_s {
            tcfg.startup_bias_cal_s = Some(sec);
            tcfg.startup_calibrate_mount_tilt = calibrate_mount;
        }
        if face_source {
            tcfg.reference_yaw_deg = source_yaw_deg;
            tcfg.recenter_on_start = true;
        } else if arg(args, "--yaw-deg").is_some() {
            tcfg.reference_yaw_deg = yaw;
        }
        if auto_yaw_recenter {
            tcfg.auto_yaw_recenter.enabled = true;
        }
        if let Some(save_p) = arg(args, "--save-calibration") {
            tcfg.save_calibration_on_exit = Some(save_p.to_string());
        }
        rart_spatial::PoseDriver::Tracker(tcfg)
    } else if let Some(p) = arg(args, "--pose") {
        match ReplayPose::from_jsonl(p) {
            Ok(rp) => rart_spatial::PoseDriver::Replay(rp),
            Err(e) => { eprintln!("❌ {e}"); return 1 }
        }
    } else if let Some(dps) = arg(args, "--orbit-dps") {
        match dps.parse::<f64>() {
            Ok(v) => rart_spatial::PoseDriver::OrbitDps(v),
            Err(e) => { eprintln!("❌ --orbit-dps 解析失败: {e}"); return 2 }
        }
    } else if args.iter().any(|a| a == "--pose-stdin") {
        rart_spatial::PoseDriver::StdinJsonl
    } else {
        rart_spatial::PoseDriver::Static(StaticPose::yaw_deg(effective_yaw).0)
    };

    let (device, device_fs, device_ch) =
        match rart_spatial::realtime::cpal_out::select_output_device(arg(args, "--device")) {
            Ok(x) => x,
            Err(e) => { eprintln!("❌ {e}"); return 1 }
        };

    let b = match rart_core::bundle::Bundle::read(bundle_dir) {
        Ok(b) => b,
        Err(e) => { eprintln!("❌ 读产物失败: {e}"); return 1 }
    };
    let map = match rart_core::hrtf::Map::from_file(hrtf) {
        Ok(m) => m,
        Err(e) => { eprintln!("❌ 读 HRTF 失败: {e}"); return 1 }
    };
    let input = match std::fs::read(inp) {
        Ok(v) => v,
        Err(e) => { eprintln!("❌ 读 {inp} 失败: {e}"); return 1 }
    };
    let audio = match read_wav(&input) {
        Ok(a) => a,
        Err(e) => { eprintln!("❌ 解析 WAV 失败: {e}"); return 1 }
    };

    let eng = match BinauralEngine::new(&b, &scene, &map, src_idx, device_fs, block) {
        Ok(e) => e,
        Err(e) => { eprintln!("❌ 建引擎失败: {e}"); return 1 }
    };

    let conv_ms = block as f64 / device_fs * 1e3;
    let max_t60 = eng.diag.t60_sabine.iter().copied().fold(0.5f64, f64::max).clamp(0.5, 4.0);
    println!("=== 实时播放（cpal）===");
    println!("设备       {} @ {:.0} Hz / {} ch",
             cpal::traits::DeviceTrait::name(&device).unwrap_or_else(|_| "<unknown>".into()),
             device_fs, device_ch);
    println!("输入       {} ({:.2} s @ {:.0} Hz{})",
             inp, audio.frames() as f64 / audio.fs, audio.fs,
             if (audio.fs - device_fs).abs() >= 0.5 { " → 重采样至设备率" } else { "" });
    println!("场景       声源 {} @ {:?} ⇒ 听者 {:?}",
             scene.sources[src_idx].name, scene.sources[src_idx].pos, scene.listener);
    if face_source {
        if calibrate_wizard {
            println!("头追校准   已完成交互式三维标定，当前正对方向已对齐声源（世界 yaw {:.1}°）", source_yaw_deg);
        } else if let Some(sec) = calibrate_bias_s {
            println!("头追校准   开机保持当前姿态静止 {:.1} s，自动标定零偏{}并对齐声源方向（世界 yaw {:.1}°）",
                     sec, if calibrate_mount { "与水平安装外参" } else { "" }, source_yaw_deg);
        } else {
            println!("头追对齐   开机瞬时姿态自动对齐声源方向（世界 yaw {:.1}°）", source_yaw_deg);
        }
    }
    println!("延迟预算   位姿缓冲 {:.2} ms + 卷积块 {:.2} ms + 宿主输出缓冲",
             pose_buffer_ms, conv_ms);
    for w in &eng.diag.warnings {
        println!("⚠️ {w}");
    }

    let rt_cfg = rart_spatial::RealtimeConfig {
        pose_buffer_us: (pose_buffer_ms.max(0.0) * 1e3).round() as u64,
        max_turn_dps: 800.0,
        initial_pose: StaticPose::yaw_deg(effective_yaw).0,
        gain: 10f64.powf(gain_db / 20.0) as f32,
        looping,
        tail_drain_s: max_t60,
    };

    let mono = audio.mono();
    match rart_spatial::realtime::cpal_out::run_live_playback(
        device,
        eng,
        &mono,
        audio.fs,
        rt_cfg,
        driver,
        max_duration_s,
    ) {
        Ok(s) => {
            println!("\n=== 播放完成 ===");
            println!(
                "时长 {:.2} s | 块 {} | 帧 {} | 位姿消费 {}（丢弃 {}）| IR 更新 {}",
                s.elapsed_s, s.blocks_rendered, s.frames_written,
                s.poses_consumed, s.poses_dropped, s.ir_updates
            );
            println!(
                "回调最慢 {} µs（块预算 {:.0} µs）| 峰值 {:.1} dBFS | 削波样本 {}",
                s.max_callback_us, conv_ms * 1e3, s.peak_dbfs, s.clipped_samples
            );
            if let Some(ts) = &s.tracker_snapshot {
                println!(
                    "头追状态   {} | 输出 {} 帧 | 重锚 {} 次 | 降级/恢复 {}/{} | CRC错 {} | 丢失帧 {}",
                    ts.mode,
                    ts.poses_emitted,
                    ts.recenter_count,
                    ts.degrade_count,
                    ts.recover_count,
                    ts.telemetry.bad_crc,
                    ts.telemetry.seq_gaps,
                );
                let b = ts.calibration.gyro_bias_dps;
                let m = ts.calibration.mount_ypr_deg;
                println!(
                    "标定档案   mount=[{:.1}, {:.1}, {:.1}]° | gyro_bias=[{:.3}, {:.3}, {:.3}] dps | yaw_tare={:.1}°",
                    m[0], m[1], m[2], b[0], b[1], b[2], ts.calibration.yaw_tare_deg
                );
            }
            0
        }
        Err(e) => {
            eprintln!("❌ 实时播放失败: {e}");
            1
        }
    }
}
