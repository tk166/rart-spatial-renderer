//! **端到端判据**：合成鞋盒房间产物 → 建引擎 → 渲染 → 输出必须
//! ① 不是静音 ② 没有 NaN ③ 左右不同（HRTF 真的起作用）④ 早/晚都在。
//!
//! 没有真产物也能验，是因为产物格式是纯数据的：几何 + 材质 + 极点就够建引擎。

use std::collections::BTreeMap;

use rart_core::bundle::{
    Bundle, Geometry, Manifest, Material, Materials, Poles, Topology, FORMAT_VERSION,
};
use rart_core::hrtf::Map;
use rart_core::pose::math::Quat;
use rart_spatial::{BinauralEngine, Scene};

/// 4 × 3 × 2.5 m 的鞋盒，**法向朝内**（把外向绕序反过来）。
fn box_bundle() -> Bundle {
    let (x, y, z) = (4.0f32, 3.0f32, 2.5f32);
    let v = [
        0.0, 0.0, 0.0,  x, 0.0, 0.0,  x, y, 0.0,  0.0, y, 0.0,
        0.0, 0.0, z,    x, 0.0, z,    x, y, z,    0.0, y, z,
    ];
    // 外向绕序的 12 个三角形
    let mut tri: Vec<u32> = vec![
        0, 1, 2, 0, 2, 3,      // z=0
        4, 6, 5, 4, 7, 6,      // z=z
        0, 4, 5, 0, 5, 1,      // y=0
        3, 2, 6, 3, 6, 7,      // y=y
        0, 3, 7, 0, 7, 4,      // x=0
        1, 5, 6, 1, 6, 2,      // x=x
    ];
    // 反过来 ⇒ 法向朝内（REF01 的坑：朝外会让 T60 差几个数量级）
    for c in tri.chunks_exact_mut(3) { c.swap(1, 2) }

    let mut materials = BTreeMap::new();
    materials.insert("wall".to_string(), Material {
        absorption: vec![0.15, 0.15, 0.2, 0.25, 0.3, 0.35],
        scattering: vec![0.1; 6],
        // `[2026-12-14]` 手写 `Material` 时漏了 `transmission_loss` ⇒ 本测试**编不过**。
        // 它有 `#[serde(default)]`（从 JSON 读时自动补空），但 Rust 结构体字面量必须写全。
        // ⚠️ 空 = 该材质**永不产生透射路径**（EVAL10 §2 的设计红线），所以这里填空是正确的。
        transmission_loss: vec![],
    });
    Bundle {
        manifest: Manifest {
            version: FORMAT_VERSION, created_at: "test".into(), generator: "engine_smoke".into(),
            files: Default::default(), recipe: Default::default(),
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
        poles: Poles { modes: vec![], modes_per_band: Default::default(),
                        band_summary: Vec::new(), paths: None },
        kernels: None,
        fem_modes: None,
        topology: Topology {
            open_edges: 0, nonmanifold_edges: 0, degenerate_triangles: 0,
            surface_m2: 2.0 * (x as f64 * y as f64 + y as f64 * z as f64 + x as f64 * z as f64),
            volume_m3: x as f64 * y as f64 * z as f64,
            normals_inward: true, mean_absorption: vec![0.2; 6],
        },
    }
}

fn hrtf() -> Map {
    Map::parse(include_bytes!("assets/sadie2_d1_az30_el15.sahrf")).expect("HRTF fixture")
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed | 1;
    (0..n).map(|_| {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        (((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32
    }).collect()
}

#[test]
fn engine_renders_binaural_from_synthetic_bundle() {
    let b = box_bundle();
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source { name: "s".into(), pos: [0.5, 0.5, 0.5], gain_db: 0.0 }],
    };
    let map = hrtf();
    let (fs, block) = (48000.0, 128);
    let mut eng = BinauralEngine::new(&b, &scene, &map, 0, fs, block).expect("建引擎");

    println!("平面组 {} / 一阶反射 {} 条 / 直达 {:.2} ms",
             eng.diag.n_groups, eng.diag.n_early, eng.diag.direct_delay_ms);
    assert!(eng.diag.warnings.is_empty(), "正常摆位不该有警告: {:?}", eng.diag.warnings);
    println!("逐带 Sabine T60 {:.2?}", eng.diag.t60_sabine);

    // ① 房间里必须有直达 + 反射（12 面鞋盒，6 个平面组，至少 3 条反射在 80 ms 内）
    assert_eq!(eng.diag.n_groups, 6, "鞋盒应识别出 6 个平面组");
    assert!(eng.diag.direct_delay_ms > 0.0);
    assert!(eng.diag.t60_sabine.iter().all(|t| t.is_finite() && *t > 0.0), "Sabine T60 必须有限且 > 0");

    // ② 渲染 50 块：不能是静音、不能有 NaN
    let x = noise(block * 50, 0xC0FFEE);
    let (mut l, mut r) = (Vec::new(), Vec::new());
    for c in x.chunks(block) {
        let (ol, or) = eng.render_block(c, Quat::IDENTITY);
        l.extend_from_slice(&ol);
        r.extend_from_slice(&or);
    }
    let e = |v: &[f32]| v.iter().map(|a| (*a as f64) * (*a as f64)).sum::<f64>();
    let (el, er) = (e(&l), e(&r));
    println!("能量 L {el:.3e} / R {er:.3e}（比值 {:.2} dB）", 10.0 * (el / er).log10());
    assert!(el > 0.0 && er > 0.0, "输出是静音");
    assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()), "输出里有 NaN/Inf");

    // ③ 左右必须不同：声源在左前方，HRTF + 反射 ⇒ 两耳能量比不应是 0 dB
    let ratio_db = 10.0 * (el / er).log10();
    assert!(ratio_db.abs() > 0.5, "左右几乎一样（{ratio_db:.2} dB）⇒ HRTF 没起作用");

    // ④ 转头必须改变输出（绕 +Z 水平偏航 45°，否则位姿链路断了）
    let mut eng2 = BinauralEngine::new(&b, &scene, &map, 0, fs, block).unwrap();
    let (mut l2, mut r2) = (Vec::new(), Vec::new());
    let yaw = Quat::from_ypr_deg(45.0, 0.0, 0.0);
    for c in x.chunks(block) {
        let (ol, or) = eng2.render_block(c, yaw);
        l2.extend_from_slice(&ol);
        r2.extend_from_slice(&or);
    }
    let diff: f64 = l.iter().zip(&l2).map(|(a, b)| (a - b).abs() as f64).sum();
    println!("水平转头 45° 后左耳总差异 {diff:.3e}");
    assert!(diff > 1e-3, "水平转头未显著改变输出（diff={diff:.3e}）⇒ 位姿链路或旋转轴错误");
}

#[test]
fn engine_rejects_missing_source() {
    let b = box_bundle();
    let scene = Scene { listener: [2.0, 1.5, 1.25], sources: vec![] };
    let err = match BinauralEngine::new(&b, &scene, &hrtf(), 0, 48000.0, 128) {
        Ok(_) => panic!("缺声源应报错"),
        Err(e) => e,
    };
    println!("预期报错：{err}");
    assert!(err.contains("没有第 0 个声源"));
}

/// **CLI 端到端**：把合成产物写到磁盘，跑真二进制渲染一段 WAV。
///
/// 这条判据专门盯"库能跑但命令行接错线"这类问题（参数名、路径、退出码）。
#[test]
fn cli_renders_wav_end_to_end() {
    use rart_spatial::wav::{write_wav_16, Audio};

    let dir = std::env::temp_dir().join("rart_spatial_cli");
    let bundle_dir = dir.join("bundle");
    std::fs::create_dir_all(&dir).unwrap();
    let b = box_bundle();
    b.write(&bundle_dir).expect("写产物");

    // 输入：0.3 s 的正弦
    let fs = 48000.0;
    let n = (0.3 * fs) as usize;
    let mono: Vec<f32> = (0..n).map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / fs).sin() as f32 * 0.3).collect();
    let in_wav = dir.join("in.wav");
    write_wav_16(&Audio { fs, channels: vec![mono] }, &in_wav).unwrap();

    let hrtf_path = dir.join("h.sahrf");
    std::fs::write(&hrtf_path, include_bytes!("assets/sadie2_d1_az30_el15.sahrf")).unwrap();

    // ⚠️ 必须给正常场景：`Scene::default()` 的听者/声源正好贴在 y=0 墙上，
    // 一阶反射会退化（这是真实用户也会踩的坑，所以引擎里加了警告）。
    let scene_path = dir.join("scene.json");
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source { name: "s".into(), pos: [0.5, 0.5, 0.5], gain_db: 0.0 }],
    };
    std::fs::write(&scene_path, scene.to_json_pretty()).unwrap();

    let out_wav = dir.join("out.wav");
    let exe = env!("CARGO_BIN_EXE_rart-spatial");
    let o = std::process::Command::new(exe)
        .args(["render",
               "--bundle", bundle_dir.to_str().unwrap(),
               "--hrtf", hrtf_path.to_str().unwrap(),
               "--in", in_wav.to_str().unwrap(),
               "--out", out_wav.to_str().unwrap(),
               "--scene", scene_path.to_str().unwrap(),
               "--yaw-deg", "25"])
        .output().expect("跑 CLI");
    let stdout = String::from_utf8_lossy(&o.stdout);
    println!("---- CLI stdout ----\n{stdout}{}", String::from_utf8_lossy(&o.stderr));
    assert!(stdout.contains("一阶反射 6 条"), "正常场景应找到 6 条一阶反射：\n{stdout}");
    assert!(o.status.success(), "CLI 退出码 {}", o.status);

    let back = rart_spatial::wav::read_wav(&std::fs::read(&out_wav).unwrap()).unwrap();
    assert_eq!(back.n_ch(), 2, "输出必须是双耳");
    let (l, r) = (&back.channels[0], &back.channels[1]);
    let e = |v: &[f32]| v.iter().map(|a| (*a as f64) * (*a as f64)).sum::<f64>();
    assert!(e(l) > 0.0 && e(r) > 0.0, "输出是静音");
    assert!((10.0 * (e(l) / e(r)).log10()).abs() > 0.2, "左右没有差别");
    assert!(l.iter().chain(r.iter()).all(|v| v.abs() <= 1.0), "削波了");

    // 再跑 info（读同一份产物）
    let o2 = std::process::Command::new(exe).args(["info", bundle_dir.to_str().unwrap()])
        .output().unwrap();
    println!("---- info ----\n{}", String::from_utf8_lossy(&o2.stdout));
    assert!(o2.status.success());
    let _ = std::fs::remove_dir_all(&dir);
}

/// 产物往返必须**逐字段一致**——否则"读回来的房间"和"建出来的房间"不是同一个。
#[test]
fn bundle_roundtrip_preserves_geometry() {
    let b = box_bundle();
    let dir = std::env::temp_dir().join("rart_rt_geom");
    let _ = std::fs::remove_dir_all(&dir);
    b.write(&dir).expect("写");
    let back = Bundle::read(&dir).expect("读");
    let (a, z) = (&b.geometry, &back.geometry);
    println!("三角形 {} → {}，顶点 {} → {}", a.num_triangles(), z.num_triangles(), a.vertices.len(), z.vertices.len());
    println!("patch_ids {:?} → {:?}", &a.patch_ids[..a.patch_ids.len().min(12)], &z.patch_ids[..z.patch_ids.len().min(12)]);
    println!("material_ids {:?} → {:?}", &a.material_ids[..a.material_ids.len().min(12)], &z.material_ids[..z.material_ids.len().min(12)]);
    println!("normals[0..6] {:?} → {:?}", &a.normals[..6.min(a.normals.len())], &z.normals[..6.min(z.normals.len())]);
    assert_eq!(a.vertices, z.vertices, "顶点变了");
    assert_eq!(a.triangles, z.triangles, "三角形变了");
    assert_eq!(a.patch_ids, z.patch_ids, "patch_ids 变了");
    assert_eq!(a.material_ids, z.material_ids, "material_ids 变了");
    let _ = std::fs::remove_dir_all(&dir);
}

// ══════════════════════════════════════════════════════════════════════════
// `PLAN22_4` 的 I1（P0）：**5 带产物的频带对齐必须在生产路径上真的生效**
//
// 背景：`engine.rs` 曾用 `band_centers(bundle)` 当槽位中心，它先填默认 6 带、
// 再用产物覆写前 N 格 ⇒ 5 带产物得到 `[250,500,1000,2000,4000,4000]`：
// 槽位 0（下游当 125 Hz）拿到 250 Hz 的 α、2 kHz 消失、且 `missing` 为空 ⇒ 零告警。
// 这三条判据分别钉住「槽位语义」「填充值」「告警可见」。
// ══════════════════════════════════════════════════════════════════════════

/// 把 `box_bundle()` 改成一份 **5 带**产物（250…4000 Hz），α 逐带单调递增便于定位。
fn five_band_bundle() -> Bundle {
    let mut b = box_bundle();
    b.materials.band_centers_hz = vec![250.0, 500.0, 1000.0, 2000.0, 4000.0];
    let m = b.materials.materials.get_mut("wall").unwrap();
    m.absorption = vec![0.10, 0.20, 0.30, 0.40, 0.50];
    m.scattering = vec![0.10, 0.20, 0.30, 0.40, 0.50];
    b
}

/// **判据 1（槽位语义）**：5 带产物必须落到对应倍频程槽位。
///
/// `α = [0.10(250), 0.20(500), 0.30(1k), 0.40(2k), 0.50(4k)]` ⇒
/// 槽位 1..5 应分别为 `0.10/0.20/0.30/0.40/0.50`，槽位 0（125 Hz）无源数据。
#[test]
fn five_band_aligns_onto_octave_slots() {
    let b = five_band_bundle();
    let (alpha, _scatter, _w) = rart_spatial::align_bands(&b);
    let row = alpha[0];
    println!("对齐后槽位 = {row:?}");
    assert_eq!(row[1], 0.10, "槽位 1 应是 250 Hz 的 α");
    assert_eq!(row[2], 0.20, "槽位 2 应是 500 Hz 的 α");
    assert_eq!(row[3], 0.30, "槽位 3 应是 1000 Hz 的 α");
    assert_eq!(row[4], 0.40, "槽位 4 应是 2000 Hz 的 α");
    assert_eq!(row[5], 0.50, "槽位 5 应是 4000 Hz 的 α");
}

/// **判据 2（填充值）**：无源数据的槽位用**该材质均值**填，**不是 0**。
///
/// `0` = 全反射，是最坏的选择（会让 125 Hz 凭空多一面刚性墙）。
#[test]
fn missing_slot_uses_material_mean_not_zero() {
    let b = five_band_bundle();
    let (alpha, _s, _w) = rart_spatial::align_bands(&b);
    let mean = (0.10 + 0.20 + 0.30 + 0.40 + 0.50) / 5.0;
    assert!((alpha[0][0] - mean).abs() < 1e-12,
            "槽位 0 应是该材质均值 {mean}，实际 {}", alpha[0][0]);
    assert!(alpha[0][0] > 1e-6, "槽位 0 绝不许是 0（0 = 全反射）");
}

/// **判据 3（告警可见）**：5 带产物必须产出**非空** `warnings`，且能定位到槽位。
///
/// 这条是 I1 的核心：旧实现在这里给出 `missing = []` ⇒ **静默错配**。
#[test]
fn five_band_emits_warning() {
    let b = five_band_bundle();
    let (_a, _s, w) = rart_spatial::align_bands(&b);
    println!("warnings = {w:?}");
    assert!(!w.is_empty(), "5 带产物缺少 125 Hz ⇒ 必须有告警，实际为空");
    assert!(w.iter().any(|s| s.contains("[0]")),
            "告警必须指出哪个槽位缺数据（应含 [0]），实际 {w:?}");
}

/// **判据 4（恒等）**：6 带产物必须**逐位不变**（对齐是恒等变换）。
///
/// 否则"对齐"会悄悄改动正常产物的数值。
#[test]
fn six_band_align_is_identity() {
    let b = box_bundle();
    let (alpha, scatter, w) = rart_spatial::align_bands(&b);
    let m = &b.materials.materials["wall"];
    assert_eq!(alpha[0], m.absorption.as_slice(), "6 带吸声必须恒等");
    assert_eq!(scatter[0], m.scattering.as_slice(), "6 带散射必须恒等");
    assert!(w.is_empty(), "6 带产物不该有告警，实际 {w:?}");
}

// ══════════════════════════════════════════════════════════════════════════
// `PLAN22_6` 的 R-5：**5 带产物的晚期尾 T60（band_summary & modes）也必须按频率对齐**
// ══════════════════════════════════════════════════════════════════════════

#[test]
fn five_band_summary_aligns_late_t60() {
    use rart_core::bundle::BandSummary;
    let mut b = five_band_bundle();
    let freqs = [250.0, 500.0, 1000.0, 2000.0, 4000.0];
    let t30s = [1.2, 1.4, 1.6, 1.8, 2.0];
    b.poles.band_summary = freqs.iter().zip(t30s.iter()).map(|(&f, &t)| BandSummary {
        band_hz: f,
        method: "edc".into(),
        count: 4,
        t30_s: Some(t),
        t20_s: Some(t),
        edt_s: None,
        fit_rms_db: Some(0.1),
        record_short: false,
        tail_db: Some(-60.0),
    }).collect();

    let (t, methods, ok) = rart_spatial::align_band_t60(&b, rart_core::Convention::default());
    assert!(t[0].is_nan(), "5 带缺 125 Hz ⇒ 槽位 0 应为 NaN（退回 Sabine），实际 {}", t[0]);
    for i in 0..5 {
        assert_eq!(t[i + 1], t30s[i], "槽位 {} 应拿到 {} Hz 的 T30", i + 1, freqs[i]);
        assert_eq!(methods[i + 1], "EDC");
    }
    assert_eq!(methods[0], "fallback-sabine");
    assert!(!ok, "缺 125 Hz 的 5 带产物不该标为全 6 带可验收");
}

#[test]
fn five_band_modes_align_late_t60() {
    use rart_core::bundle::Mode;
    let mut b = five_band_bundle();
    b.poles.band_summary.clear();
    let t60s = [1.2, 1.4, 1.6, 1.8, 2.0];
    b.poles.modes = t60s.iter().enumerate().map(|(i, &t)| Mode {
        band: (i + 1) as u32,
        t60: t,
        left: vec![1.0],
        right: vec![1.0],
    }).collect();

    let (t, _methods, _ok) = rart_spatial::align_band_t60(&b, rart_core::Convention::default());
    assert!(t[0].is_nan(), "5 带 modes 缺 125 Hz ⇒ 槽位 0 应为 NaN，实际 {}", t[0]);
    for i in 0..5 {
        assert!((t[i + 1] - t60s[i]).abs() < 1e-12, "槽位 {} 应为 {}", i + 1, t60s[i]);
    }
}

// ══════════════════════════════════════════════════════════════════════════
// `PLAN23_1 Phase A` 门禁：`S-P0-1`（ITDG 对齐）、`S-P0-2`（直达指向性方向）、
// `S-P0-4`（多采样率 HRTF 自动重采样）、`P1-9`（record_short 不喂给晚期尾）
// ══════════════════════════════════════════════════════════════════════════

/// **Phase A 门禁 (`S-P0-1`)**：直达声在 `t=0`，一阶早期反射必须在相对延迟
/// `ITDG = (d1 + d2 - r) / c` 到达（而非绝对延迟 `(d1 + d2) / c`）。
#[test]
fn early_itdg_matches_path_difference_relative_to_direct() {
    // 10 × 10 × 2.5 m 扁房间，声源/听者相距 r=6 m，最近反射面为地/顶（z=0, z=2.5），
    // d1+d2 = 2·√(3² + 1.25²) = 6.5000 m ⇒ 理论 ITDG = (6.5 - 6.0)/343 = 1.458 ms，
    // 而绝对延迟是 6.5/343 = 18.95 ms（相差 17.5 ms = 840 样本，肉眼可分）。
    let (x, y, z) = (10.0f32, 10.0f32, 2.5f32);
    let mut b = box_bundle();
    b.geometry.vertices = vec![
        0.0, 0.0, 0.0,  x, 0.0, 0.0,  x, y, 0.0,  0.0, y, 0.0,
        0.0, 0.0, z,    x, 0.0, z,    x, y, z,    0.0, y, z,
    ];
    b.topology.volume_m3 = (x * y * z) as f64;
    b.topology.surface_m2 = 2.0 * (x * y + y * z + x * z) as f64;
    // 把墙吸声调低让一阶反射清晰可见；晚期 T60 设很小减少背景干扰
    let m = b.materials.materials.get_mut("wall").unwrap();
    m.absorption = vec![0.05; 6];
    m.scattering = vec![0.0; 6];

    let scene = Scene {
        listener: [8.0, 5.0, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s".into(),
            pos: [2.0, 5.0, 1.25],
            gain_db: 0.0,
        }],
    };
    let fs = 48000.0;
    let block = 128;
    let mut eng = BinauralEngine::new(&b, &scene, &hrtf(), 0, fs, block).expect("engine");
    // ① 精确检查引擎内部配置：直达 delay_s == 0，最短一阶反射严格等于 (6.5 - 6.0) / 343.0
    let (d_dir, early_d) = eng.direct_and_early_delays_s();
    assert!((d_dir - 0.0).abs() < 1e-12, "直达声应已对齐到 0 s，实得 {d_dir}");
    let min_early_s = early_d.iter().copied().fold(f64::INFINITY, f64::min);
    let expected_itdg_s = (6.5 - 6.0) / 343.0;
    assert!(
        (min_early_s - expected_itdg_s).abs() < 1.0 / fs,
        "最短一阶反射 ITDG 偏差超 1 样本：实得 {:.6} s vs 理论 {:.6} s（若未减直达时延会是 {:.6} s）",
        min_early_s,
        expected_itdg_s,
        6.5 / 343.0
    );

    // ② 脉冲响应端到端校验：直达峰之后 +70 样本（1.46 ms，早于 FDN 最小延迟线 6.5 ms）处必须出现清晰首反射峰
    let mut imp = vec![0.0f32; block * 8];
    imp[0] = 1.0;
    let mut out_l = Vec::new();
    for ch in imp.chunks(block) {
        let (l, _r) = eng.render_block(ch, Quat::IDENTITY);
        out_l.extend_from_slice(&l);
    }
    let (direct_idx, direct_peak) = out_l[..512]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, &v)| (i, v.abs()))
        .unwrap();
    let expected_itdg_samp = (expected_itdg_s * fs).round() as usize;
    let win_lo = direct_idx + expected_itdg_samp.saturating_sub(12);
    let win_hi = (direct_idx + expected_itdg_samp + 12).min(out_l.len());
    let early_window_peak = out_l[win_lo..win_hi]
        .iter()
        .fold(0.0f32, |a, &v| a.max(v.abs()));
    println!(
        "ITDG 校验：min_early={:.3} ms (理论 {:.3} ms), 直达峰 idx={direct_idx} peak={direct_peak:.4}, +{expected_itdg_samp} samp 窗内峰={early_window_peak:.4}",
        min_early_s * 1e3, expected_itdg_s * 1e3
    );
    assert!(
        early_window_peak > direct_peak * 0.25,
        "一阶反射未出现在理论 ITDG (+{expected_itdg_samp} 样本) 处：early={early_window_peak:.4} vs direct={direct_peak:.4}"
    );
}

/// **Phase A 门禁 (`S-P0-2` + `P1-9`)**：非对称指向性声源在「正对听者」与「背对听者」以及
/// 左右非对称指向下，直达声能量必须与物理发射方向（声源→听点）及右手方位角一致。
#[test]
fn asymmetric_directivity_front_vs_back_and_left_right() {
    use rart_core::render::directivity::Directivity;

    // 高度不对称的指向性网格：正前 0° = 0 dB，左 +90° = -3 dB，右 -90° = -18 dB，正后 ±180° = -24 dB
    let json = r#"{
        "az_deg": [-180, -90, 0, 90, 180],
        "el_deg": [0],
        "gains_db": [[
            [-24,-24,-24,-24,-24,-24],
            [-18,-18,-18,-18,-18,-18],
            [0,0,0,0,0,0],
            [-3,-3,-3,-3,-3,-3],
            [-24,-24,-24,-24,-24,-24]
        ]],
        "source": "asym-test"
    }"#;
    let dir = Directivity::from_json(json).unwrap();

    // 大吸声房间使早反射极弱，首块前段由直达声主导
    let mut b = box_bundle();
    b.materials.materials.get_mut("wall").unwrap().absorption = vec![0.95; 6];
    // 声源在 [1.0, 1.5, 1.25]，听者在 [3.0, 1.5, 1.25] ⇒ 声源→听点方向为 +X = [1, 0, 0]
    let scene = Scene {
        listener: [3.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s".into(),
            pos: [1.0, 1.5, 1.25],
            gain_db: 0.0,
        }],
    };
    let fs = 48000.0;
    let block = 128;
    let map = hrtf();

    let direct_energy = |aim: [f64; 3]| -> f64 {
        let mut eng = BinauralEngine::new_with_source(&b, &scene, &map, 0, fs, block, &dir, aim)
            .expect("engine");
        let mut x = vec![0.0f32; block];
        x[0] = 1.0;
        let (l0, r0) = eng.render_block(&x, Quat::IDENTITY);
        let (l1, r1) = eng.render_block(&vec![0.0f32; block], Quat::IDENTITY);
        let mut e = 0.0f64;
        for &v in l0.iter().chain(r0.iter()).chain(l1.iter()).chain(r1.iter()) {
            e += (v as f64) * (v as f64);
        }
        e
    };

    let e_front = direct_energy([1.0, 0.0, 0.0]);   // 朝 +X 正对听者（0° = 0 dB）
    let e_back = direct_energy([-1.0, 0.0, 0.0]);   // 朝 -X 背对听者（180° = -24 dB）
    // 朝 -Y 看时，右手系左侧是 +X（听者在 +X ⇒ az = +90° = -3 dB）
    let e_left = direct_energy([0.0, -1.0, 0.0]);
    // 朝 +Y 看时，右手系右侧是 +X（听者在 +X ⇒ az = -90° = -18 dB）
    let e_right = direct_energy([0.0, 1.0, 0.0]);

    let fb_db = 10.0 * (e_front / e_back.max(1e-30)).log10();
    let lr_db = 10.0 * (e_left / e_right.max(1e-30)).log10();
    println!("前后比 = {fb_db:+.2} dB（预期 ~+24 dB），左右比 = {lr_db:+.2} dB（预期 ~+15 dB）");
    assert!(fb_db > 15.0, "直达指向性前后方向反了！前后比仅 {fb_db:+.2} dB");
    assert!(lr_db > 8.0, "指向性局部方位角手性错误！左右比仅 {lr_db:+.2} dB");
}

/// **Phase A 门禁 (`P1-9`)**：`record_short == true` 的 `band_summary` 不得将不可信 `t30_s` 喂给晚期混响。
#[test]
fn record_short_band_summary_not_fed_as_t30() {
    use rart_core::bundle::BandSummary;
    let mut b = box_bundle();
    b.poles.band_summary = vec![
        BandSummary {
            band_hz: 125.0,
            method: "edc".into(),
            count: 4,
            t30_s: Some(0.42), // 不可信的短记录 T30
            t20_s: None,
            edt_s: None,
            fit_rms_db: Some(0.5),
            record_short: true,
            tail_db: Some(-18.0),
        },
        BandSummary {
            band_hz: 250.0,
            method: "edc".into(),
            count: 4,
            t30_s: Some(0.90),
            t20_s: Some(1.10),
            edt_s: None,
            fit_rms_db: Some(0.3),
            record_short: true,
            tail_db: Some(-28.0),
        },
    ];
    let (t, methods, ok) = rart_spatial::align_band_t60(&b, rart_core::Convention::default());
    assert!(t[0].is_nan(), "record_short 且无 t20 时应退回 NaN（Sabine），实得 {}", t[0]);
    assert_eq!(methods[0], "fallback-sabine");
    assert!((t[1] - 1.10).abs() < 1e-12, "record_short 且有 t20 时应退回 t20=1.10，实得 {}", t[1]);
    assert_eq!(methods[1], "EDC-t20-short");
    assert!(!ok, "含 record_short 频带不得标记为可验收");
}

/// **Phase A 门禁 (`S-P0-4`)**：48 kHz HRTF 在 44.1 kHz 与 96 kHz 设备采样率下自动重采样且正常工作。
#[test]
fn engine_auto_resamples_hrtf_at_44100_and_96000() {
    let b = box_bundle();
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s".into(),
            pos: [2.0, 2.5, 1.25], // 正左方 (+Y)
            gain_db: 0.0,
        }],
    };
    let map = hrtf();
    for fs in [44100.0f64, 96000.0f64] {
        let mut eng = BinauralEngine::new(&b, &scene, &map, 0, fs, 128).expect("engine");
        assert!(
            eng.diag.warnings.iter().any(|w| w.contains("自动窗控 sinc 重采样")),
            "fs={fs} 应在诊断中提示 HRTF 自动重采样：{:?}",
            eng.diag.warnings
        );
        let x = noise(128 * 16, 0xBEEF);
        let (mut el, mut er) = (0.0f64, 0.0f64);
        for ch in x.chunks(128) {
            let (l, r) = eng.render_block(ch, Quat::IDENTITY);
            assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
            el += l.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            er += r.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        }
        let ild = 10.0 * (el / er.max(1e-30)).log10();
        println!("fs={fs}: 左侧声源 ILD={ild:+.2} dB");
        assert!(ild > 1.0, "fs={fs} 下左侧声源应左耳更响，实得 ILD={ild:+.2} dB");
    }
}

/// **Phase D 门禁**：当 `.sabundle` 包含独立 `fem_modes.bin` 时，`BinauralEngine`
/// 自动启用低频声压模态路（`ModalDrive::Pressure`），`diag.n_modal > 0`，并在本征频率处呈现清晰谐振。
#[test]
fn bundle_with_fem_modes_activates_pressure_modal_path() {
    let dir = std::env::temp_dir().join(format!("rart_spatial_fem_modes_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let mut b = box_bundle();
    // 在 4×3×2.5 m 房间网格上放入 1 阶 95 Hz 声压驻波模态（均匀振型 ψ=1，M_n 匹配房间体积）
    let f0 = 95.0f64;
    let c = 343.0f64;
    let vol = 30.0f64;
    let mass_norm = vol / (c * c); // (1/c²) ∫ 1² dV
    b.fem_modes = Some(rart_core::bundle::FemModes {
        dims: [3, 3, 2],
        origin: [0.0, 0.0, 0.0],
        spacing: 2.5,
        freq_hz: vec![f0],
        zeta: vec![0.03],
        mass_norm: vec![mass_norm],
        psi: vec![1.0f32; 3 * 3 * 2],
    });
    b.write(&dir).expect("write bundle with fem_modes");
    let b_read = Bundle::read(&dir).expect("read bundle with fem_modes");

    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s".into(),
            pos: [0.5, 0.5, 0.5],
            gain_db: 0.0,
        }],
    };
    let map = hrtf();
    let fs = 48000.0;
    let block = 128;
    let eng = BinauralEngine::new(&b_read, &scene, &map, 0, fs, block).expect("engine");
    assert_eq!(eng.diag.n_modal, 1, "应启用 1 阶 FEM 模态");
    assert!(
        eng.diag.modal_disabled_reason.is_empty(),
        "启用 fem_modes 时禁用原因应为空，实得 {:?}",
        eng.diag.modal_disabled_reason
    );

    // 用 95 Hz 纯音激励 vs 55 Hz 远离谐振纯音激励，95 Hz 稳态输出必须显著更强
    let eval_tone = |freq: f64| -> f64 {
        let mut e = BinauralEngine::new(&b_read, &scene, &map, 0, fs, block).unwrap();
        let n = block * 160;
        let x: Vec<f32> = (0..n)
            .map(|k| (2.0 * std::f64::consts::PI * freq * k as f64 / fs).sin() as f32)
            .collect();
        let mut ol = vec![0.0f32; block];
        let mut or = vec![0.0f32; block];
        let mut energy = 0.0f64;
        for (bi, ch) in x.chunks(block).enumerate() {
            e.render_block_into(ch, Quat::IDENTITY, &mut ol, &mut or);
            if bi >= 80 {
                energy += ol.iter().chain(or.iter()).map(|&v| (v as f64) * (v as f64)).sum::<f64>();
            }
        }
        energy
    };
    let e_res = eval_tone(f0);
    let e_off = eval_tone(55.0);
    println!("FEM 模态路验证：95 Hz 谐振能量={e_res:.3e} vs 55 Hz 非谐振={e_off:.3e}");
    assert!(
        e_res > e_off * 4.0,
        "95 Hz FEM 本征模态处响应应显著高于 55 Hz：res={e_res:.3e} off={e_off:.3e}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// **Phase D 门禁**：多声源共享房间 FDN 渲染图（`MultiSourceEngine`）
/// 必须满足：① 左/右声源独立定位正确；② 严格线性叠加（双源同播 == 左独奏 + 右独奏）；③ 共享晚场尾正常衰减。
#[test]
fn multi_source_shared_fdn_spatial_separation_and_superposition() {
    let b = box_bundle();
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![
            rart_spatial::Source { name: "left".into(), pos: [2.0, 2.5, 1.25], gain_db: 0.0 },
            rart_spatial::Source { name: "right".into(), pos: [2.0, 0.5, 1.25], gain_db: 0.0 },
        ],
    };
    let map = hrtf();
    let (fs, block) = (48000.0, 128);
    let n = block * 32;
    let mut x0 = noise(block * 16, 0xA11CE);
    x0.resize(n, 0.0);
    let mut x1 = noise(block * 16, 0xB0B0B);
    x1.resize(n, 0.0);
    let zeros = vec![0.0f32; n];

    let run = |a: &[f32], b_sig: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let mut eng = rart_spatial::MultiSourceEngine::new(&b, &scene, &map, fs, block).unwrap();
        assert_eq!(eng.num_sources(), 2);
        let (mut l, mut r) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut bl, mut br) = (vec![0.0f32; block], vec![0.0f32; block]);
        for k in (0..n).step_by(block) {
            eng.render_block_into(&[&a[k..k + block], &b_sig[k..k + block]], Quat::IDENTITY, &mut bl, &mut br);
            l.extend_from_slice(&bl);
            r.extend_from_slice(&br);
        }
        (l, r)
    };

    let (l_left, r_left) = run(&x0, &zeros);
    let (l_right, r_right) = run(&zeros, &x1);
    let (l_both, r_both) = run(&x0, &x1);

    let energy = |v: &[f32]| v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>();
    let ild_left = 10.0 * (energy(&l_left[..block * 16]) / energy(&r_left[..block * 16]).max(1e-30)).log10();
    let ild_right = 10.0 * (energy(&l_right[..block * 16]) / energy(&r_right[..block * 16]).max(1e-30)).log10();
    assert!(ild_left > 1.5, "左声源应偏左耳：ILD={ild_left:+.2} dB");
    assert!(ild_right < -1.5, "右声源应偏右耳：ILD={ild_right:+.2} dB");

    // 严格线性叠加：双源同播 == 左独奏 + 右独奏（共享 FDN 为 LTI）
    let max_err = l_both
        .iter()
        .zip(r_both.iter())
        .enumerate()
        .map(|(i, (&lb, &rb))| {
            (lb - (l_left[i] + l_right[i]))
                .abs()
                .max((rb - (r_left[i] + r_right[i])).abs())
        })
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-5, "多声源共享 FDN 应满足严格线性叠加，实得最大误差 {max_err:.3e}");

    // 停播后半段必须存在非零共享混响尾
    let tail_energy = energy(&l_both[block * 20..]) + energy(&r_both[block * 20..]);
    assert!(tail_energy > 1e-6, "多声源共享 FDN 混响尾不应为零：{tail_energy:.3e}");
}

/// **Phase 3 门禁 (`REV-P1-4`)**：1-source `MultiSourceEngine` 在含 `fem_modes` 的产物上
/// 必须与 `BinauralEngine` 的 6 带 RMS 一致（< 0.5 dB），确保共享 FDN 已施加
/// `conserve_first_order` 与 `f_x` 高通、无低频重复叠加。
#[test]
fn multi_source_single_with_fem_modes_matches_binaural_engine_per_band() {
    use rart_core::render::split::Lr4Split;
    use rart_core::room::absorption::OCTAVE_CENTERS_HZ;

    let mut b = box_bundle();
    let c = 343.0f64;
    let vol = 30.0f64;
    let mass_norm = vol / (c * c);
    b.fem_modes = Some(rart_core::bundle::FemModes {
        dims: [3, 3, 2],
        origin: [0.0, 0.0, 0.0],
        spacing: 2.5,
        freq_hz: vec![95.0, 145.0],
        zeta: vec![0.03, 0.035],
        mass_norm: vec![mass_norm, mass_norm],
        psi: vec![1.0f32; 2 * 3 * 3 * 2],
    });

    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s0".into(),
            pos: [0.6, 0.7, 0.8],
            gain_db: -3.0,
        }],
    };
    let map = hrtf();
    let (fs, block) = (48000.0, 128);
    let n_blocks = 240; // ~0.64 s
    let x = noise(block * n_blocks, 0x1234_5678);

    let mut bin = BinauralEngine::new(&b, &scene, &map, 0, fs, block).expect("binaural");
    let mut multi = rart_spatial::MultiSourceEngine::new(&b, &scene, &map, fs, block).expect("multi");
    assert_eq!(bin.diag.n_modal, 2);
    assert_eq!(multi.diag[0].n_modal, 2);

    let (mut bl_all, mut br_all) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    let (mut ml_all, mut mr_all) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len()));
    let (mut ol, mut or) = (vec![0.0f32; block], vec![0.0f32; block]);

    for ch in x.chunks(block) {
        bin.render_block_into(ch, Quat::IDENTITY, &mut ol, &mut or);
        bl_all.extend_from_slice(&ol);
        br_all.extend_from_slice(&or);

        multi.render_block_into(&[ch], Quat::IDENTITY, &mut ol, &mut or);
        ml_all.extend_from_slice(&ol);
        mr_all.extend_from_slice(&or);
    }

    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&s| s as f64).collect() };
    let sp = Lr4Split::new(fs, OCTAVE_CENTERS_HZ);
    let bin_l = sp.analyze(&to_f64(&bl_all));
    let bin_r = sp.analyze(&to_f64(&br_all));
    let mul_l = sp.analyze(&to_f64(&ml_all));
    let mul_r = sp.analyze(&to_f64(&mr_all));

    for (bi, &fc) in OCTAVE_CENTERS_HZ.iter().enumerate() {
        let rms = |a: &[f64], b: &[f64]| -> f64 {
            let e: f64 = a.iter().chain(b.iter()).map(|&v| v * v).sum();
            (e / (a.len() + b.len()) as f64).sqrt().max(1e-30)
        };
        let r_bin = rms(&bin_l[bi], &bin_r[bi]);
        let r_mul = rms(&mul_l[bi], &mul_r[bi]);
        let diff_db = 20.0 * (r_mul / r_bin).log10();
        println!("band {fc:.0} Hz: Binaural={r_bin:.4e} MultiSource={r_mul:.4e} diff={diff_db:+.4} dB");
        assert!(
            diff_db.abs() < 0.5,
            "1-source MultiSourceEngine 与 BinauralEngine 在 {fc:.0} Hz 偏差过大：{diff_db:+.4} dB"
        );
    }
}

/// 实测指向性音箱（CTA-2034 6-curve Spinorama，`DI ≈ 7 dB`）必须在 `BinauralEngine`
/// 与 `MultiSourceEngine` 上均物理降低扩散混响功率（按 `diffuse_power_ratio = 1/Q`），
/// 保持轴上直达能量不变，从而显著提升轴上直达混响比 DRR。
#[test]
fn cta2034_directional_speaker_reduces_diffuse_tail_and_raises_drr() {
    use rart_core::render::directivity::Directivity;
    let csv = "\
Freq,On Axis,Listening Window,Early Reflections,Sound Power,ERDI,SPDI
125,85.0,84.8,82.0,78.0,3.0,7.0
250,85.0,84.8,82.0,78.0,3.0,7.0
500,85.0,84.8,82.0,78.0,3.0,7.0
1000,85.0,84.8,82.0,78.0,3.0,7.0
2000,85.0,84.8,82.0,78.0,3.0,7.0
4000,85.0,84.8,82.0,78.0,3.0,7.0
";
    let horn = Directivity::from_cta2034_table(csv, "synth-horn-7db").expect("parse cta2034");
    let omni = Directivity::omni();

    let b = box_bundle();
    let scene = Scene {
        listener: [3.2, 1.5, 1.25],
        sources: vec![rart_spatial::Source {
            name: "s0".into(),
            pos: [0.6, 1.5, 1.25],
            gain_db: 0.0,
        }],
    };
    let aim = [1.0, 0.0, 0.0];
    let map = hrtf();
    let (fs, block) = (48000.0, 128);

    // 1) BinauralEngine / MultiSourceEngine：脉冲响应前后窗 DRR（前 3.75 ms 直达 vs 60..350 ms 晚期混响尾）
    let measure_drr = |use_multi: bool, dir: &Directivity| -> (f64, f64) {
        let mut imp = vec![0.0f32; block * 160]; // ~0.427 s
        imp[0] = 1.0;
        let (mut l_all, mut r_all) = (Vec::with_capacity(imp.len()), Vec::with_capacity(imp.len()));
        let (mut ol, mut or) = (vec![0.0f32; block], vec![0.0f32; block]);
        if !use_multi {
            let mut eng = BinauralEngine::new_with_source(
                &b, &scene, &map, 0, fs, block, dir, aim,
            )
            .expect("binaural");
            for ch in imp.chunks(block) {
                eng.render_block_into(ch, Quat::IDENTITY, &mut ol, &mut or);
                l_all.extend_from_slice(&ol);
                r_all.extend_from_slice(&or);
            }
        } else {
            let mut eng = rart_spatial::MultiSourceEngine::new_with_sources(
                &b,
                &scene,
                &map,
                fs,
                block,
                &[(dir, aim)],
            )
            .expect("multi");
            for ch in imp.chunks(block) {
                eng.render_block_into(&[ch], Quat::IDENTITY, &mut ol, &mut or);
                l_all.extend_from_slice(&ol);
                r_all.extend_from_slice(&or);
            }
        }
        let energy = |a: usize, z: usize| -> f64 {
            (a..z)
                .map(|i| (l_all[i] as f64).powi(2) + (r_all[i] as f64).powi(2))
                .sum()
        };
        let e_direct = energy(0, 180); // 0..3.75 ms（仅直达，早于最近一阶反射）
        let e_late = energy(2880, 16800); // 60..350 ms（纯晚期 FDN 扩散场）
        (e_direct, e_late)
    };

    for (label, use_multi) in [("BinauralEngine", false), ("MultiSourceEngine", true)] {
        let (d_omni, l_omni) = measure_drr(use_multi, &omni);
        let (d_horn, l_horn) = measure_drr(use_multi, &horn);
        let direct_diff_db = 10.0 * (d_horn / d_omni).log10();
        let late_diff_db = 10.0 * (l_horn / l_omni).log10();
        let drr_gain_db = direct_diff_db - late_diff_db;
        println!(
            "{label}: direct Δ={direct_diff_db:+.2} dB, late Δ={late_diff_db:+.2} dB, DRR gain={drr_gain_db:+.2} dB"
        );
        assert!(
            direct_diff_db.abs() < 0.3,
            "{label} 轴上直达声不应偏移: {direct_diff_db:+.2} dB"
        );
        assert!(
            late_diff_db < -5.5 && late_diff_db > -8.5,
            "{label} DI≈7 dB 音箱晚期混响能量应下降约 7 dB，实测 {late_diff_db:+.2} dB"
        );
        assert!(
            drr_gain_db > 5.5,
            "{label} 轴上 DRR 应提升 >5.5 dB，实测 {drr_gain_db:+.2} dB"
        );
    }
}

/// 审查修复 #1 + #3 端到端门禁：
/// 1. 空间分离双声源（偏轴 3 m 距离差）必须严格保留真实相对到达时间差（Haas 时差 ≈ 8.75 ms），不得同时在 t=0 到达；
/// 2. 共享 FDN 在同相与反相（L = −R）双声源激励下均按功率非相干叠加（+3 dB，反相不抵消）。
#[test]
fn multi_source_preserves_haas_relative_delay_and_incoherent_fdn() {
    use rart_spatial::MultiSourceEngine;

    let mut b = box_bundle();
    b.materials.materials.get_mut("wall").unwrap().absorption = vec![0.95; 6];
    let map = hrtf();
    let fs: f64 = 48000.0;
    let block = 128usize;

    // 源 A 距听者 1.0 m，源 B 距听者 4.0 m -> 物理到达时间差 = 3.0 / 343 ≈ 8.75 ms (420 样本)
    let scene = Scene {
        listener: [1.0, 1.5, 1.25],
        sources: vec![
            rart_spatial::Source { name: "near".into(), pos: [2.0, 1.5, 1.25], gain_db: 0.0 },
            rart_spatial::Source { name: "far".into(), pos: [5.0, 1.5, 1.25], gain_db: 0.0 },
        ],
    };
    let mut eng = MultiSourceEngine::new(&b, &scene, &map, fs, block).unwrap();

    // 分别单独冲激源 0 与源 1，测量各自直达峰到达样本索引
    let run_peak = |eng: &mut MultiSourceEngine, ch: usize| -> usize {
        let mut imp0 = vec![0.0f32; block * 12];
        let mut imp1 = vec![0.0f32; block * 12];
        if ch == 0 { imp0[0] = 1.0; } else { imp1[0] = 1.0; }
        let mut l_all = Vec::new();
        let mut ol = vec![0.0f32; block];
        let mut or = vec![0.0f32; block];
        for blk in 0..12 {
            let s0 = &imp0[blk * block..(blk + 1) * block];
            let s1 = &imp1[blk * block..(blk + 1) * block];
            eng.render_block_into(&[s0, s1], Quat::IDENTITY, &mut ol, &mut or);
            l_all.extend_from_slice(&ol);
        }
        l_all.iter().enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap()
    };
    let p_near = run_peak(&mut eng, 0);
    let mut eng2 = MultiSourceEngine::new(&b, &scene, &map, fs, block).unwrap();
    let p_far = run_peak(&mut eng2, 1);
    let delta_smp = p_far as isize - p_near as isize;
    let expected_smp = (3.0 / 343.0 * fs).round() as isize;
    println!("Haas relative delay: near={p_near}, far={p_far}, delta={delta_smp} smp (expect ~{expected_smp} smp)");
    assert!(
        (delta_smp - expected_smp).abs() <= 8,
        "多声源相对到达时间差未保留：delta={delta_smp} vs 理论 {expected_smp} 样本"
    );

    // 验证反相信号（L = −R）在共享 FDN 晚场中不抵消（高混响房间，取 100..250 ms 晚期窗）
    let mut b_rev = box_bundle();
    b_rev.materials.materials.get_mut("wall").unwrap().absorption = vec![0.12; 6];
    let n_blks = 100;
    let n_tot = n_blks * block;
    let mut st = 0x1234_5678_9ABC_DEF0u64;
    let sig: Vec<f32> = (0..n_tot).map(|k| {
        if k < 1024 {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        } else { 0.0 }
    }).collect();
    let neg_sig: Vec<f32> = sig.iter().map(|&v| -v).collect();
    let zeros = vec![0.0f32; n_tot];

    let late_energy = |x0: &[f32], x1: &[f32]| -> f64 {
        let mut e = MultiSourceEngine::new(&b_rev, &scene, &map, fs, block).unwrap();
        let mut ol = vec![0.0f32; block];
        let mut or = vec![0.0f32; block];
        let mut acc = 0.0f64;
        for blk in 0..n_blks {
            let s0 = &x0[blk * block..(blk + 1) * block];
            let s1 = &x1[blk * block..(blk + 1) * block];
            e.render_block_into(&[s0, s1], Quat::IDENTITY, &mut ol, &mut or);
            if blk >= 38 { // > 100 ms: 纯晚期 FDN 尾
                for k in 0..block {
                    acc += (ol[k] as f64).powi(2) + (or[k] as f64).powi(2);
                }
            }
        }
        acc
    };
    let e_one = late_energy(&sig, &zeros);
    let e_in = late_energy(&sig, &sig);
    let e_anti = late_energy(&sig, &neg_sig);
    let db_in = 10.0 * (e_in / e_one).log10();
    let db_anti = 10.0 * (e_anti / e_one).log10();
    println!("Shared FDN late energy: inphase={db_in:+.2} dB, antiphase={db_anti:+.2} dB (expect ~+3.0 dB)");
    assert!((db_in - 3.01).abs() < 1.2, "同相双源晚场能量偏离 +3 dB: {db_in:+.2} dB");
    assert!((db_anti - 3.01).abs() < 1.2, "反相双源晚场抵消异常: {db_anti:+.2} dB");
}

/// 验证 `RoomAcousticsCache` 按声源精确位置缓存 `Bvh + SideAnalyzer`：
/// 1. 听者连续漫游且声源不动时 100% 命中缓存（misses 不增、hits 递增），结果与全新无缓存计算逐位一致；
/// 2. UI 修改声源坐标（如调音箱间距/吊高）时立刻检测到变化并重算新声源缓存，结果仍与全新无缓存计算逐位一致。
#[test]
fn room_cache_reuses_side_analyzer_on_walk_and_invalidates_on_source_move() {
    use rart_spatial::{MultiSourceEngine, RenderProfile, RoomAcousticsCache, Source, SourceDspSpec};

    let b = box_bundle();
    let map = hrtf();
    let cache = RoomAcousticsCache::new(&b).expect("cache");

    let scene1 = Scene {
        listener: [3.2, 1.8, 1.4],
        sources: vec![
            Source { name: "L".into(), pos: [0.8, 0.9, 1.2], gain_db: 0.0 },
            Source { name: "R".into(), pos: [0.8, 2.9, 1.2], gain_db: 0.0 },
        ],
    };
    let omni = rart_core::render::directivity::Directivity::omni();
    let dirs1 = vec![(&omni, [1.0, 0.0, 0.0]), (&omni, [1.0, 0.0, 0.0])];
    let dsps1 = vec![SourceDspSpec::default(), SourceDspSpec::default()];
    let eng1 = MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
        &b,
        &cache,
        &scene1,
        &map,
        48000.0,
        128,
        &dirs1,
        &dsps1,
        Quat::IDENTITY,
        RenderProfile::wasm_optimized(),
    )
    .expect("eng1");
    // 构造 2 个新声源：0 hit, 2 misses
    assert_eq!(cache.side_cache_stats(), (0, 2));

    // 听者连续漫游到 3 个不同点：声源位置未变 → 全部命中缓存（hits +6, misses 仍为 2）
    for pos in [[2.8, 1.5, 1.4], [2.4, 2.2, 1.5], [3.5, 1.1, 1.3]] {
        let snap_cached = eng1.compute_early_move_snapshot(&cache, pos);
        let fresh_cache = RoomAcousticsCache::new(&b).expect("fresh");
        let snap_fresh = eng1.compute_early_move_snapshot(&fresh_cache, pos);
        assert_eq!(snap_cached.sources_early.len(), snap_fresh.sources_early.len());
        for (a, b_taps) in snap_cached.sources_early.iter().zip(&snap_fresh.sources_early) {
            assert_eq!(a.len(), b_taps.len());
            for (ta, tb) in a.iter().zip(b_taps) {
                assert_eq!(ta.delay_s.to_bits(), tb.delay_s.to_bits());
                assert_eq!(ta.direction, tb.direction);
                assert_eq!(ta.gain, tb.gain);
            }
        }
    }
    assert_eq!(cache.side_cache_stats(), (6, 2));

    // 模拟 UI 交互修改了右音箱位置（如调整 Spacing / Trim Height），左音箱保持不变
    let scene2 = Scene {
        listener: [3.2, 1.8, 1.4],
        sources: vec![
            Source { name: "L".into(), pos: [0.8, 0.9, 1.2], gain_db: 0.0 },
            Source { name: "R".into(), pos: [0.8, 3.3, 1.8], gain_db: 0.0 },
        ],
    };
    let eng2 = MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
        &b,
        &cache,
        &scene2,
        &map,
        48000.0,
        128,
        &dirs1,
        &dsps1,
        Quat::IDENTITY,
        RenderProfile::wasm_optimized(),
    )
    .expect("eng2");
    // 左源命中 (+1 hit)，右源坐标变了立刻重算 (+1 miss)
    assert_eq!(cache.side_cache_stats(), (7, 3));

    // 变动后的新场景漫游，与全新无缓存计算逐位一致，且两源再次 100% 命中
    let snap2_cached = eng2.compute_early_move_snapshot(&cache, [2.5, 1.9, 1.4]);
    let fresh_cache2 = RoomAcousticsCache::new(&b).expect("fresh2");
    let snap2_fresh = eng2.compute_early_move_snapshot(&fresh_cache2, [2.5, 1.9, 1.4]);
    for (a, b_taps) in snap2_cached.sources_early.iter().zip(&snap2_fresh.sources_early) {
        assert_eq!(a.len(), b_taps.len());
        for (ta, tb) in a.iter().zip(b_taps) {
            assert_eq!(ta.delay_s.to_bits(), tb.delay_s.to_bits());
            assert_eq!(ta.direction, tb.direction);
            assert_eq!(ta.gain, tb.gain);
        }
    }
    assert_eq!(cache.side_cache_stats(), (9, 3));
}
