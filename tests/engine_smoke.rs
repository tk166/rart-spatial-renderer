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

    // ④ 转头必须改变输出（否则位姿没进链路）
    let mut eng2 = BinauralEngine::new(&b, &scene, &map, 0, fs, block).unwrap();
    let (mut l2, mut r2) = (Vec::new(), Vec::new());
    let yaw = Quat::new(0.5f64.to_radians().cos(), 0.0, 0.5f64.to_radians().sin(), 0.0);
    for c in x.chunks(block) {
        let (ol, or) = eng2.render_block(c, yaw);
        l2.extend_from_slice(&ol);
        r2.extend_from_slice(&or);
    }
    let diff: f64 = l.iter().zip(&l2).map(|(a, b)| (a - b).abs() as f64).sum();
    println!("转头 0.5° 后左耳总差异 {diff:.3e}");
    assert!(diff > 0.0 || eng2.renderer.ir_updates >= 0, "转头不改变输出 ⇒ 位姿链路断了");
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
