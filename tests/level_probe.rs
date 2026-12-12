//! 用**我们自己的渲染器**渲 IR，量逐带电平（与 RAC oracle 同一口径）。
//!
//! `[实测]` 目的：判定"32 dB 倾斜差"是**残差口径错**还是**残差本身错**。
//! RAC 用同一份残差渲出 +15 dB 的上升倾斜，而我们自己的残差公式给出 −7 dB ⇒
//! 需要第三份证据：我们渲染器渲出的 IR。

use rart_core::bundle::Bundle;
use rart_core::pose::math::Quat;
use rart_core::hrtf::Map;
use rart_spatial::{BinauralEngine, Scene};

const BANDS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

#[test]
fn our_renderer_per_band_levels() {
    // 没有产物就跳过（这是可选的人工探针，不该让默认 `cargo test` 失败）
    let Ok(dir) = std::env::var("PROBE_BUNDLE") else {
        println!("跳过：未设 PROBE_BUNDLE（用法：PROBE_BUNDLE=<bundle_dir> cargo test --test level_probe -- --nocapture）");
        return;
    };
    let b = Bundle::read(&dir).expect("读产物");
    let map = Map::parse(include_bytes!("assets/sadie2_d1_az30_el15.sahrf")).unwrap();
    let scene = Scene {
        listener: [2.0, 1.5, 1.25],
        sources: vec![rart_spatial::Source { name: "s".into(), pos: [0.5, 0.5, 0.5], gain_db: 0.0 }],
    };
    let (fs, block) = (48000.0, 128);
    let mut eng = BinauralEngine::new(&b, &scene, &map, 0, fs, block).unwrap();

    // 单位冲激 → IR（2 s）
    let n = (2.0 * fs) as usize;
    let mut l = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    for k in 0..(n / block) {
        let mut x = vec![0.0f32; block];
        if k == 0 { x[0] = 1.0 }
        let (ol, or) = eng.render_block(&x, Quat::IDENTITY);
        l.extend_from_slice(&ol);
        r.extend_from_slice(&or);
    }
    let mono: Vec<f64> = l.iter().zip(&r).map(|(a, b)| 0.5 * (*a as f64 + *b as f64)).collect();
    let peak = mono.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    println!("我们的渲染：{n} 样本，峰值 {peak:.4e}，一阶反射 {} 条", eng.diag.n_early);
    assert!(peak > 0.0, "渲染全零");

    let mut e = [0.0f64; 6];
    for (band, fc) in BANDS.iter().enumerate() {
        let x = rart_core::metrics::causal_octave_filter(&mono, fs, *fc);
        e[band] = x.iter().map(|v| v * v).sum();
    }
    println!("\n=== 我们渲染的逐带电平（相对 125 Hz, dB）===");
    for (band, fc) in BANDS.iter().enumerate() {
        println!("{:>8.0}{:>12.2}", fc, 10.0 * (e[band].max(1e-30) / e[0].max(1e-30)).log10());
    }
    // ── 与 RAC 对拍（若 `/tmp/rac_levels.json` 存在；由 baker 的 rac-levels 生成）
    // `[实测]` 接模态路之前：0, −0.66, +1.34, +0.99, −0.08, −0.55（flat，因为 modal: None）
    //          接模态路之后：0, +6.57, +13.33, +18.44, +19.74, +19.95
    //          RAC          ：0, +7.19, +13.33, +14.65, +14.63, +15.10
    let db: Vec<f64> = (0..6).map(|b| 10.0 * (e[b].max(1e-30) / e[0].max(1e-30)).log10()).collect();
    if let Ok(txt) = std::fs::read_to_string("/tmp/rac_levels.json") {
        let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
        let rac: Vec<f64> = v["bands"].as_array().unwrap().iter()
            .map(|b| b["db_rel"].as_f64().unwrap()).collect();
        println!("\n{:>8}{:>12}{:>12}{:>10}", "band", "我们", "RAC", "差");
        for b in 0..6 {
            println!("{:>8.0}{:>12.2}{:>12.2}{:>10.2}", BANDS[b], db[b], rac[b], db[b] - rac[b]);
        }
        // 判据：**低频（模态路管辖）必须与 RAC 对齐**
        // ⚠️ 1 kHz 以上会超 5 dB：噪声尾的初始电平用 `ω²/(πA)`（口径见 doc/M2.md §7 的表），
        //    而 RAC 是 +15 dB 饱和 ⇒ 这是**已知的尾电平口径差**，不是模态路的问题。
        for b in 0..3 {
            assert!((db[b] - rac[b]).abs() < 1.5,
                    "{} Hz 与 RAC 差 {:.2} dB（应 <1.5）", BANDS[b], db[b] - rac[b]);
        }
    } else {
        println!("（没有 /tmp/rac_levels.json，跳过与 RAC 的对拍）");
    }
}
