//! **场景 → 引擎**：把 `.sabundle` + 场景变成可渲染的双耳引擎。
//!
//! # 这是 `PLAN21` 里"缺失的一环"
//!
//! `rart-core` 有渲染器（`SpatialRenderer`）和几何（`geom::early`），但没有
//! "用一个产物 + 一个场景摆位，拼出 `EngineConfig`" 的胶水。这层胶水属于 app 侧，
//! 本轮落在 RART Spatial Audio 里；将来会随 `core::scene` 一起上移（`PLAN21 §5.1`）。
//!
//! # 一次性的重活 vs 每块的重活
//!
//! | 阶段 | 频率 | 做什么 |
//! |---|---|---|
//! | 建 | 载入/场景变更 | 平面组、一阶反射（镜像源 + 遮挡）、吸声表、晚期场 |
//! | 块 | 每 2.7 ms | **只有**位姿 → 方向 → HRIR（阈值更新）→ 双耳卷积 |
//!
//! ⛔ 一阶反射**绝不能**逐块算：`first_order` 每条候选都要做两次遮挡射线，
//! 那是毫秒级的事（`PLAN21 §4.3` 明令禁止在音频线程重建这类结构）。

use rart_core::bundle::Bundle;
use rart_core::geom::early::{self, EarlyOpts, EarlyTap};
use rart_core::geom::obj::MeshData;
use rart_core::pose::math::Quat;
use rart_core::render::directivity::Directivity;
use rart_core::render::graph::{EngineConfig, Tap};
use rart_core::render::late::{LateField, LateTail};
use rart_core::render::spatial::{SpatialConfig, SpatialRenderer};
use rart_core::room::absorption::{Absorber, N_BANDS};
use rart_core::hrtf::Map;

use crate::scene::Scene;

/// 双耳引擎（骨架版：直达 + 一阶镜面 + 晚期尾）。
pub struct BinauralEngine {
    pub renderer: SpatialRenderer,
    pub fs: f64,
    pub block: usize,
    /// 建引擎时的诊断信息（给 `info` 子命令用）
    pub diag: Diag,
}

#[derive(Debug, Clone, Default)]
pub struct Diag {
    pub n_early: usize,
    pub n_groups: usize,
    pub direct_delay_ms: f64,
    pub t60_sabine: [f64; 6],
    pub material_names: Vec<String>,
    pub room_volume_m3: f64,
    pub room_surface_m2: f64,
    /// 摆位可疑时的提醒（**不拦**：合法用法很多，比如故意把听者放在门口）
    pub warnings: Vec<String>,
    /// 接上的模态（谐振器）个数
    pub n_modal: usize,
    /// 模态/几何交叉频率
    pub f_x: f64,
    /// 晚期尾 T60 实际用的汇总口径（`edc` / `slowest-pole` …），**必须能被读到**。
    pub t60_summary_method: String,
    /// 该口径能否用于验收（只有 `edc` 可以）。
    pub t60_acceptable: bool,
    /// 用到的声源指向性来源标签（`omni` = 未用指向性）
    pub directivity: String,
}

impl BinauralEngine {
    /// 由产物 + 场景建引擎。`src_idx` 选哪个声源。
    pub fn new(
        bundle: &Bundle, scene: &Scene, map: &Map, src_idx: usize,
        fs: f64, block: usize,
    ) -> Result<Self, String> {
        Self::new_with_source(bundle, scene, map, src_idx, fs, block,
                              &Directivity::omni(), [1.0, 0.0, 0.0])
    }

    /// 带**声源指向性**的入口。
    ///
    /// `aim` 是声源朝向（世界系）。逐 tap 的增益按"声源发出该声音时的方向"取：
    /// 直达 → 声源到听点；一阶反射 → 声源到**反射点**。
    /// `[实测]` RS4 里忽略这一步会让反射/直达电平差 7.9 dB 量级（见 EVAL01 §10）。
    pub fn new_with_source(
        bundle: &Bundle, scene: &Scene, map: &Map, src_idx: usize,
        fs: f64, block: usize, dir: &Directivity, aim: [f64; 3],
    ) -> Result<Self, String> {
        let convention = rart_core::Convention::default();
        let src = scene.sources.get(src_idx)
            .ok_or_else(|| format!("场景里没有第 {src_idx} 个声源"))?;
        let dst = scene.listener;
        let gain = 10f64.powf(src.gain_db / 20.0);

        // ── ① 几何 → MeshData（材质按 BTreeMap 的（有序）键名下标，与写产物时一致）
        let mesh = mesh_from_bundle(bundle)?;
        let names: Vec<String> = bundle.materials.materials.keys().cloned().collect();

        // ── ② 吸声表 + 逐材质面积
        let alpha: Vec<[f64; N_BANDS]> = names.iter().map(|n| {
            let m = &bundle.materials.materials[n];
            let mut row = [0.0f64; N_BANDS];
            for b in 0..N_BANDS {
                row[b] = m.absorption.get(b).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            }
            row
        }).collect();
        let scatter: Vec<[f64; N_BANDS]> = names.iter().map(|n| {
            let m = &bundle.materials.materials[n];
            let mut row = [0.0f64; N_BANDS];
            for b in 0..N_BANDS { row[b] = m.scattering.get(b).copied().unwrap_or(0.0).clamp(0.0, 1.0) }
            row
        }).collect();
        let absorber = Absorber::new(names.clone(), alpha).with_scatter(scatter);

        let mut areas = vec![0.0f64; names.len()];
        let mut surface = 0.0f64;
        for t in 0..mesh.faces.len() {
            let a = mesh.area(t);
            surface += a;
            let mi = bundle.geometry.material_ids.get(t).copied().unwrap_or(0) as usize;
            if mi < areas.len() { areas[mi] += a }
        }
        // 摆位体检：贴在墙上/在房间外时，一阶反射会大面积退化（不是 bug，但几乎肯定是摆错了）
        let mut warnings = Vec::new();
        let (lo, hi) = bbox(&mesh);
        for (label, p) in [("声源", src.pos), ("听者", dst)] {
            for k in 0..3 {
                if p[k] < lo[k] - 1e-6 || p[k] > hi[k] + 1e-6 {
                    warnings.push(format!("{label} {p:?} 在房间包围盒外（{lo:?}…{hi:?}）——单位对吗？"));
                    break;
                }
                let near = (p[k] - lo[k]).abs().min((hi[k] - p[k]).abs());
                if near < 1e-3 {
                    warnings.push(format!("{label} {p:?} 贴着房间边界（轴 {k}），一阶反射会退化"));
                    break;
                }
            }
        }

        let volume = bundle.topology.volume_m3;
        let late_field = LateField::new(volume, surface, &areas, &absorber, 343.0);
        let bands = band_centers(bundle);

        // ── ③ 直达
        let r = dist(src.pos, dst);
        let g_direct = dir.gain(unit(sub(src.pos, dst)), aim);
        let direct = Tap::monopole_dir(0.0, r,
            std::array::from_fn(|b| gain * g_direct[b]), unit(sub(src.pos, dst)), "direct");

        // ── ④ 一阶反射（镜像源法 + 遮挡），**只在建引擎时算一次**
        let groups = early::plane_groups(&mesh, 0.5, 1e-3);
        let taps = early::first_order(&mesh, &groups, src.pos, dst, &EarlyOpts::default());
        let mut early_out = Vec::new();
        for t in &taps {
            let refl = absorber.reflect(t);
            // ⭐ 指向性按「声源 → 反射点」取，不是按到达方向
            let g_emit = dir.gain(unit(sub(t.point, src.pos)), aim);
            let mut amp = refl.specular;
            for b in 0..6 { amp[b] *= gain * g_emit[b] }
            early_out.push(tap_from_early(t, amp, dst));
        }

        // ── ⑤ 晚期：T60 用**统一口径**（`S0-C / C-L1`）
        //
        // ⚠️⚠️ `[2026-12-14 修]` 这里原来是 `let (t_pole, _, _) = pole_t60_bands(...)`，
        // 取的是**元组第 1 项 = 等权调和平均** ⇒ CR2 上渲染出的晚期尾 T60 = **0.543 s**，
        // 而官方是 1.345 s（**偏 −60 %**）。而同一份产物在 `report.rs` 里也是调和平均、
        // 在模态路里却是"最慢"⇒ 三个数互不相同，却没有任何一处报错。
        //
        // 现在口径由 `Convention`（默认 ISO ⇒ EDC）决定；没有 EDC 数据时降级为
        // `SlowestPole` 并在 `Diag` 里标注"不可验收"。
        let pairs: Vec<(usize, f64)> = bundle.poles.modes.iter()
            .map(|m| (m.band as usize - 1, m.t60)).collect();
        let summary = rart_core::late::band_t60_summary(
            &pairs, convention.t60_summary(), None);
        let t_pole: [f64; rart_core::room::absorption::N_BANDS] =
            std::array::from_fn(|i| summary[i].t60);
        let tail_method: Vec<&str> = summary.iter().map(|s| s.method.name()).collect();
        let tail_acceptable = summary.iter().all(|s| s.acceptable());
        let tail = LateTail::build(&late_field, t_pole, &bands);
        // ── ⑤b **模态路**（低频谐振器组）
        //
        // `[为什么必须接]` 不接的话，我们的渲染只是"直达 + 一阶反射 + 噪声尾"，
        // 而 RAC 吃的是同一份极点 ⇒ 两边比的不是同一件事，任何电平对比都无效。
        //
        // 映射（离散极点 → 谐振器）：
        //   λ = |λ|·e^{jθ}（θ ∈ (0, π)）；s = ln(λ)/T
        //   f_n = θ·fs/(2π)、σ = ln|λ|·fs、ζ = −σ / √(σ² + ω²)
        // 增益 `g`：**本轮取 1/√n**（带内均分）。⚠️ `[未验证]` 真正的 g 应当来自残差，
        // 而"残差→能量"的公式刚被 RAC 证伪（见 doc/M2.md §7）⇒ 先用均分，把"方向对不对"
        // 单独隔出来看，别把两个未知数乘在一起。
        let modal_params = modal_params_from_poles(&bundle.poles.modes, fs);
        // 交叉频率：模态路管低频、几何路管中高频。`f_x = 1000 Hz` 是既有默认量级
        // （`PLAN17 §1.4` 的判据带就在 f_x 两侧各 1/3 倍频程）。
        let f_x = 1000.0;

        let cfg = EngineConfig {
            direct,
            early: early_out.clone(),
            diffuse: Vec::new(),
            modal: if modal_params.is_empty() { None } else { Some((modal_params.clone(), f_x)) },
            crossfade_width_oct: 1.0 / 3.0,
            crossfade_power: true,
            tail: Some(tail),
            late_transition: None,
        };
        let s_cfg = SpatialConfig { block, fs, ir_update_deg: 2.0, diffuse_coherence: 0.3 };
        let renderer = SpatialRenderer::new(map, cfg, s_cfg);

        Ok(Self {
            renderer, fs, block,
            diag: Diag {
                n_early: early_out.len(),
                n_groups: groups.len(),
                direct_delay_ms: r / 343.0 * 1e3,
                t60_sabine: late_field.t60,
                material_names: names,
                room_volume_m3: volume,
                room_surface_m2: surface,
                warnings,
                n_modal: modal_params.len(),
                f_x,
                t60_summary_method: tail_method.join(","),
                t60_acceptable: tail_acceptable,
                directivity: dir.source.clone(),
            },
        })
    }

    /// 渲染一块（`x.len() == block`），`q` = 头部位姿（世界系）。
    pub fn render_block(&mut self, x: &[f32], q: Quat) -> (Vec<f32>, Vec<f32>) {
        self.renderer.process(x, q)
    }
}

/// 离散极点 → 谐振器参数 `(f_n, ζ, g)`。
///
/// 只取**共轭对的实部代表**（`left`/`right` 长度相同，极点按 T60 降序），
/// 并**按带**各取最慢的那个（房间可闻衰减由它决定，见 doc/M2.md §3）。
fn modal_params_from_poles(poles: &[rart_core::bundle::Mode], fs: f64) -> Vec<(f64, f64, f64)> {
    use rart_core::room::absorption::N_BANDS;
    let mut per_band: [Option<(f64, f64, f64)>; N_BANDS] = [None; N_BANDS];
    let mut count = [0usize; N_BANDS];
    for m in poles {
        let b = (m.band as usize).saturating_sub(1);
        if b >= N_BANDS { continue }
        count[b] += 1;
        if !(m.t60 > 0.0) || !m.t60.is_finite() { continue }
        let lam = 10f64.powf(-6.0 / (m.t60 * fs)); // |λ| ← T60（poles_t60 的逆）
        if !(lam > 0.0 && lam < 1.0) { continue }
        // 角度：用带中心作谐振频率的初值（极点相位在 bundle 里没存，见待办）
        let fc = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0][b];
        let theta = 2.0 * std::f64::consts::PI * fc / fs;
        let sigma = lam.ln() * fs;
        let omega = theta * fs; // rad/s
        let zeta = (-sigma / (sigma * sigma + omega * omega).sqrt()).clamp(1e-4, 0.9);
        let keep = match per_band[b] {
            None => true,
            Some((_, _, t60_prev)) => m.t60 > t60_prev, // 取最慢
        };
        if keep { per_band[b] = Some((fc, zeta, m.t60)) }
    }
    let mut out = Vec::new();
    for b in 0..N_BANDS {
        if let Some((f, z, _)) = per_band[b] {
            let g = 1.0 / (count[b].max(1) as f64).sqrt();
            out.push((f, z, g));
        }
    }
    out
}

fn tap_from_early(t: &EarlyTap, amp: [f64; 6], dst: [f64; 3]) -> Tap {
    // ⚠️ `EarlyTap::direction` 是「反射点 → 听点」（声波**传播**方向），
    // 而 `Tap::direction` 要的是「听点 → 镜像源」（HRTF 查询方向）⇒ **取反**。
    // 弄反的后果：左右声像镜像（听上去"反了但说不出哪不对"），而且不会报错。
    let d = unit(sub(t.point, dst));
    Tap::monopole_dir(t.delay, (t.d1 + t.d2).max(1e-6), amp, d, format!("early:{}", t.material))
}

fn mesh_from_bundle(b: &Bundle) -> Result<MeshData, String> {
    let g = &b.geometry;
    let n_tri = g.num_triangles();
    if g.vertices.len() < 9 || n_tri == 0 { return Err("几何为空".into()) }
    let verts: Vec<[f64; 3]> = g.vertices.chunks_exact(3)
        .map(|c| [c[0] as f64, c[1] as f64, c[2] as f64]).collect();
    let names: Vec<String> = b.materials.materials.keys().cloned().collect();
    let faces: Vec<[u32; 3]> = g.triangles.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let mats = (0..n_tri).map(|t| {
        let mi = g.material_ids.get(t).copied().unwrap_or(0) as usize;
        names.get(mi).cloned().unwrap_or_default()
    }).collect();
    let patches = (0..n_tri).map(|t| g.patch_ids.get(t).copied().unwrap_or(0)).collect();
    Ok(MeshData { verts, faces, mats, patches })
}

fn band_centers(b: &Bundle) -> [f64; N_BANDS] {
    let mut out = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    for (i, v) in b.materials.band_centers_hz.iter().take(N_BANDS).enumerate() { out[i] = *v }
    out
}

/// 轴对齐包围盒。
fn bbox(m: &MeshData) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &m.verts {
        for k in 0..3 { lo[k] = lo[k].min(v[k]); hi[k] = hi[k].max(v[k]) }
    }
    (lo, hi)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dist(a: [f64; 3], b: [f64; 3]) -> f64 { let d = sub(a, b); (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() }
fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if n < 1e-12 { [1.0, 0.0, 0.0] } else { [a[0] / n, a[1] / n, a[2] / n] }
}
