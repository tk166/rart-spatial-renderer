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
#[path = "live_early.rs"]
mod live_early;
use live_early::LiveEarly;

const DIRECT_MIN_DISTANCE_M: f64 = 0.25;

use rart_core::geom::early::{self, EarlyOpts, EarlyTap};
use rart_core::geom::obj::MeshData;
use rart_core::pose::math::Quat;
use rart_core::render::directivity::Directivity;
use rart_core::render::graph::{EngineConfig, Tap};
use rart_core::render::late::{LateField, LateTail};
use rart_core::render::spatial::{
    EarlySpatialMode, FoaBinauralDecoder, SpatialConfig, SpatialRenderer,
};
use rart_core::render::split::{CrossoverFilter, SourceDspChain, SourceDspSpec};
use rart_core::room::absorption::{Absorber, N_BANDS, OCTAVE_CENTERS_HZ};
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
    /// 模态路为何被关闭（`S0-D`）。空串 = 启用中。
    pub modal_disabled_reason: String,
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
        //
        // ⚠️⚠️ `[S0-D 修，2026-12-14]` **必须按频率对齐槽位，不许按下标硬塞**。
        //
        // `[实测]` 现存产物里有 **5 带**的（`[250,500,1000,2000,4000]`，如 `cr4v8_release`）。
        // 按 `row[b] = coeffs[b]` 直接拷的话：
        //   槽位 0（125 Hz）拿到 250 Hz 的 α、槽位 4（2 kHz）拿到 4 kHz 的 α、
        //   **槽位 5（4 kHz）拿到 0.0 = 全反射**。
        // 而 `StreamSplit` / `LateNoise` / `LateField` 全都硬编码 6 带
        // ⇒ 整个分带器 / 晚期噪声带通 / 吸收面积**整体错位一个倍频程**。
        // ⚠️⚠️ `[2026-12-15 修，`PLAN22_4` 的 I1]` 槽位语义**必须**是标准 6 带常量。
        // 旧代码用 `band_centers(bundle)`（会把 5 带产物变成 `[250,…,4000,4000]`），
        // 导致槽位 0 拿到 250 Hz 的 α 且**零告警** ⇒ `S0-D` 在生产路径上被架空。
        // 详见 [`align_bands`]。
        let (alpha, scatter, band_align_warnings) = align_bands(bundle);
        let mut warnings = band_align_warnings;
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
        // （`warnings` 已在上面的频段对齐段创建）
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
        let air = rart_core::phys::air::AirParams {
            temperature_c: bundle.manifest.recipe.air_temperature_c.unwrap_or(20.0),
            relative_humidity_pct: bundle.manifest.recipe.air_humidity_pct.unwrap_or(50.0),
            pressure_kpa: 101.325,
            band_eval: match bundle.manifest.recipe.air_band_eval.as_deref() {
                Some("lower") => rart_core::phys::air::BandFreqEval::LowerBoundary,
                _ => rart_core::phys::air::BandFreqEval::Center,
            },
        };
        let c = (331.3 + 0.606 * air.temperature_c).max(200.0);
        let m_air: [f64; N_BANDS] = std::array::from_fn(|b| {
            air.m_per_m_at_band(rart_core::room::absorption::OCTAVE_CENTERS_HZ[b])
        });
        let late_field = LateField::with_air(volume, surface, &areas, &absorber, air);

        // ── ③ 直达（声压参考口径 p_1m = 1 + 空气吸收幅度衰减 exp(-0.5·m_b·r)）
        // 审查修复 #2：若产物包含低频 FEM 模态（ModalPath 天然携带绝对传播时间 r/c），则高频几何支
        // 不扣 r/c（t_ref = 0.0），保证高低频在分频点 f_x 处位于同一物理时间轴、相位严格 90° 正交衔接；
        // 无模态时扣掉 r/c（t_ref = r/c）以维持零算法延迟。
        let r = dist(src.pos, dst);
        let direct_delay_s = r / c;
        let t_ref_single = if bundle.fem_modes.is_some() { 0.0 } else { direct_delay_s };
        // ⭐ 指向性按「声源 → 听点」发射方向取；HRTF 到达方向按「听点 → 声源」取
        let g_direct = dir.gain(unit(sub(dst, src.pos)), aim);
        let direct = Tap::pressure_dir((direct_delay_s - t_ref_single).max(0.0), r.max(DIRECT_MIN_DISTANCE_M),
            std::array::from_fn(|b| gain * g_direct[b] * (-0.5 * m_air[b] * r).exp()),
            unit(sub(src.pos, dst)), "direct");

        // ── ④ 一阶反射（镜像源法 + 遮挡 + 空气吸收），**只在建引擎时算一次**
        let groups = early::plane_groups(&mesh, 0.5, 1e-3);
        let taps = early::first_order(&mesh, &groups, src.pos, dst, &EarlyOpts { c, ..EarlyOpts::default() });
        let mut early_out = Vec::new();
        for t in &taps {
            let refl = absorber.reflect(t);
            // ⭐ 指向性按「声源 → 反射点」取，不是按到达方向
            let g_emit = dir.gain(unit(sub(t.point, src.pos)), aim);
            let path_len = (t.d1 + t.d2).max(1e-6);
            let mut amp = refl.specular;
            for b in 0..6 {
                amp[b] *= gain * g_emit[b] * (-0.5 * m_air[b] * path_len).exp();
            }
            early_out.push(tap_from_early(t, amp, dst, t_ref_single));
        }

        // ── ⑤ 晚期：T60 用**统一口径**并按频率对齐到标准 6 带槽位（`S0-C / S1-B / PLAN22_6 R-5`）
        // 电平采用与直达/早期同源的声压参考口径 `|H_late|² = 16π/A_b`（含声源 `gain²` 及
        // 4π 球面总辐射功率比 `diffuse_power_ratio = 1/Q`，指向性音箱少往墙面辐射的功率
        // 物理上不会进入扩散混响场），并用 `conserve_first_order` 扣除已由一阶镜面渲染出去的能量。
        let (t_pole, tail_method, tail_acceptable) = align_band_t60(bundle, convention);
        let mut tail = LateTail::build_pressure(&late_field, t_pole);
        let gain_sq = gain * gain;
        let diff_pow = dir.diffuse_power_ratio();
        for b in 0..N_BANDS {
            tail.level_sq[b] *= gain_sq * diff_pow[b];
        }
        let mut early_spec_sq = [0.0f64; N_BANDS];
        for t in &early_out {
            for b in 0..N_BANDS {
                early_spec_sq[b] += t.gain[b] * t.gain[b];
            }
        }
        let (conserved_level_sq, _) = rart_core::render::late::conserve_first_order(
            tail.level_sq, early_spec_sq,
        );
        tail.level_sq = conserved_level_sq;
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
        // ⛔⛔ `[S0-D，2026-12-14]` **模态路从生产断开**。
        //
        // # 为什么（`REV-F2`，外部评审指出 + 我逐条核实成立）
        //
        // 1. **物理范畴错**：`bundle.poles.modes` 是 **MoD-ART 的能量包络极点**
        //    （`modart/mod.rs:1-12`：`E(z)=ΣR_m/(1−λ_m z⁻¹)`，跑在 2000 Hz 能量包络采样率上，
        //    描述"各倍频程内声能量以什么速率衰减"）。
        //    而 `fem::resonator::Biquad::mode` 是 **FEM 声压驻波**的二阶节
        //    （描述 Schroeder 频率以下的**声压本征频率**）。
        //    把前者塞进后者 ⇒ 在 250/500/1k Hz 上放几个 Q≈2000 的尖锐正弦振铃器。
        // 2. **衰减率差 2 倍**：`engine.rs` 原来算 `σ = −13.8155/t60`，而 `Biquad` 里
        //    振幅按 `e^{−σt}` 衰减 ⇒ **能量**按 `e^{−2σt}` ⇒ 实际 T60 **减半**
        //    （对比 `late.rs` 的 `BandNoise` 正确写了 `2.0*tau`）。
        // 3. **谐振频率是猜的**：`Mode` 里**没有**极点相位（`arpack.rs:202` 默认
        //    `PoleRetain::RealPositive` ⇒ `Im(λ)≡0` ⇒ `arg(λ)≡0`），所以原来用**带中心**当
        //    谐振频率。而这恰恰是 `PLAN22 §12.5` 说的"5 带产物下整体低一个倍频程"的来源。
        // 4. **被偶然现象掩盖**：`ModalPath::process` 乘了 `×jω`（微分器，+6 dB/oct），
        //    碰巧补上了与 RAC 对比时缺的低频倾斜 ⇒ 看起来"接对了"。
        //
        // # 什么时候恢复
        //
        // 只有在 `.sabundle` 增加**独立的 `fem_modes` 段**（真 FEM 特征模态：
        // `fem::ModalBasis` → 频率 + ζ + 振型），且 `Convention` 明确它不属于 MoD-ART 之后。
        // 在那之前 `EngineConfig.modal` **恒为 `None`**。
        //
        // ⚠️ `f_x` 仍要算出并报告（`crossover::suggest_crossover`），因为它是
        // "该房间在哪个频率以下统计场不成立"的**物理事实**，与"我们有没有 FEM 模态"无关。
        let t60_lf = if t_pole[0].is_finite() { t_pole[0] } else { late_field.t60[0] };
        let f_x = rart_core::room::crossover::suggest_crossover(
            volume, surface, t60_lf.max(0.1), c).f_x.unwrap_or(f64::NAN);
        // `[PLAN23_1 Phase D]` 仅当产物包含独立 `fem_modes.bin`（真 FEM 声压本征模态）时启用低频模态路，
        // 且严格走 1 m 声压参考口径（`ModalDrive::Pressure`，无 `×jω` 微分倾斜）；
        // 绝不将 MoD-ART 能量包络极点误喂给声压谐振器（保留 S0-D 架构红线）。
        let (modal_params, modal_disabled_reason) = if let Some(fm) = &bundle.fem_modes {
            let max_hz = if f_x.is_finite() && f_x > 20.0 { f_x * 1.5 } else { 300.0 };
            let mut params = fm.eval_pressure_params(src.pos, dst, max_hz);
            for p in &mut params {
                p.2 *= gain;
            }
            if params.is_empty() {
                (params, "产物 fem_modes 段在交叉频率以下无有效模态".to_string())
            } else {
                (params, String::new())
            }
        } else {
            (
                Vec::new(),
                "产物不含独立 fem_modes 段（MoD-ART 能量包络极点 ≠ FEM 声压驻波，S0-D）".to_string(),
            )
        };

        let cfg = EngineConfig {
            direct,
            early: early_out.clone(),
            diffuse: Vec::new(),
            modal: if modal_params.is_empty() {
                None
            } else {
                let fx_use = if f_x.is_finite() && f_x > 20.0 { f_x } else { 200.0 };
                Some((modal_params.clone(), fx_use))
            },
            crossfade_width_oct: 1.0 / 3.0,
            crossfade_power: true,
            tail: Some(tail),
            late_transition: None,
        };
        let map_use = if (map.fs as f64 - fs).abs() > 0.5 {
            warnings.push(format!(
                "HRTF 采样率 {:.0} Hz 与引擎采样率 {:.0} Hz 不同，已在加载期自动窗控 sinc 重采样",
                map.fs, fs
            ));
            std::borrow::Cow::Owned(map.resample_to(fs as f32))
        } else {
            std::borrow::Cow::Borrowed(map)
        };
        let s_cfg = SpatialConfig {
            modal_drive: rart_core::render::graph::ModalDrive::Pressure,
            ..SpatialConfig::for_current_target(block, fs)
        };
        let renderer = SpatialRenderer::new(&map_use, cfg, s_cfg);

        Ok(Self {
            renderer, fs, block,
            diag: Diag {
                n_early: early_out.len(),
                n_groups: groups.len(),
                direct_delay_ms: r / c * 1e3,
                t60_sabine: late_field.t60,
                material_names: names,
                room_volume_m3: volume,
                room_surface_m2: surface,
                warnings,
                n_modal: modal_params.len(),
                f_x,
                modal_disabled_reason: modal_disabled_reason.to_string(),
                t60_summary_method: tail_method.join(","),
                t60_acceptable: tail_acceptable,
                directivity: dir.source.clone(),
            },
        })
    }

    /// **零堆分配**渲染一块（`x.len() == out_l.len() == out_r.len() == block`），`q` = 头部位姿（世界系）。
    pub fn render_block_into(&mut self, x: &[f32], q: Quat, out_l: &mut [f32], out_r: &mut [f32]) {
        self.renderer.process_into(x, q, out_l, out_r);
    }

    /// 渲染一块（`x.len() == block`），`q` = 头部位姿（世界系；兼容旧接口，热路径请用 [`Self::render_block_into`]）。
    pub fn render_block(&mut self, x: &[f32], q: Quat) -> (Vec<f32>, Vec<f32>) {
        self.renderer.process(x, q)
    }

    /// 只读诊断：返回直达声与全部一阶早期反射的相对延迟（秒）。
    pub fn direct_and_early_delays_s(&self) -> (f64, Vec<f64>) {
        self.renderer.direct_and_early_delays_s()
    }
}

struct SideCacheState {
    /// 按声源精确位坐标 `[x, y, z]` 缓存对应 `SideAnalyzer`（最多保留 64 组，LRU 淘汰）。
    entries: Vec<([u64; 3], std::sync::Arc<early::SideAnalyzer>)>,
    hits: usize,
    misses: usize,
}

#[inline]
fn pos_cache_key(p: [f64; 3]) -> [u64; 3] {
    // 归一化 -0.0 → +0.0，避免浮点符号零导致伪未命中
    let norm = |v: f64| if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
    [norm(p[0]), norm(p[1]), norm(p[2])]
}

/// 房间静态几何与声学参数缓存（`PLAN25 Phase 1.5`）。
///
/// 在漫游期间重复触发听点重算时，免去每帧重建 `MeshData`、`Bvh`、`plane_groups`、
/// 各静态声源 `SideAnalyzer`、吸声表与 `LateField`，将单次后台早反重建提速 50–100×；
/// 若 UI 交互修改了声源位置，则按精确声源坐标键自动失效并重算该声源的 `SideAnalyzer`。
pub struct RoomAcousticsCache {
    mesh: MeshData,
    bvh: rart_core::geom::bvh::Bvh,
    groups: Vec<early::PlaneGroup>,
    side_cache: std::sync::Mutex<SideCacheState>,
    names: Vec<String>,
    absorber: Absorber,
    base_warnings: Vec<String>,
    volume: f64,
    surface: f64,
    c: f64,
    m_air: [f64; N_BANDS],
    late_field: LateField,
    shared_tail_base: LateTail,
    tail_method: Vec<&'static str>,
    tail_acceptable: bool,
    f_x: f64,
    lo: [f64; 3],
    hi: [f64; 3],
    room_id_hash: u64,
}

impl RoomAcousticsCache {
    pub fn new(bundle: &Bundle) -> Result<Self, String> {
        let convention = rart_core::Convention::default();
        let mesh = mesh_from_bundle(bundle)?;
        let names: Vec<String> = bundle.materials.materials.keys().cloned().collect();
        let (alpha, scatter, base_warnings) = align_bands(bundle);
        let absorber = Absorber::new(names.clone(), alpha).with_scatter(scatter);

        let mut areas = vec![0.0f64; names.len()];
        let mut surface = 0.0f64;
        for t in 0..mesh.faces.len() {
            let a = mesh.area(t);
            surface += a;
            let mi = bundle.geometry.material_ids.get(t).copied().unwrap_or(0) as usize;
            if mi < areas.len() {
                areas[mi] += a;
            }
        }
        let volume = bundle.topology.volume_m3;
        let air = rart_core::phys::air::AirParams {
            temperature_c: bundle.manifest.recipe.air_temperature_c.unwrap_or(20.0),
            relative_humidity_pct: bundle.manifest.recipe.air_humidity_pct.unwrap_or(50.0),
            pressure_kpa: 101.325,
            band_eval: match bundle.manifest.recipe.air_band_eval.as_deref() {
                Some("lower") => rart_core::phys::air::BandFreqEval::LowerBoundary,
                _ => rart_core::phys::air::BandFreqEval::Center,
            },
        };
        let c = (331.3 + 0.606 * air.temperature_c).max(200.0);
        let m_air: [f64; N_BANDS] = std::array::from_fn(|b| {
            air.m_per_m_at_band(rart_core::room::absorption::OCTAVE_CENTERS_HZ[b])
        });
        let late_field = LateField::with_air(volume, surface, &areas, &absorber, air);
        let (t_pole, tail_method, tail_acceptable) = align_band_t60(bundle, convention);
        let shared_tail_base = LateTail::build_pressure(&late_field, t_pole);
        let t60_lf = if t_pole[0].is_finite() { t_pole[0] } else { late_field.t60[0] };
        let f_x = rart_core::room::crossover::suggest_crossover(volume, surface, t60_lf.max(0.1), c)
            .f_x
            .unwrap_or(f64::NAN);
        let bvh = rart_core::geom::bvh::Bvh::build(&mesh);
        let groups = early::plane_groups(&mesh, 0.5, 1e-3);
        let (lo, hi) = bbox(&mesh);

        // 房间稳定指纹：用于判定热切换是否仍在同一房间内（可无缝继承常驻 FDN 与直达状态）
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(volume.to_bits());
        mix(surface.to_bits());
        mix(mesh.faces.len() as u64);
        mix(mesh.verts.len() as u64);
        for &t in &shared_tail_base.t60 {
            mix(t.to_bits());
        }

        Ok(Self {
            mesh,
            bvh,
            groups,
            side_cache: std::sync::Mutex::new(SideCacheState {
                entries: Vec::with_capacity(8),
                hits: 0,
                misses: 0,
            }),
            names,
            absorber,
            base_warnings,
            volume,
            surface,
            c,
            m_air,
            late_field,
            shared_tail_base,
            tail_method,
            tail_acceptable,
            f_x,
            lo,
            hi,
            room_id_hash: h,
        })
    }

    /// 返回 `(hits, misses)`：按声源位置索引的 `SideAnalyzer` 缓存命中与重算次数。
    pub fn side_cache_stats(&self) -> (usize, usize) {
        let g = self.side_cache.lock().unwrap_or_else(|e| e.into_inner());
        (g.hits, g.misses)
    }

    /// 复用房间静态 `Bvh` 与按声源坐标精确校验的 `SideAnalyzer` 计算一阶早期反射（与 `early::first_order` 逐位一致）。
    ///
    /// - 声源位置未变（例如听者 WASD 漫游或 UI 仅调 toe-in/分频/PEQ）：O(1) 命中缓存；
    /// - 声源位置发生变化（例如 UI 调整音箱间距、吊装高度或切换布局）：自动重算该声源并更新缓存。
    fn first_order_cached(
        &self,
        src_pos: [f64; 3],
        dst: [f64; 3],
        opts: &EarlyOpts,
    ) -> Vec<EarlyTap> {
        const MAX_ENTRIES: usize = 64;
        let key = pos_cache_key(src_pos);
        let cached = {
            let mut st = self.side_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = st.entries.iter().position(|(k, _)| *k == key) {
                st.hits += 1;
                let entry = st.entries.remove(pos);
                let arc = std::sync::Arc::clone(&entry.1);
                st.entries.push(entry);
                Some(arc)
            } else {
                None
            }
        };
        let sides = match cached {
            Some(arc) => arc,
            None => {
                let built = std::sync::Arc::new(early::SideAnalyzer::from_bvh(
                    &self.bvh,
                    &self.mesh,
                    &self.groups,
                    src_pos,
                ));
                let mut st = self.side_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = st.entries.iter().position(|(k, _)| *k == key) {
                    st.hits += 1;
                    let entry = st.entries.remove(pos);
                    let arc = std::sync::Arc::clone(&entry.1);
                    st.entries.push(entry);
                    arc
                } else {
                    st.misses += 1;
                    if st.entries.len() >= MAX_ENTRIES {
                        st.entries.remove(0);
                    }
                    st.entries.push((key, std::sync::Arc::clone(&built)));
                    built
                }
            }
        };
        early::first_order_cached(&self.bvh, &self.mesh, &self.groups, &sides, src_pos, dst, opts)
    }
}

/// **多声源共享房间 FDN 双耳渲染引擎**（`PLAN23_1 Phase D` + `PLAN25 Phase 1.5` 三段式连续漫游）。
///
/// # 架构特性
/// 1. 房间几何、平面组、吸声表与重采样后 HRTF 表仅构造一次（[`RoomAcousticsCache`]）；
/// 2. 每个声源拥有独立的直达声 + 一阶镜像早期反射 + 可选 FEM 声压模态路 + 逐路头追 HRTF；
/// 3. **全场景共享一套 16 路正交 FDN 晚期混响与扩散场双耳卷积器**，同房间漫游切换时直接移交
///    FDN 延迟线、扩散卷积器与直达卷积器状态（零重置、零分配），仅对预热后的早期+模态支路长淡化；
/// 4. 稳态、连续移动与头动热路径 [`Self::render_block_into`] / [`Self::render_split_into`] **严格零堆分配**。
/// 多声源渲染档位配置（将原生桌面高精路径与 WASM 性能优化项 `1(2)+1(3)` 明确解耦）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderProfile {
    /// 早期反射空间化模式：
    /// - 原生默认 `PerReflectionHrtf`（macOS 原样不变）；
    /// - WASM 默认 `FoAmbisonics`（优化项 `1(3)`：所有声源早反合流至全场唯一 4 通道 FOA 解码器）。
    pub early_mode: EarlySpatialMode,
    /// 优化项 `1(2)`：对 `Lr4LowPass(fc <= 160 Hz)` 的超低声源自动切入零 FFT Woodworth ITD 快路径。
    pub sub_fast_path: bool,
}

impl RenderProfile {
    /// 原生桌面全精度档位（macOS / Linux / Windows 默认，与既有实现逐位一致）。
    pub const fn native_full() -> Self {
        Self {
            early_mode: EarlySpatialMode::PerReflectionHrtf,
            sub_fast_path: false,
        }
    }

    /// 浏览器 WASM 轻量化档位（同时开启优化项 `1(2)` 超低快路径与 `1(3)` FOA 早反合流）。
    pub const fn wasm_optimized() -> Self {
        Self {
            early_mode: EarlySpatialMode::FoAmbisonics,
            sub_fast_path: true,
        }
    }

    /// 按编译目标平台自动选择默认档位（macOS/Linux/Windows 保持原生全精度，WASM 自动开启 `1(2)+1(3)`）。
    pub const fn for_current_target() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self::wasm_optimized()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self::native_full()
        }
    }

    /// 按并发声源数自适应选择渲染档位：
    /// - `n_sources <= 4`：原生桌面保持逐反射 HRTF（`PerReflectionHrtf`, `sub_fast_path: false`），
    ///   与既有 `native_full()` 逐位一致；WASM 保持 `wasm_optimized()`；
    /// - `n_sources > 4`（如 5.1 / 7.1.4 / 9.1.6 / 24 声源）：自动启用共享 FOA 早反总线与超低快路径
    ///   （`FoAmbisonics`, `sub_fast_path: true`），将 12–16 声源 48 kHz 实时负载稳控在 < 25% RT CPU。
    pub const fn adaptive(n_sources: usize) -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = n_sources;
            Self::wasm_optimized()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if n_sources <= 4 {
                Self::native_full()
            } else {
                Self {
                    early_mode: EarlySpatialMode::FoAmbisonics,
                    sub_fast_path: true,
                }
            }
        }
    }
}

impl Default for RenderProfile {
    fn default() -> Self {
        Self::for_current_target()
    }
}

/// 序列化友好的单条早期反射抽头（供 Web Worker 离线射线追踪后跨线程传送给 AudioWorklet）。
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EarlyTapDto {
    /// Excess travel time over this source's direct path, in seconds.
    /// Reject legacy absolute timestamps instead of silently shifting old snapshots.
    #[serde(rename = "excess_delay_s")]
    pub delay_s: f64,
    pub gain: [f64; N_BANDS],
    pub direction: [f64; 3],
}

/// 漫游听点平移后的轻量早期反射快照（不含 FDN/HRTF/FFT 资产，仅 ~3-5 KB）。
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EarlyMoveSnapshot {
    pub n_sources: usize,
    pub sources_early: Vec<Vec<EarlyTapDto>>,
    pub shared_tail_level_sq: [f64; N_BANDS],
}

pub struct MultiSourceEngine {
    pub fs: f64,
    pub block: usize,
    pub profile: RenderProfile,
    room_id_hash: u64,
    sources: Vec<SpatialRenderer>,
    live_early: Vec<LiveEarly>,
    source_gains: Vec<f64>,
    source_positions: Vec<[f64; 3]>,
    source_aims: Vec<[f64; 3]>,
    source_dirs: Vec<Directivity>,
    /// 各声源前端零分配 Biquad IIR 链（LR4 分频 / PEQ / 声程对齐延迟）
    source_dsp: Vec<SourceDspChain>,
    /// 各声源前端 DSP 6 带功率权重（用于轻量化漫游早反能量守恒）
    source_dsp_band_pow: Vec<[f64; N_BANDS]>,
    /// 扣除一阶早反前的共享晚场能量基线（已乘 `diffuse_power_ratio`）
    shared_tail_base_level_sq: [f64; N_BANDS],
    c_sound: f64,
    has_fem_modes: bool,
    m_air: [f64; N_BANDS],
    shared_tail: LateTail,
    shared_fdn: rart_core::render::late::FdnLate,
    /// 当任意声源启用 `fem_modes` 时对共享 FDN 晚场施加与 `StreamEngine` 同阶的 `f_x` 高通（`Butter3`）
    shared_fdn_hp: Option<[rart_core::render::split::Butter3; 2]>,
    diffuse_l: rart_core::hrtf::conv::Convolver,
    diffuse_r: rart_core::hrtf::conv::Convolver,
    diffuse_coherence: f64,
    /// 优化项 `1(3)`：当 `profile.early_mode == FoAmbisonics` 时全场共享一套 4 通道 FOA 双耳解码器。
    shared_foa: Option<FoaBinauralDecoder>,
    foa_w: Vec<f32>,
    foa_y: Vec<f32>,
    foa_z: Vec<f32>,
    foa_x: Vec<f32>,
    /// 各声源的建引擎诊断
    pub diag: Vec<Diag>,
    /// 共享房间 FDN 的 6 带 T60（秒）
    pub shared_t60: [f64; N_BANDS],
    // ── 预分配零堆分配热路径缓冲 ──
    dsp_buf: Vec<f32>,
    src_l: Vec<f32>,
    src_r: Vec<f32>,
    /// 各声源独立的 FDN 注入缓冲（正交非相干多源注入，严格零堆分配）
    late_src_bufs: Vec<Vec<f64>>,
    late_chans: Vec<Vec<f64>>,
    late_in_l: Vec<f32>,
    late_in_r: Vec<f32>,
    conv_l: Vec<f32>,
    conv_r: Vec<f32>,
}

impl MultiSourceEngine {
    /// 以全向声源构建多声源共享 FDN 引擎。
    pub fn new(
        bundle: &Bundle,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
    ) -> Result<Self, String> {
        let omni = Directivity::omni();
        let dirs: Vec<(&Directivity, [f64; 3])> =
            vec![(&omni, [1.0, 0.0, 0.0]); scene.sources.len()];
        Self::new_with_sources(bundle, scene, map, fs, block, &dirs)
    }

    /// 为场景中所有声源构建共享房间 FDN 双耳引擎（可逐声源指定指向性与朝向）。
    pub fn new_with_sources(
        bundle: &Bundle,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
        source_dirs: &[(&Directivity, [f64; 3])],
    ) -> Result<Self, String> {
        let cache = RoomAcousticsCache::new(bundle)?;
        Self::new_with_cache_and_dsp(bundle, &cache, scene, map, fs, block, source_dirs, &[])
    }

    /// 为场景中所有声源构建共享房间 FDN 双耳引擎（支持逐声源指向性与零分配 Biquad 分频/PEQ/延迟链）。
    pub fn new_with_sources_and_dsp(
        bundle: &Bundle,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
        source_dirs: &[(&Directivity, [f64; 3])],
        source_dsp: &[SourceDspSpec],
    ) -> Result<Self, String> {
        let cache = RoomAcousticsCache::new(bundle)?;
        Self::new_with_cache_dsp_and_pose(
            bundle,
            &cache,
            scene,
            map,
            fs,
            block,
            source_dirs,
            source_dsp,
            Quat::IDENTITY,
        )
    }

    /// 复用 [`RoomAcousticsCache`] 快速构建多声源引擎（供后台漫游热重建复用，跳过网格与平面组重建）。
    pub fn new_with_cache(
        bundle: &Bundle,
        cache: &RoomAcousticsCache,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
        source_dirs: &[(&Directivity, [f64; 3])],
    ) -> Result<Self, String> {
        Self::new_with_cache_dsp_and_pose(
            bundle,
            cache,
            scene,
            map,
            fs,
            block,
            source_dirs,
            &[],
            Quat::IDENTITY,
        )
    }

    /// 复用 [`RoomAcousticsCache`] 快速构建多声源引擎（含逐路 Biquad 分频/PEQ/声程延迟链）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_cache_and_dsp(
        bundle: &Bundle,
        cache: &RoomAcousticsCache,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
        source_dirs: &[(&Directivity, [f64; 3])],
        source_dsp_specs: &[SourceDspSpec],
    ) -> Result<Self, String> {
        Self::new_with_cache_dsp_and_pose(
            bundle,
            cache,
            scene,
            map,
            fs,
            block,
            source_dirs,
            source_dsp_specs,
            Quat::IDENTITY,
        )
    }

    /// 复用 [`RoomAcousticsCache`] 快速构建多声源引擎，并按当前实时头姿 `initial_pose`
    /// 在后台线程预先对齐全部路径 HRIR，消除音频线程 Block 0 集中 FFT 峰值尖刺。
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_cache_dsp_and_pose(
        bundle: &Bundle,
        cache: &RoomAcousticsCache,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
        source_dirs: &[(&Directivity, [f64; 3])],
        source_dsp_specs: &[SourceDspSpec],
        initial_pose: Quat,
    ) -> Result<Self, String> {
        Self::new_with_cache_dsp_pose_and_profile(
            bundle,
            cache,
            scene,
            map,
            fs,
            block,
            source_dirs,
            source_dsp_specs,
            initial_pose,
            RenderProfile::adaptive(scene.sources.len()),
        )
    }

    /// 显式指定 [`RenderProfile`]（例如桌面测试对比 `wasm_optimized()` 的 `1(2)+1(3)` 加速效果）。
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_cache_dsp_pose_and_profile(
        bundle: &Bundle,
        cache: &RoomAcousticsCache,
        scene: &Scene,
        map: &Map,
        fs: f64,
        block: usize,
        source_dirs: &[(&Directivity, [f64; 3])],
        source_dsp_specs: &[SourceDspSpec],
        initial_pose: Quat,
        profile: RenderProfile,
    ) -> Result<Self, String> {
        scene.validate()?;
        if scene.sources.is_empty() {
            return Err("多声源场景至少需要 1 个声源".into());
        }
        if source_dirs.len() != scene.sources.len() {
            return Err(format!(
                "指向性数组长度 {} ≠ 场景声源数 {}",
                source_dirs.len(),
                scene.sources.len()
            ));
        }

        let dst = scene.listener;
        let mut shared_tail = cache.shared_tail_base.clone();
        let shared_t60 = shared_tail.t60;
        let c = cache.c;
        let m_air = cache.m_air;
        let f_x = cache.f_x;
        let (lo, hi) = (cache.lo, cache.hi);

        let mut hrtf_warn = Vec::new();
        let map_use = if (map.fs as f64 - fs).abs() > 0.5 {
            hrtf_warn.push(format!(
                "HRTF 采样率 {:.0} Hz 与引擎采样率 {:.0} Hz 不同，已在加载期自动窗控 sinc 重采样",
                map.fs, fs
            ));
            std::borrow::Cow::Owned(map.resample_to(fs as f32))
        } else {
            std::borrow::Cow::Borrowed(map)
        };

        let mut live_early = Vec::new();
        let mut sources = Vec::with_capacity(scene.sources.len());
        let mut source_gains = Vec::with_capacity(scene.sources.len());
        let mut source_positions = Vec::with_capacity(scene.sources.len());
        let mut source_aims = Vec::with_capacity(scene.sources.len());
        let mut owned_dirs = Vec::with_capacity(scene.sources.len());
        let mut source_dsp = Vec::with_capacity(scene.sources.len());
        let mut source_dsp_band_pow = Vec::with_capacity(scene.sources.len());
        let mut diag = Vec::with_capacity(scene.sources.len());
        let mut unit_early_spec_sq_sum = [0.0f64; N_BANDS];
        let mut total_band_pow = [0.0f64; N_BANDS];
        let mut weighted_diff_pow = [0.0f64; N_BANDS];
        let mut simple_diff_pow_sum = [0.0f64; N_BANDS];
        let mut shared_fx: Option<f64> = None;

        // 审查修复 #1 + #2：多声源统一全局参考时间零点 t_ref：
        // - 若产物含 FEM 模态（ModalPath 天然携带绝对飞行时间 r_k/c），则 t_ref = 0.0 保留全物理时间轴；
        // - 否则 t_ref = min_k(r_k / c)，既消除公共无用延迟，又严格保留各音箱之间的真实到达时间差（Haas 效应）
        //   以及 PA 线阵/低音炮的真实声程差，使低音炮 DSP 声程对齐延时方向完全正确。
        let has_fem_modes = bundle.fem_modes.is_some();
        let t_ref = if has_fem_modes {
            0.0
        } else {
            scene
                .sources
                .iter()
                .map(|s| dist(s.pos, dst) / c)
                .fold(f64::INFINITY, f64::min)
                .max(0.0)
        };

        for (si, src) in scene.sources.iter().enumerate() {
            let (dir, aim) = source_dirs[si];
            let dsp_spec = source_dsp_specs
                .get(si)
                .cloned()
                .unwrap_or_else(SourceDspSpec::bypass);
            let dsp_band_pow: [f64; N_BANDS] = std::array::from_fn(|b| {
                dsp_spec.magnitude_sq_at(OCTAVE_CENTERS_HZ[b], fs)
            });
            source_dsp_band_pow.push(dsp_band_pow);
            source_dsp.push(SourceDspChain::new(&dsp_spec, fs));
            let gain = 10f64.powf(src.gain_db / 20.0);
            let g2 = gain * gain;
            let dp = dir.diffuse_power_ratio();
            for b in 0..N_BANDS {
                let w_b = g2 * dsp_band_pow[b];
                total_band_pow[b] += w_b;
                weighted_diff_pow[b] += w_b * dp[b];
                simple_diff_pow_sum[b] += dp[b];
            }
            source_gains.push(gain);
            source_positions.push(src.pos);
            source_aims.push(aim);
            owned_dirs.push(dir.clone());

            let mut warnings = cache.base_warnings.clone();
            warnings.extend(hrtf_warn.iter().cloned());
            for (label, p) in [("声源", src.pos), ("听者", dst)] {
                for k in 0..3 {
                    if p[k] < lo[k] - 1e-6 || p[k] > hi[k] + 1e-6 {
                        warnings.push(format!(
                            "{label} {p:?} 在房间包围盒外（{lo:?}…{hi:?}）——单位对吗？"
                        ));
                        break;
                    }
                }
            }

            let r = dist(src.pos, dst);
            let direct_delay_s = r / c;
            let rel_direct_delay_s = (direct_delay_s - t_ref).max(0.0);
            let g_direct = dir.gain(unit(sub(dst, src.pos)), aim);
            let direct = Tap::pressure_dir(
                rel_direct_delay_s,
                r.max(DIRECT_MIN_DISTANCE_M),
                std::array::from_fn(|b| gain * g_direct[b] * (-0.5 * m_air[b] * r).exp()),
                unit(sub(src.pos, dst)),
                "direct",
            );

            let taps = cache.first_order_cached(
                src.pos,
                dst,
                &EarlyOpts { c, ..EarlyOpts::default() },
            );
            let mut early_out = Vec::with_capacity(taps.len());
            for t in &taps {
                let refl = cache.absorber.reflect(t);
                let g_emit = dir.gain(unit(sub(t.point, src.pos)), aim);
                let path_len = (t.d1 + t.d2).max(1e-6);
                let mut amp = refl.specular;
                for b in 0..N_BANDS {
                    amp[b] *= gain * g_emit[b] * (-0.5 * m_air[b] * path_len).exp();
                }
                let tap = tap_from_early(t, amp, dst, t_ref);
                if gain > 1e-12 {
                    let inv_g = 1.0 / gain;
                    for b in 0..N_BANDS {
                        let ug = tap.gain[b] * inv_g;
                        unit_early_spec_sq_sum[b] += ug * ug * g2 * dsp_band_pow[b];
                    }
                }
                early_out.push(tap);
            }

            let (modal_params, modal_disabled_reason) = if let Some(fm) = &bundle.fem_modes {
                let max_hz = if f_x.is_finite() && f_x > 20.0 { f_x * 1.5 } else { 300.0 };
                let mut params = fm.eval_pressure_params(src.pos, dst, max_hz);
                for p in &mut params {
                    p.2 *= gain;
                }
                if params.is_empty() {
                    (params, "产物 fem_modes 段在交叉频率以下无有效模态".to_string())
                } else {
                    (params, String::new())
                }
            } else {
                (
                    Vec::new(),
                    "产物不含独立 fem_modes 段（MoD-ART 能量包络极点 ≠ FEM 声压驻波，S0-D）"
                        .to_string(),
                )
            };

            let mut cfg = EngineConfig {
                direct,
                early: early_out.clone(),
                diffuse: Vec::new(),
                modal: if modal_params.is_empty() {
                    None
                } else {
                    let fx_use = if f_x.is_finite() && f_x > 20.0 { f_x } else { 200.0 };
                    shared_fx = Some(fx_use);
                    Some((modal_params.clone(), fx_use))
                },
                crossfade_width_oct: 1.0 / 3.0,
                crossfade_power: true,
                // ⛔ 各声源不单独建 FDN，共享全局一套房间 FDN
                tail: None,
                late_transition: None,
            };
            if profile.early_mode == EarlySpatialMode::FoAmbisonics {
                // Core consumes the tap Vec on swap. Keep both fading sets here instead.
                live_early.push(LiveEarly::new(fs, block, cache.groups.len().max(48),
                    rel_direct_delay_s, &cfg.early, cfg.modal.as_ref().map(|m| m.1)));
                cfg.early.clear();
            }
            let is_sub_lpf = profile.sub_fast_path
                && matches!(dsp_spec.crossover, CrossoverFilter::Lr4LowPass(fc) if fc <= 160.0);
            let s_cfg = SpatialConfig {
                block,
                fs,
                ir_update_deg: 2.0,
                diffuse_coherence: 0.3,
                modal_drive: rart_core::render::graph::ModalDrive::Pressure,
                early_mode: profile.early_mode,
                sub_fast_path: is_sub_lpf,
            };
            let mut renderer = SpatialRenderer::new_with_initial_pose(
                &map_use,
                cfg,
                s_cfg,
                initial_pose,
            );
            // 预热早反与相对直达延迟环容量（220 ms 覆盖 ~75 m 厅堂相对飞行时间与一阶反射），
            // 确保后续 WASD 漫游在线更新相对延迟与早反快照时稳态零堆分配
            renderer.reserve_early_pool(48, 0.22);
            sources.push(renderer);
            diag.push(Diag {
                n_early: early_out.len(),
                n_groups: cache.groups.len(),
                direct_delay_ms: r / c * 1e3,
                t60_sabine: cache.late_field.t60,
                material_names: cache.names.clone(),
                room_volume_m3: cache.volume,
                room_surface_m2: cache.surface,
                warnings,
                n_modal: modal_params.len(),
                f_x,
                modal_disabled_reason,
                t60_summary_method: cache.tail_method.join(","),
                t60_acceptable: cache.tail_acceptable,
                directivity: dir.source.clone(),
            });
        }

        // 共享房间 FDN 能量守恒：
        // 1. 按各声源 4π 球面辐射功率比 `diffuse_power_ratio = 1/Q` 缩放扩散场能量
        //    （omni 为 1.0；实测指向性音箱按实测 Sound Power 物理降低晚期混响电平，推高临界距离 r_c = √(Q·A/16π)）；
        // 2. 扣除各声源平均单位增益一阶镜面能量（与 BinauralEngine 单源同口径）；
        // 3. 按房间平均自由程 τ_mfp = 4V/(cS) 设置物理 FDN 起振窗 [τ_mfp, 3·τ_mfp]，
        //    避免最短延迟线 (~6.5 ms) 提前落入直达声 Haas 融合窗；
        // 4. 可选 `f_x` 高通（有 `fem_modes` 时切除 `< f_x` 避免与模态路低频叠加 +3~+6 dB，`REV-P1-4`）。
        let n_src = scene.sources.len().max(1) as f64;
        for b in 0..N_BANDS {
            let avg_dp = if total_band_pow[b] > 1e-18 {
                weighted_diff_pow[b] / total_band_pow[b]
            } else {
                simple_diff_pow_sum[b] / n_src
            };
            shared_tail.level_sq[b] *= avg_dp;
        }
        let shared_tail_base_level_sq = shared_tail.level_sq;
        let avg_unit_early_spec_sq: [f64; N_BANDS] = std::array::from_fn(|b| {
            let denom = if total_band_pow[b] > 1e-18 {
                total_band_pow[b]
            } else {
                n_src
            };
            unit_early_spec_sq_sum[b] / denom
        });
        let (conserved_level_sq, _) = rart_core::render::late::conserve_first_order(
            shared_tail.level_sq,
            avg_unit_early_spec_sq,
        );
        shared_tail.level_sq = conserved_level_sq;
        let mfp_s = if cache.surface > 1e-6 && cache.volume > 1e-6 {
            4.0 * cache.volume / (cache.c * cache.surface)
        } else {
            0.015
        };
        // 采用单抽头纯几何预延迟 `Some((pre_t0, pre_t0))`（各线首回声起振 ≥ τ_mfp，
        // 保持 16 路互质延迟线自然错开，同时避免多抽头反相起振核在低频倍频程引入梳状抵消）。
        let pre_t0 = mfp_s.clamp(0.005, 0.030);
        let shared_fdn = rart_core::render::late::FdnLate::new(
            &shared_tail,
            fs,
            2,
            30.0,
            Some((pre_t0, pre_t0)),
        );
        let shared_fdn_hp = shared_fx.map(|fx| {
            let fc = fx.clamp(20.0, fs * 0.45);
            [
                rart_core::render::split::Butter3::new(fs, fc, true),
                rart_core::render::split::Butter3::new(fs, fc, true),
            ]
        });
        let d_hrir = map_use.diffuse_hrir();
        let il = rart_core::hrtf::apply_delay_sinc(
            &d_hrir.taps_l,
            d_hrir.delay_l,
            rart_core::hrtf::DELAY_HALF,
        );
        let ir = rart_core::hrtf::apply_delay_sinc(
            &d_hrir.taps_r,
            d_hrir.delay_r,
            rart_core::hrtf::DELAY_HALF,
        );
        let diffuse_l = rart_core::hrtf::conv::Convolver::new(block, &il);
        let diffuse_r = rart_core::hrtf::conv::Convolver::new(block, &ir);
        let use_shared_foa = profile.early_mode == EarlySpatialMode::FoAmbisonics;
        let shared_foa = use_shared_foa.then(|| FoaBinauralDecoder::new(&map_use, block));
        let foa_len = if use_shared_foa { block } else { 0 };

        Ok(Self {
            fs,
            block,
            profile,
            room_id_hash: cache.room_id_hash,
            sources,
            live_early,
            source_gains,
            source_positions,
            source_aims,
            source_dirs: owned_dirs,
            source_dsp,
            source_dsp_band_pow,
            shared_tail_base_level_sq,
            c_sound: c,
            has_fem_modes,
            m_air,
            shared_tail,
            shared_fdn,
            shared_fdn_hp,
            diffuse_l,
            diffuse_r,
            diffuse_coherence: 0.3,
            shared_foa,
            foa_w: vec![0.0f32; foa_len],
            foa_y: vec![0.0f32; foa_len],
            foa_z: vec![0.0f32; foa_len],
            foa_x: vec![0.0f32; foa_len],
            diag,
            shared_t60,
            dsp_buf: vec![0.0f32; block],
            src_l: vec![0.0f32; block],
            src_r: vec![0.0f32; block],
            late_src_bufs: vec![vec![0.0f64; block]; scene.sources.len()],
            late_chans: vec![vec![0.0f64; block]; 2],
            late_in_l: vec![0.0f32; block],
            late_in_r: vec![0.0f32; block],
            conv_l: vec![0.0f32; block],
            conv_r: vec![0.0f32; block],
        })
    }

    pub fn num_sources(&self) -> usize {
        self.sources.len()
    }

    /// 累计所有声源方向性 HRIR 刷新次数（供 `RealtimeStats` 遥测）。
    pub fn ir_updates(&self) -> u64 {
        self.sources.iter().map(|s| s.ir_updates).sum()
    }

    /// 是否存在任一声源正在执行原位早期反射交叉淡化。
    #[inline]
    pub fn is_early_fading(&self) -> bool {
        self.live_early.iter().any(LiveEarly::fading)
    }

    /// 离线/后台线程纯几何计算漫游新听点的早期反射快照（零 FDN/HRTF/FFT 分配，供 Web Worker 异步推送）。
    pub fn compute_early_move_snapshot(
        &self,
        cache: &RoomAcousticsCache,
        listener: [f64; 3],
    ) -> EarlyMoveSnapshot {
        let c = cache.c;
        let m_air = cache.m_air;
        let mut sources_early = Vec::with_capacity(self.sources.len());
        let mut unit_early_spec_sq_sum = [0.0f64; N_BANDS];
        let mut total_band_pow = [0.0f64; N_BANDS];

        for si in 0..self.sources.len() {
            let src_pos = self.source_positions[si];
            let gain = self.source_gains[si];
            let g2 = gain * gain;
            let dsp_bp = self.source_dsp_band_pow[si];
            for b in 0..N_BANDS {
                total_band_pow[b] += g2 * dsp_bp[b];
            }
            let dir = &self.source_dirs[si];
            let aim = self.source_aims[si];

            let taps = cache.first_order_cached(
                src_pos,
                listener,
                &EarlyOpts { c, ..EarlyOpts::default() },
            );
            let mut dto_list = Vec::with_capacity(taps.len());
            for t in &taps {
                let refl = cache.absorber.reflect(t);
                let g_emit = dir.gain(unit(sub(t.point, src_pos)), aim);
                let path_len = (t.d1 + t.d2).max(1e-6);
                let mut amp = refl.specular;
                for b in 0..N_BANDS {
                    amp[b] *= gain * g_emit[b] * (-0.5 * m_air[b] * path_len).exp();
                }
                let tap = tap_from_early(t, amp, listener, dist(src_pos, listener) / c);
                if gain > 1e-12 {
                    let inv_g = 1.0 / gain;
                    for b in 0..N_BANDS {
                        let ug = tap.gain[b] * inv_g;
                        unit_early_spec_sq_sum[b] += ug * ug * g2 * dsp_bp[b];
                    }
                }
                dto_list.push(EarlyTapDto {
                    delay_s: tap.delay_s,
                    gain: tap.gain,
                    direction: tap.direction,
                });
            }
            sources_early.push(dto_list);
        }

        let n_src = self.sources.len().max(1) as f64;
        let avg_unit_early_spec_sq: [f64; N_BANDS] = std::array::from_fn(|b| {
            let denom = if total_band_pow[b] > 1e-18 {
                total_band_pow[b]
            } else {
                n_src
            };
            unit_early_spec_sq_sum[b] / denom
        });
        let (conserved_level_sq, _) = rart_core::render::late::conserve_first_order(
            self.shared_tail_base_level_sq,
            avg_unit_early_spec_sq,
        );
        EarlyMoveSnapshot {
            n_sources: self.sources.len(),
            sources_early,
            shared_tail_level_sq: conserved_level_sq,
        }
    }

    /// 实时音频线程超轻量原位应用早期反射快照（零射线追踪、零堆分配，超过预留容量时整组拒绝）。
    /// 仅在 `wasm_optimized`（`FoAmbisonics` + `sub_fast_path`）下启用，成功返回 `true`。
    pub fn apply_early_move_snapshot(
        &mut self,
        snap: &EarlyMoveSnapshot,
        crossfade_s: f64,
    ) -> bool {
        if snap.n_sources != self.sources.len() || snap.sources_early.len() != self.sources.len() {
            return false;
        }
        if self.live_early.len() != snap.n_sources || !crossfade_s.is_finite()
            || snap.shared_tail_level_sq.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.live_early.iter().zip(&snap.sources_early).any(|(bank, taps)| !bank.accepts(taps))
        {
            return false;
        }
        let fade_len = ((crossfade_s * self.fs).round() as usize).max(self.block);
        for (bank, taps) in self.live_early.iter_mut().zip(&snap.sources_early) {
            bank.swap(taps, fade_len);
        }
        self.shared_tail.level_sq = snap.shared_tail_level_sq;
        self.shared_fdn.set_tail(&self.shared_tail);
        true
    }

    /// **严格零堆分配**逐块连续更新直达声（Layer 1：距离 `1/r` + 相对到达时间差 + 空气吸收 + 指向性 + 世界到达方向）。
    pub fn update_listener_live(&mut self, listener: [f64; 3]) {
        if !listener.iter().all(|v| v.is_finite()) {
            return;
        }
        let t_ref = if self.has_fem_modes {
            0.0
        } else {
            self.source_positions
                .iter()
                .map(|&p| dist(p, listener) / self.c_sound)
                .fold(f64::INFINITY, f64::min)
                .max(0.0)
        };
        for si in 0..self.sources.len() {
            let src_pos = self.source_positions[si];
            let r = dist(src_pos, listener);
            let r_eff = r.max(DIRECT_MIN_DISTANCE_M);
            let inv_r = 1.0 / r_eff;
            let dir_to_src = unit(sub(src_pos, listener));
            let emit_dir = unit(sub(listener, src_pos));
            let g_emit = self.source_dirs[si].gain(emit_dir, self.source_aims[si]);
            let gain = self.source_gains[si];
            let band_gains: [f64; N_BANDS] = std::array::from_fn(|b| {
                gain * g_emit[b] * (-0.5 * self.m_air[b] * r).exp() * inv_r
            });
            self.sources[si].update_direct_live(dir_to_src, band_gains);
            let delay = (r / self.c_sound - t_ref).max(0.0);
            self.sources[si].update_direct_delay_s(delay);
            if let Some(bank) = self.live_early.get_mut(si) {
                bank.set_direct(delay);
            }
        }
    }

    /// 冻结或恢复全部声源的 HRIR 刷新（淡出旧引擎调用，消除淡出期无效 FFT 算力开销）。
    #[inline]
    pub fn set_freeze_hrir_updates(&mut self, freeze: bool) {
        for s in &mut self.sources {
            s.set_freeze_hrir_updates(freeze);
        }
    }

    /// **严格零堆分配**同房间共享 FDN 移交（即使声源数或音轨变化，例如 2 路音箱 ↔ 4 路线阵切换，
    /// 依然无缝移交常驻共享 FDN 延迟线与扩散场卷积器，避免切音箱时双跑两套 96 线 FDN 或截断混响尾）。
    pub fn carry_over_shared_fdn_from(&mut self, prev: &mut MultiSourceEngine) -> bool {
        if self.room_id_hash != prev.room_id_hash
            || self.block != prev.block
            || (self.fs - prev.fs).abs() > 0.5
        {
            return false;
        }
        std::mem::swap(&mut self.shared_fdn, &mut prev.shared_fdn);
        self.shared_fdn.set_tail(&self.shared_tail);
        if self.shared_fdn_hp.is_some() && prev.shared_fdn_hp.is_some() {
            std::mem::swap(&mut self.shared_fdn_hp, &mut prev.shared_fdn_hp);
        }
        std::mem::swap(&mut self.diffuse_l, &mut prev.diffuse_l);
        std::mem::swap(&mut self.diffuse_r, &mut prev.diffuse_r);
        prev.set_freeze_hrir_updates(true);
        true
    }

    /// **严格零堆分配**同房间完整连续态移交（同声源数漫游：移交共享 FDN + 常驻直达卷积器 + DSP 滤波状态）。
    pub fn carry_over_continuous_state_from(&mut self, prev: &mut MultiSourceEngine) -> bool {
        if self.sources.len() != prev.sources.len() || !self.carry_over_shared_fdn_from(prev) {
            return false;
        }
        for si in 0..self.sources.len() {
            self.source_dsp[si].carry_over_state_from(&prev.source_dsp[si]);
            self.sources[si].carry_over_from(&mut prev.sources[si]);
            if let (Some(next), Some(old)) = (self.live_early.get_mut(si), prev.live_early.get(si)) {
                next.warm_from(old);
            }
        }
        true
    }

    /// **严格零堆分配**分离渲染「共享 FDN 晚场」与「全部声源直达+早反+模态」（供跨声源数/换音箱平滑热切换，
    /// 避免淡出旧引擎重复运行 96 线 FDN 与扩散场卷积）。
    pub fn render_sources_and_shared_fdn_split_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        fdn_l: &mut [f32],
        fdn_r: &mut [f32],
        src_out_l: &mut [f32],
        src_out_r: &mut [f32],
    ) {
        let n = self.block;
        assert_eq!(inputs.len(), self.sources.len(), "输入路数必须等于声源数");
        fdn_l.fill(0.0);
        fdn_r.fill(0.0);
        src_out_l.fill(0.0);
        src_out_r.fill(0.0);
        for buf in &mut self.late_src_bufs {
            buf.fill(0.0);
        }
        let use_shared_foa = self.shared_foa.is_some();
        if use_shared_foa {
            self.foa_w.fill(0.0);
            self.foa_y.fill(0.0);
            self.foa_z.fill(0.0);
            self.foa_x.fill(0.0);
        }

        for (si, x) in inputs.iter().enumerate() {
            let sig: &[f32] = if self.source_dsp[si].is_bypass() {
                x
            } else {
                self.source_dsp[si].process_f32_into(x, &mut self.dsp_buf);
                &self.dsp_buf
            };
            if use_shared_foa {
                self.live_early[si].render(sig, [&mut self.foa_w, &mut self.foa_y,
                    &mut self.foa_z, &mut self.foa_x]);
                self.src_l.fill(0.0);
                self.src_r.fill(0.0);
                self.sources[si].process_split_add_into_ext(
                    sig,
                    q,
                    Some((src_out_l, src_out_r)),
                    Some((&mut self.src_l, &mut self.src_r)),
                    Some((
                        &mut self.foa_w,
                        &mut self.foa_y,
                        &mut self.foa_z,
                        &mut self.foa_x,
                    )),
                );
                for k in 0..n {
                    src_out_l[k] += self.src_l[k];
                    src_out_r[k] += self.src_r[k];
                }
            } else {
                self.sources[si].process_into(sig, q, &mut self.src_l, &mut self.src_r);
                for k in 0..n {
                    src_out_l[k] += self.src_l[k];
                    src_out_r[k] += self.src_r[k];
                }
            }
            let g = self.source_gains[si];
            let lbuf = &mut self.late_src_bufs[si];
            for k in 0..n {
                let v = sig[k];
                lbuf[k] = if v.is_finite() { g * v as f64 } else { 0.0 };
            }
        }
        if let Some(dec) = self.shared_foa.as_mut() {
            dec.process_world_foa_add_into(
                &self.foa_w,
                &self.foa_y,
                &self.foa_z,
                &self.foa_x,
                q,
                src_out_l,
                src_out_r,
            );
        }
        self.render_shared_late_add_into(fdn_l, fdn_r);
    }

    /// **严格零堆分配**仅渲染各声源直达+早反+模态，跳过已移交给新引擎的共享 FDN（淡出旧引擎专用）。
    pub fn render_sources_only_without_fdn_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = self.block;
        assert_eq!(inputs.len(), self.sources.len(), "输入路数必须等于声源数");
        out_l.fill(0.0);
        out_r.fill(0.0);
        let use_shared_foa = self.shared_foa.is_some();
        if use_shared_foa {
            self.foa_w.fill(0.0);
            self.foa_y.fill(0.0);
            self.foa_z.fill(0.0);
            self.foa_x.fill(0.0);
        }
        for (si, x) in inputs.iter().enumerate() {
            let sig: &[f32] = if self.source_dsp[si].is_bypass() {
                x
            } else {
                self.source_dsp[si].process_f32_into(x, &mut self.dsp_buf);
                &self.dsp_buf
            };
            if use_shared_foa {
                self.live_early[si].render(sig, [&mut self.foa_w, &mut self.foa_y,
                    &mut self.foa_z, &mut self.foa_x]);
                if self.has_fem_modes {
                    self.src_l.fill(0.0);
                    self.src_r.fill(0.0);
                    self.sources[si].process_split_add_into_ext(
                        sig,
                        q,
                        Some((out_l, out_r)),
                        Some((&mut self.src_l, &mut self.src_r)),
                        None,
                    );
                    for k in 0..n {
                        out_l[k] += self.src_l[k];
                        out_r[k] += self.src_r[k];
                    }
                } else {
                    self.sources[si].process_split_add_into_ext(
                        sig,
                        q,
                        Some((out_l, out_r)),
                        None,
                        None,
                    );
                }
            } else {
                self.sources[si].process_into(sig, q, &mut self.src_l, &mut self.src_r);
                for k in 0..n {
                    out_l[k] += self.src_l[k];
                    out_r[k] += self.src_r[k];
                }
            }
        }
        if let Some(dec) = self.shared_foa.as_mut() {
            dec.process_world_foa_add_into(
                &self.foa_w,
                &self.foa_y,
                &self.foa_z,
                &self.foa_x,
                q,
                out_l,
                out_r,
            );
        }
    }

    /// **严格零堆分配**分离渲染一块（供三段式连续热切换的新引擎使用）：
    /// - `(cont_l, cont_r)`：常驻连续分量 = 直达声 + 共享 FDN 晚期混响（不参与场景淡化，恒常 1.0）；
    /// - `(early_l, early_r)`：早期镜面/散射 + 低频模态分量（在 100–120 ms 内等功率淡入）。
    pub fn render_split_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        cont_l: &mut [f32],
        cont_r: &mut [f32],
        early_l: &mut [f32],
        early_r: &mut [f32],
    ) {
        let n = self.block;
        assert_eq!(inputs.len(), self.sources.len(), "输入路数必须等于声源数");
        assert_eq!(cont_l.len(), n);
        assert_eq!(cont_r.len(), n);
        assert_eq!(early_l.len(), n);
        assert_eq!(early_r.len(), n);

        cont_l.fill(0.0);
        cont_r.fill(0.0);
        early_l.fill(0.0);
        early_r.fill(0.0);
        for buf in &mut self.late_src_bufs {
            buf.fill(0.0);
        }
        let use_shared_foa = self.shared_foa.is_some();
        if use_shared_foa {
            self.foa_w.fill(0.0);
            self.foa_y.fill(0.0);
            self.foa_z.fill(0.0);
            self.foa_x.fill(0.0);
        }

        for (si, x) in inputs.iter().enumerate() {
            assert_eq!(x.len(), n, "第 {si} 路声源输入块长必须等于 block");
            let sig: &[f32] = if self.source_dsp[si].is_bypass() {
                x
            } else {
                self.source_dsp[si].process_f32_into(x, &mut self.dsp_buf);
                &self.dsp_buf
            };
            if use_shared_foa {
                self.live_early[si].render(sig, [&mut self.foa_w, &mut self.foa_y,
                    &mut self.foa_z, &mut self.foa_x]);
                self.sources[si].process_split_add_into_ext(
                    sig,
                    q,
                    Some((cont_l, cont_r)),
                    Some((early_l, early_r)),
                    Some((
                        &mut self.foa_w,
                        &mut self.foa_y,
                        &mut self.foa_z,
                        &mut self.foa_x,
                    )),
                );
            } else {
                self.sources[si].process_split_add_into(
                    sig,
                    q,
                    Some((cont_l, cont_r)),
                    Some((early_l, early_r)),
                );
            }
            let g = self.source_gains[si];
            let lbuf = &mut self.late_src_bufs[si];
            for k in 0..n {
                let v = sig[k];
                lbuf[k] = if v.is_finite() { g * v as f64 } else { 0.0 };
            }
        }

        if let Some(dec) = self.shared_foa.as_mut() {
            dec.process_world_foa_add_into(
                &self.foa_w,
                &self.foa_y,
                &self.foa_z,
                &self.foa_x,
                q,
                early_l,
                early_r,
            );
        }
        self.render_shared_late_add_into(cont_l, cont_r);
    }

    /// **严格零堆分配**仅渲染早期反射 + 低频模态分量（供三段式连续热切换的淡出旧引擎使用，
    /// 不触碰已移交给新引擎的直达卷积器与共享 FDN）。
    pub fn render_early_modal_only_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = self.block;
        assert_eq!(inputs.len(), self.sources.len(), "输入路数必须等于声源数");
        assert_eq!(out_l.len(), n);
        assert_eq!(out_r.len(), n);

        out_l.fill(0.0);
        out_r.fill(0.0);
        let use_shared_foa = self.shared_foa.is_some();
        if use_shared_foa {
            self.foa_w.fill(0.0);
            self.foa_y.fill(0.0);
            self.foa_z.fill(0.0);
            self.foa_x.fill(0.0);
        }
        for (si, x) in inputs.iter().enumerate() {
            assert_eq!(x.len(), n, "第 {si} 路声源输入块长必须等于 block");
            let sig: &[f32] = if self.source_dsp[si].is_bypass() {
                x
            } else {
                self.source_dsp[si].process_f32_into(x, &mut self.dsp_buf);
                &self.dsp_buf
            };
            if use_shared_foa {
                self.live_early[si].render(sig, [&mut self.foa_w, &mut self.foa_y,
                    &mut self.foa_z, &mut self.foa_x]);
                self.sources[si].process_split_add_into_ext(
                    sig,
                    q,
                    None,
                    Some((out_l, out_r)),
                    Some((
                        &mut self.foa_w,
                        &mut self.foa_y,
                        &mut self.foa_z,
                        &mut self.foa_x,
                    )),
                );
            } else {
                self.sources[si].process_split_add_into(sig, q, None, Some((out_l, out_r)));
            }
        }
        if let Some(dec) = self.shared_foa.as_mut() {
            dec.process_world_foa_add_into(
                &self.foa_w,
                &self.foa_y,
                &self.foa_z,
                &self.foa_x,
                q,
                out_l,
                out_r,
            );
        }
    }

    fn render_shared_late_add_into(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = self.block;
        let n_src = self.late_src_bufs.len();
        if n_src == 1 {
            self.shared_fdn.process_mono_into(&self.late_src_bufs[0], &mut self.late_chans);
        } else if n_src > 1 {
            // 零堆分配栈数组切片：各声源经两两正交的 Walsh-Hadamard 向量非相干注入共享 FDN；
            // 当声源数超过 `MAX_FDN_SOURCES`（如 12/24 声源）时，将超出路轮转折叠至前 `MAX_FDN_SOURCES` 槽，
            // 保证所有声源均进入共享晚场且全程零堆分配。
            let max_fdn = rart_core::render::late::MAX_FDN_SOURCES;
            if n_src > max_fdn {
                for s in max_fdn..n_src {
                    let dst = s % max_fdn;
                    let (head, tail) = self.late_src_bufs.split_at_mut(s);
                    let d = &mut head[dst];
                    let src = &tail[0];
                    for k in 0..n {
                        d[k] += src[k];
                    }
                }
            }
            let empty: &[f64] = &[];
            let mut slices = [empty; rart_core::render::late::MAX_FDN_SOURCES];
            let used = n_src.min(max_fdn);
            for s in 0..used {
                slices[s] = &self.late_src_bufs[s];
            }
            self.shared_fdn.process_multisource_into(&slices[..used], n, &mut self.late_chans);
        } else {
            for c in 0..2 {
                self.late_chans[c].fill(0.0);
            }
        }
        if let Some(hp) = self.shared_fdn_hp.as_mut() {
            for c in 0..2 {
                for k in 0..n {
                    self.late_chans[c][k] = hp[c].step(self.late_chans[c][k]);
                }
            }
        }
        let coh = self.diffuse_coherence.clamp(0.0, 1.0);
        let side = (1.0 - coh * coh).max(0.0).sqrt();
        for k in 0..n {
            let l0 = self.late_chans[0][k];
            self.late_in_l[k] = l0 as f32;
            self.late_in_r[k] = (coh * l0 + side * self.late_chans[1][k]) as f32;
        }
        self.diffuse_l.process_into(&self.late_in_l, &mut self.conv_l);
        self.diffuse_r.process_into(&self.late_in_r, &mut self.conv_r);
        for k in 0..n {
            out_l[k] += self.conv_l[k];
            out_r[k] += self.conv_r[k];
        }
    }

    /// **严格零堆分配**渲染一块多声源信号（`inputs.len() == num_sources()`，每路长 `block`）。
    pub fn render_block_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let n = self.block;
        assert_eq!(inputs.len(), self.sources.len(), "输入路数必须等于声源数");
        assert_eq!(out_l.len(), n);
        assert_eq!(out_r.len(), n);

        out_l.fill(0.0);
        out_r.fill(0.0);
        for buf in &mut self.late_src_bufs {
            buf.fill(0.0);
        }
        let use_shared_foa = self.shared_foa.is_some();
        if use_shared_foa {
            self.foa_w.fill(0.0);
            self.foa_y.fill(0.0);
            self.foa_z.fill(0.0);
            self.foa_x.fill(0.0);
        }

        for (si, x) in inputs.iter().enumerate() {
            assert_eq!(x.len(), n, "第 {si} 路声源输入块长必须等于 block");
            let sig: &[f32] = if self.source_dsp[si].is_bypass() {
                x
            } else {
                self.source_dsp[si].process_f32_into(x, &mut self.dsp_buf);
                &self.dsp_buf
            };
            if use_shared_foa {
                self.live_early[si].render(sig, [&mut self.foa_w, &mut self.foa_y,
                    &mut self.foa_z, &mut self.foa_x]);
                if self.has_fem_modes {
                    self.src_l.fill(0.0);
                    self.src_r.fill(0.0);
                    self.sources[si].process_split_add_into_ext(
                        sig,
                        q,
                        Some((out_l, out_r)),
                        Some((&mut self.src_l, &mut self.src_r)),
                        None,
                    );
                    for k in 0..n {
                        out_l[k] += self.src_l[k];
                        out_r[k] += self.src_r[k];
                    }
                } else {
                    self.sources[si].process_split_add_into_ext(
                        sig,
                        q,
                        Some((out_l, out_r)),
                        None,
                        None,
                    );
                }
            } else {
                self.sources[si].process_into(sig, q, &mut self.src_l, &mut self.src_r);
                for k in 0..n {
                    out_l[k] += self.src_l[k];
                    out_r[k] += self.src_r[k];
                }
            }
            let g = self.source_gains[si];
            let lbuf = &mut self.late_src_bufs[si];
            for k in 0..n {
                let v = sig[k];
                lbuf[k] = if v.is_finite() { g * v as f64 } else { 0.0 };
            }
        }

        if let Some(dec) = self.shared_foa.as_mut() {
            dec.process_world_foa_add_into(
                &self.foa_w,
                &self.foa_y,
                &self.foa_z,
                &self.foa_x,
                q,
                out_l,
                out_r,
            );
        }
        self.render_shared_late_add_into(out_l, out_r);
    }

    pub fn render_block(&mut self, inputs: &[&[f32]], q: Quat) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0f32; self.block];
        let mut r = vec![0.0f32; self.block];
        self.render_block_into(inputs, q, &mut l, &mut r);
        (l, r)
    }
}

// ⛔⛔ `[S0-D 删除，2026-12-14]` 这里曾是 `modal_params_from_poles`（约 35 行）。
//
// 它把 **MoD-ART 能量包络极点** 映射成 **FEM 声压谐振器参数**，三处都错：
//
// 1. **物理范畴**：能量包络衰减律（`E(z)=ΣR_m/(1−λ_m z⁻¹)`）≠ 声压驻波本征频率；
// 2. **衰减率差 2 倍**：`σ=−13.8155/t60` 作用于**振幅** ⇒ 能量 T60 减半；
// 3. **频率是猜的**：`Mode` 里没有极点相位（`arpack.rs:202` 默认 `RealPositive`
//    ⇒ `Im(λ)≡0`），所以原来拿**带中心**当谐振频率 ⇒ 5 带产物下整体低一个倍频程。
//
// 它曾是"与 RAC 对比时低频倾斜看起来对了"的原因：`ModalPath::process` 乘了 `×jω`
// （+6 dB/oct 微分器），碰巧补上了缺失的倾斜 —— 偶然现象掩盖了模型错配。
//
// **恢复条件**：`.sabundle` 增加独立 `fem_modes` 段（真 FEM 特征模态），
// 且与 MoD-ART 的极点严格分开。在此之前 `EngineConfig.modal` 恒为 `None`。
//
// 保留这段注释而不是直接删干净，是因为"删了但没记录"会让下一个人重新写一遍同样的代码。

fn tap_from_early(t: &EarlyTap, amp: [f64; 6], dst: [f64; 3], direct_delay_s: f64) -> Tap {
    // ⚠️ `EarlyTap::direction` 是「反射点 → 听点」（声波**传播**方向），
    // 而 `Tap::direction` 要的是「听点 → 镜像源」（HRTF 查询方向）⇒ **取反**。
    // 弄反的后果：左右声像镜像（听上去"反了但说不出哪不对"），而且不会报错。
    // ⚠️ 直达声已对齐到 `delay_s = 0.0`（扣除了 `direct_delay_s = r/c`），
    // 一阶反射必须扣除同一个 `direct_delay_s`，使 ITDG 严格等于 `(d₁ + d₂ − r) / c`。
    let d = unit(sub(t.point, dst));
    let rel_delay_s = (t.delay - direct_delay_s).max(0.0);
    Tap::pressure_dir(rel_delay_s, (t.d1 + t.d2).max(1e-6), amp, d, format!("early:{}", t.material))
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

/// 产物自报的带中心 —— **只许用于报告/校验，绝不许当作槽位语义**。
///
/// ⛔ `[`PLAN22_4` 的 I1]` 这个函数**不能**产出"槽位中心"：它会把任意带数的产物
/// 前 N 格覆写到 6 格上（5 带 ⇒ `[250,500,1000,2000,4000,4000]`），从而让
/// `align_to_octave_slots` 静默错配。槽位语义一律用
/// [`rart_core::room::absorption::OCTAVE_CENTERS_HZ`]。
///
/// 保留它是因为 `Diag` 需要如实报告"产物到底声明了哪些带中心"（便于发现 5 带产物）。
pub fn reported_band_centers(b: &Bundle) -> Vec<f64> {
    b.materials.band_centers_hz.clone()
}

/// **按标准 6 带槽位对齐** 材质吸声 / 散射，返回 `(alpha, scatter, warnings)`。
///
/// # 契约（这是 `PLAN22_4` 的 I1 的修法本体）
///
/// * 槽位中心**永远**是 [`rart_core::room::absorption::OCTAVE_CENTERS_HZ`]，
///   **与产物声明的带数无关**。产物里的 `band_centers_hz` 只进报告。
/// * 某个槽位没有源数据 ⇒ 用**该材质自身的均值**填充（不是 0！`0` = 全反射，最坏），
///   并在 `warnings` 里写一条**能定位到材质与槽位**的记录。
///
/// ⚠️ 旧实现用 `band_centers(bundle)` 当槽位中心，5 带产物会得到
/// `[250,500,1000,2000,4000,4000]`：槽位 0 拿到 250 Hz 的 α、2 kHz 消失，
/// 且 `missing` 为空 ⇒ **零告警**。这条 bug 让 `S0-D` 在生产路径上被完全架空。
pub fn align_bands(b: &Bundle) -> (Vec<[f64; N_BANDS]>, Vec<[f64; N_BANDS]>, Vec<String>) {
    let slot_centers = rart_core::room::absorption::OCTAVE_CENTERS_HZ;
    let src_centers: Vec<f64> = b.materials.band_centers_hz.clone();
    let names: Vec<String> = b.materials.materials.keys().cloned().collect();
    let mut warnings = Vec::new();
    let alpha: Vec<[f64; N_BANDS]> = names.iter().map(|n| {
        let m = &b.materials.materials[n];
        let mean = if m.absorption.is_empty() { 0.0 } else {
            m.absorption.iter().sum::<f64>() / m.absorption.len() as f64
        };
        let (row, _hit, missing) = rart_core::room::absorption::align_to_octave_slots(
            &src_centers, &m.absorption, &slot_centers, mean.clamp(0.0, 1.0));
        if !missing.is_empty() {
            warnings.push(format!(
                "材质 {n}：{} 个槽位无源数据（{:?}）⇒ 用该材质均值 {:.3} 填充（源 {} 带 {:?}）",
                missing.len(), missing, mean, src_centers.len(), src_centers));
        }
        row.map(|v| v.clamp(0.0, 1.0))
    }).collect();
    let scatter: Vec<[f64; N_BANDS]> = names.iter().map(|n| {
        let m = &b.materials.materials[n];
        let (row, _, _) = rart_core::room::absorption::align_to_octave_slots(
            &src_centers, &m.scattering, &slot_centers, 0.0);
        row.map(|v| v.clamp(0.0, 1.0))
    }).collect();
    (alpha, scatter, warnings)
}

/// 将给定频率（Hz）映射到 [`rart_core::room::absorption::OCTAVE_CENTERS_HZ`] 的槽位下标。
/// 与 `align_to_octave_slots` 使用同一半倍频程（`log2` 距离 `≤ 0.5`）判据。
fn octave_slot_for_hz(fc_hz: f64) -> Option<usize> {
    if !fc_hz.is_finite() || fc_hz <= 0.0 { return None }
    let slots = rart_core::room::absorption::OCTAVE_CENTERS_HZ;
    let mut best: Option<(usize, f64)> = None;
    for (i, &fs) in slots.iter().enumerate() {
        let d = (fs / fc_hz).log2().abs();
        if best.map_or(true, |(_, bd)| d < bd) { best = Some((i, d)) }
    }
    match best {
        Some((i, d)) if d <= 0.5 => Some(i),
        _ => None,
    }
}

/// **按标准 6 带槽位对齐** 产物的晚期尾 T60（`band_summary` 优先，缺失时退回 `poles.modes`）。
///
/// 返回 `(t60[6], 各槽位口径标签, 是否全带可验收)`；无源数据的槽位填 `f64::NAN`
/// （下游 `LateTail::build` 会对该槽位退回 Sabine，不会错位拿相邻频段的 T60）。
pub fn align_band_t60(
    b: &Bundle,
    convention: rart_core::Convention,
) -> ([f64; N_BANDS], Vec<&'static str>, bool) {
    if !b.poles.band_summary.is_empty() {
        let mut t = [f64::NAN; N_BANDS];
        let mut methods = vec!["fallback-sabine"; N_BANDS];
        let mut slot_ok = [false; N_BANDS];
        let mut best_dist = [f64::INFINITY; N_BANDS];
        let slots = rart_core::room::absorption::OCTAVE_CENTERS_HZ;

        for s in &b.poles.band_summary {
            let Some(slot) = octave_slot_for_hz(s.band_hz) else { continue };
            let dist = (slots[slot] / s.band_hz).log2().abs();
            if dist < best_dist[slot] {
                best_dist[slot] = dist;
                if s.record_short {
                    // H6 闸：记录不足时不得将不可信的 t30_s 喂给晚期混响；
                    // 若 t20 有限则降级用 t20，否则留 NaN 退回 Sabine。
                    t[slot] = s.t20_s.filter(|v| v.is_finite() && *v > 0.0).unwrap_or(f64::NAN);
                    methods[slot] = if t[slot].is_finite() { "EDC-t20-short" } else { "fallback-sabine" };
                    slot_ok[slot] = false;
                } else {
                    t[slot] = s.t30_s.unwrap_or(f64::NAN);
                    methods[slot] = if s.method == "edc" { "EDC" } else { "slowest-pole" };
                    slot_ok[slot] = s.method == "edc" && s.t30_s.is_some();
                }
            }
        }
        let ok = slot_ok.iter().all(|&v| v);
        (t, methods, ok)
    } else {
        let src_centers = &b.materials.band_centers_hz;
        let pairs: Vec<(usize, f64)> = b.poles.modes.iter().filter_map(|m| {
            let raw_idx = (m.band as usize).checked_sub(1)?;
            let slot = if let Some(&fc) = src_centers.get(raw_idx) {
                octave_slot_for_hz(fc)?
            } else if raw_idx < N_BANDS {
                raw_idx
            } else {
                return None;
            };
            Some((slot, m.t60))
        }).collect();
        let summary = rart_core::late::band_t60_summary(&pairs, convention.t60_summary(), None);
        (
            std::array::from_fn(|i| summary[i].t60),
            summary.iter().map(|s| s.method.name()).collect(),
            summary.iter().all(|s| s.acceptable()),
        )
    }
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

#[cfg(test)]
mod cache_tests {
    use std::collections::BTreeMap;

    use rart_core::bundle::{
        Bundle, Geometry, Manifest, Material, Materials, Poles, Topology, FORMAT_VERSION,
    };

    use super::*;

    fn box_bundle_for_cache() -> Bundle {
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
                generator: "cache_tests".into(),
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

    #[test]
    fn side_cache_retains_64_positions_without_eviction() {
        let cache = RoomAcousticsCache::new(&box_bundle_for_cache()).unwrap();
        let opts = EarlyOpts::default();
        let dst = [2.0, 1.5, 1.2];
        // Insert 64 distinct source positions (would evict 32 under the old 32-entry cap)
        for i in 0..64usize {
            let pos = [0.5 + (i as f64) * 0.04, 1.5, 1.2];
            let _ = cache.first_order_cached(pos, dst, &opts);
        }
        assert_eq!(cache.side_cache_stats(), (0, 64));
        // Revisiting all 64 positions must be 100% cache hits
        for i in 0..64usize {
            let pos = [0.5 + (i as f64) * 0.04, 1.5, 1.2];
            let _ = cache.first_order_cached(pos, dst, &opts);
        }
        assert_eq!(cache.side_cache_stats(), (64, 64));
    }
}
