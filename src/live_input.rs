//! 零堆分配、无锁多声道实时音频捕获环与 PI 漂移补偿重采样器（ASRC）。
//!
//! # 架构职责（Phase 1A）
//! 1. **无锁 SPSC 多声道交错环形缓冲（[`LiveInputProducer`] / [`LiveInputConsumer`]）**：
//!    支持 `1..=MAX_LIVE_SOURCES`（24 路）实时输入，默认容量 `4096` 帧；生产者（`cpal` 输入回调）
//!    与消费者（[`crate::realtime::RealtimeCallback`] 输出回调）两侧严格零堆分配、零互斥锁。
//! 2. **PI 水位反馈分数重采样（ASRC）**：
//!    内置 16 抽头 Blackman 窗控多相 Sinc 插值器（256 相位查表，自动抗混叠截止）与临界阻尼 PI 锁相环，
//!    动态调节步长 `step = base_ratio * (1 + clamp(kp * err + ki * int_err, -0.005, 0.005))`，
//!    平滑吸收任意 `fs_in → fs_out` 采样率差异以及 `±200 ppm` 以上双晶振异步漂移，稳态零 xrun。
//! 3. **无锁热插拔通道（[`LiveInputSwapTx`] / [`LiveInputSwapRx`]）**：
//!    采用与 `EngineSwapTx/Rx` 同源的双槽 `AtomicPtr` + 后台垃圾回收机制，允许运行中会话无中断
//!    启停或切换输入设备，音频输出回调不触发任何 `alloc` 或 `dealloc`。

use std::cell::UnsafeCell;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use crate::realtime::MAX_LIVE_SOURCES;

/// 默认 SPSC 环形缓冲容量（帧数，必须为 2 的幂；48 kHz 下约 85.3 ms）。
pub const LIVE_INPUT_CAPACITY_FRAMES: usize = 4096;

/// 默认 ASRC 目标水位（帧数；48 kHz 下 1024 帧 ≈ 21.3 ms，兼具低延迟与抗宿主抖动余量）。
pub const LIVE_INPUT_DEFAULT_TARGET_FILL: usize = 1024;

const ASRC_TAPS: usize = 16;
const ASRC_HALF: usize = ASRC_TAPS / 2;
const ASRC_PHASES: usize = 256;
const ASRC_MAX_ADJ: f64 = 0.005; // ±5000 ppm

/// 跨线程无锁实时输入遥测（生产者/消费者仅写原子量，GUI/CLI 任意线程零锁读取）。
#[derive(Debug)]
pub struct LiveInputStats {
    pub active: AtomicBool,
    pub input_channels: AtomicU32,
    pub input_fs_hz: AtomicU32,
    /// 当前环形缓冲填充水位（千分比 `0..=1000`）。
    pub fill_permille: AtomicU32,
    /// 当前 PI-ASRC 晶振漂移补偿量（ppm，正值表示输入时钟快于输出时钟）。
    pub asrc_drift_ppm: AtomicI32,
    /// 输出回调拉流欠载次数（primed 后环空事件计数）。
    pub underruns: AtomicU64,
    /// 输入回调写入溢出次数（环满丢帧事件计数）。
    pub overruns: AtomicU64,
    /// 各输入通道瞬时/缓释峰值幅度（`f32::to_bits()`）。
    pub channel_peak_bits: [AtomicU32; MAX_LIVE_SOURCES],
}

impl Default for LiveInputStats {
    fn default() -> Self {
        Self {
            active: AtomicBool::new(false),
            input_channels: AtomicU32::new(0),
            input_fs_hz: AtomicU32::new(0),
            fill_permille: AtomicU32::new(0),
            asrc_drift_ppm: AtomicI32::new(0),
            underruns: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
            channel_peak_bits: std::array::from_fn(|_| AtomicU32::new(0)),
        }
    }
}

impl LiveInputStats {
    pub fn new(channels: usize, input_fs_hz: u32) -> Arc<Self> {
        let s = Self::default();
        s.active.store(true, Ordering::Release);
        s.input_channels.store(channels as u32, Ordering::Release);
        s.input_fs_hz.store(input_fs_hz, Ordering::Release);
        Arc::new(s)
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    #[inline]
    pub fn fill_ratio(&self) -> f32 {
        self.fill_permille.load(Ordering::Relaxed) as f32 * 0.001
    }

    /// 读取指定输入通道当前线性峰值幅度（`0.0..`）。
    #[inline]
    pub fn channel_peak(&self, ch: usize) -> f32 {
        if ch >= MAX_LIVE_SOURCES {
            return 0.0;
        }
        let v = f32::from_bits(self.channel_peak_bits[ch].load(Ordering::Relaxed));
        if v.is_finite() && v >= 0.0 {
            v
        } else {
            0.0
        }
    }

    /// 读取指定输入通道当前峰值电平（dBFS，静音下限 `-120.0 dBFS`）。
    #[inline]
    pub fn channel_peak_dbfs(&self, ch: usize) -> f32 {
        let p = self.channel_peak(ch);
        if p <= 1e-6 {
            -120.0
        } else {
            20.0 * p.log10()
        }
    }

    /// 对所有通道峰值施加一次指数衰减（`factor ∈ [0.0, 1.0]`，供外部表头主动衰减调用）。
    pub fn decay_channel_peaks(&self, factor: f32) {
        let f = if factor.is_finite() {
            factor.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for slot in &self.channel_peak_bits {
            let cur = f32::from_bits(slot.load(Ordering::Relaxed));
            let next = if cur.is_finite() && cur > 1e-7 {
                cur * f
            } else {
                0.0
            };
            slot.store(next.to_bits(), Ordering::Relaxed);
        }
    }

    /// 清零全部通道峰值表头。
    pub fn reset_channel_peaks(&self) {
        for slot in &self.channel_peak_bits {
            slot.store(0, Ordering::Relaxed);
        }
    }
}

/// 无锁 SPSC 多声道交错环形缓冲底层共享区。
///
/// 安全性不变量：
/// - 仅唯一 [`LiveInputProducer`] 写 `buf[write_frame % cap]` 并递增 `write_frame`（`Release`）；
/// - 仅唯一 [`LiveInputConsumer`] 读 `buf[read_frame % cap]` 并递增 `read_frame`（`Release`）；
/// - 读写帧索引严格满足 `0 <= write_frame - read_frame <= capacity_frames`，绝不重叠访问同一单元。
struct RingInner {
    buf: Box<[UnsafeCell<f32>]>,
    capacity_frames: usize,
    mask: usize,
    channels: usize,
    write_frame: AtomicU64,
    read_frame: AtomicU64,
    stats: Arc<LiveInputStats>,
}

// 安全性见上方 SPSC 单生产者单消费者互斥槽位不变量。
unsafe impl Sync for RingInner {}

impl RingInner {
    fn new(channels: usize, capacity_frames: usize, input_fs_hz: u32) -> Arc<Self> {
        let total = capacity_frames * channels;
        let mut v = Vec::with_capacity(total);
        for _ in 0..total {
            v.push(UnsafeCell::new(0.0f32));
        }
        Arc::new(Self {
            buf: v.into_boxed_slice(),
            capacity_frames,
            mask: capacity_frames - 1,
            channels,
            write_frame: AtomicU64::new(0),
            read_frame: AtomicU64::new(0),
            stats: LiveInputStats::new(channels, input_fs_hz),
        })
    }

    #[inline]
    fn available_frames(&self) -> usize {
        let w = self.write_frame.load(Ordering::Acquire);
        let r = self.read_frame.load(Ordering::Acquire);
        w.saturating_sub(r) as usize
    }
}

/// 多声道实时捕获生产者句柄（输入音频回调线程独占，全程零分配、零锁）。
pub struct LiveInputProducer {
    inner: Arc<RingInner>,
}

unsafe impl Send for LiveInputProducer {}

impl LiveInputProducer {
    #[inline]
    pub fn channels(&self) -> usize {
        self.inner.channels
    }

    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.inner.capacity_frames
    }

    #[inline]
    pub fn stats(&self) -> &Arc<LiveInputStats> {
        &self.inner.stats
    }

    #[inline]
    pub fn available_frames(&self) -> usize {
        self.inner.available_frames()
    }

    /// 将一帧交错 `f32` 输入块推入无锁 SPSC 环（返回实际写入帧数；全程零分配、零锁）。
    #[inline]
    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> usize {
        self.push_interleaved_converted(interleaved, |v| v)
    }

    /// 泛型转换并写入交错多声道输入帧（支持 `f32 / i16 / u16 / i32` 直接零拷贝、零临时缓冲写入）。
    #[inline]
    pub fn push_interleaved_converted<T: Copy>(
        &mut self,
        interleaved: &[T],
        to_f32: impl Fn(T) -> f32,
    ) -> usize {
        let ch = self.inner.channels;
        if ch == 0 || interleaved.len() < ch {
            return 0;
        }
        let n_in = interleaved.len() / ch;
        let w = self.inner.write_frame.load(Ordering::Relaxed);
        let r = self.inner.read_frame.load(Ordering::Acquire);
        let used = w.saturating_sub(r) as usize;
        let free = self.inner.capacity_frames.saturating_sub(used);

        let to_write = if n_in > free {
            self.inner.stats.overruns.fetch_add(1, Ordering::Relaxed);
            free
        } else {
            n_in
        };

        let mask = self.inner.mask;
        let mut peaks = [0.0f32; MAX_LIVE_SOURCES];
        for f in 0..to_write {
            let slot = ((w as usize).wrapping_add(f)) & mask;
            let dst_base = slot * ch;
            let src_base = f * ch;
            for c in 0..ch {
                let s = to_f32(interleaved[src_base + c]);
                let val = if s.is_finite() { s } else { 0.0 };
                let ax = val.abs();
                if ax > peaks[c] {
                    peaks[c] = ax;
                }
                unsafe {
                    *self.inner.buf[dst_base + c].get() = val;
                }
            }
        }

        if to_write > 0 {
            self.inner
                .write_frame
                .store(w.wrapping_add(to_write as u64), Ordering::Release);
            for (c, &p) in peaks.iter().enumerate().take(ch) {
                if p > 0.0 {
                    self.inner.stats.channel_peak_bits[c].fetch_max(p.to_bits(), Ordering::Relaxed);
                }
            }
        }
        let new_used = used.saturating_add(to_write);
        let permille = ((new_used * 1000) / self.inner.capacity_frames).min(1000) as u32;
        self.inner
            .stats
            .fill_permille
            .store(permille, Ordering::Relaxed);
        to_write
    }
}

/// 构建 16 抽头 Blackman 窗控多相 Sinc 查找表（`257 × 16`，构造期一次性分配）。
fn build_sinc_lut(fs_in: f64, fs_out: f64) -> Vec<[f32; ASRC_TAPS]> {
    // 降采样时自动收紧低通截止防混叠；等率/升采样时留 0.92 过渡带抑制 20 kHz 以上镜像
    let cutoff = 0.92 * (fs_out / fs_in).min(1.0);
    let mut lut = vec![[0.0f32; ASRC_TAPS]; ASRC_PHASES + 1];
    let half = ASRC_HALF as f64;
    for (p, row) in lut.iter_mut().enumerate() {
        let mu = p as f64 / ASRC_PHASES as f64; // [0.0, 1.0]
        let mut sum = 0.0f64;
        let mut tmp = [0.0f64; ASRC_TAPS];
        for k in 0..ASRC_TAPS {
            // 历史环最新样本为 k=0，较早样本为 k=1..15；
            // 评估点 t = n - half + mu 距样本 (n - k) 的偏移 x = k - half + mu。
            let x = (k as f64) - half + mu;
            let sinc = if x.abs() < 1e-9 {
                cutoff
            } else {
                let arg = std::f64::consts::PI * cutoff * x;
                arg.sin() / (std::f64::consts::PI * x)
            };
            let wn = (x + half) / (ASRC_TAPS as f64);
            let win = if wn <= 0.0 || wn >= 1.0 {
                0.0
            } else {
                0.42 - 0.5 * (2.0 * std::f64::consts::PI * wn).cos()
                    + 0.08 * (4.0 * std::f64::consts::PI * wn).cos()
            };
            let w = sinc * win;
            tmp[k] = w;
            sum += w;
        }
        let inv = if sum.abs() > 1e-12 { 1.0 / sum } else { 1.0 };
        for k in 0..ASRC_TAPS {
            row[k] = (tmp[k] * inv) as f32;
        }
    }
    lut
}

/// 多声道实时捕获消费者 + PI-ASRC（音频输出回调线程独占，全程零分配、零锁）。
pub struct LiveInputConsumer {
    inner: Arc<RingInner>,
    fs_in: f64,
    fs_out: f64,
    base_ratio: f64,
    target_fill_frames: usize,
    primed: bool,
    frac: f64,
    err_lpf: f64,
    int_err: f64,
    last_adj: f64,
    drift_ppm_lpf: f64,
    /// 各输入通道 16 抽头循环历史缓冲（构造期一次性预分配）。
    history: Vec<[f32; ASRC_TAPS]>,
    hist_pos: usize,
    lut: Vec<[f32; ASRC_TAPS]>,
}

unsafe impl Send for LiveInputConsumer {}

impl LiveInputConsumer {
    #[inline]
    pub fn channels(&self) -> usize {
        self.inner.channels
    }

    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.inner.capacity_frames
    }

    #[inline]
    pub fn target_fill_frames(&self) -> usize {
        self.target_fill_frames
    }

    /// 运行期调整 ASRC 目标水位（帧数，自动钳位至 `[64, capacity_frames - 64]`）。
    pub fn set_target_fill_frames(&mut self, target_frames: usize) {
        let hi = self.inner.capacity_frames.saturating_sub(64).max(64);
        self.target_fill_frames = target_frames.clamp(64, hi);
    }

    #[inline]
    pub fn fs_in(&self) -> f64 {
        self.fs_in
    }

    #[inline]
    pub fn fs_out(&self) -> f64 {
        self.fs_out
    }

    #[inline]
    pub fn stats(&self) -> &Arc<LiveInputStats> {
        &self.inner.stats
    }

    #[inline]
    pub fn available_frames(&self) -> usize {
        self.inner.available_frames()
    }

    #[inline]
    pub fn is_primed(&self) -> bool {
        self.primed
    }

    /// 从 SPSC 环弹出 1 帧并写入各通道循环历史；若环空返回 `false`（欠载）。
    #[inline]
    fn pop_one_frame_into_history(&mut self) -> bool {
        let r = self.inner.read_frame.load(Ordering::Relaxed);
        let w = self.inner.write_frame.load(Ordering::Acquire);
        if w <= r {
            return false;
        }
        let ch = self.inner.channels;
        let slot = (r as usize) & self.inner.mask;
        let base = slot * ch;
        let hp = self.hist_pos;
        for c in 0..ch {
            let s = unsafe { *self.inner.buf[base + c].get() };
            self.history[c][hp] = s;
        }
        self.hist_pos = (hp + 1) & (ASRC_TAPS - 1);
        self.inner
            .read_frame
            .store(r.wrapping_add(1), Ordering::Release);
        true
    }

    /// 按 PI 反馈控制的分数步长拉取 `block_len` 帧并解交错写入 `out_channels[0..channels][0..block_len]`。
    ///
    /// - **严格零堆分配、零锁**；
    /// - 尚未达到启动水位（priming）时填零并返回 `false`（不计入欠载）；
    /// - 稳态后平滑跟踪 `fs_in / fs_out` 及 `±200 ppm` 以上时钟漂移，返回 `true`。
    pub fn pull_block_deinterleaved(
        &mut self,
        out_channels: &mut [Vec<f32>],
        block_len: usize,
    ) -> bool {
        let ch = self.inner.channels;
        let out_n = out_channels.len().min(ch);
        let avail_start = self.inner.available_frames();
        let permille = ((avail_start * 1000) / self.inner.capacity_frames).min(1000) as u32;
        self.inner
            .stats
            .fill_permille
            .store(permille, Ordering::Relaxed);

        if !self.primed {
            let need = self.target_fill_frames.max(ASRC_TAPS);
            if avail_start < need {
                for buf in out_channels.iter_mut().take(out_n) {
                    let n = block_len.min(buf.len());
                    buf[..n].fill(0.0);
                }
                return false;
            }
            // 预填半窗历史（ASRC_HALF 帧）建立平滑初始插值状态
            for _ in 0..ASRC_HALF {
                let _ = self.pop_one_frame_into_history();
            }
            self.frac = 0.0;
            self.err_lpf = 0.0;
            self.int_err = 0.0;
            self.last_adj = 0.0;
            self.drift_ppm_lpf = 0.0;
            self.primed = true;
        }

        // ── 临界阻尼 PI 水位控制器（1.0 s 一阶低通滤除生产者/消费者分块拍频，避免 FM 抖动）──
        let avail = self.inner.available_frames();
        let dt_s = (block_len as f64 / self.fs_out.max(1.0)).max(1e-5);
        let target = self.target_fill_frames.max(1) as f64;
        let raw_err = (avail as f64 - target) / target;
        let alpha_err = 1.0 - (-dt_s / 1.0).exp();
        self.err_lpf += alpha_err * (raw_err - self.err_lpf);

        // 归一化植物增益 G = fs_in / target，闭环自然频率 ω_n = 0.15 rad/s、阻尼比 ζ = 0.95（快速收敛、低抖动、无超调）
        let g_plant = (self.fs_in / target).max(1.0);
        let wn = 0.15f64;
        let zeta = 0.95f64;
        let kp = (2.0 * zeta * wn) / g_plant;
        let ki = (wn * wn) / g_plant;
        let max_int = ASRC_MAX_ADJ / ki.max(1e-9);
        self.int_err = (self.int_err + self.err_lpf * dt_s).clamp(-max_int, max_int);
        let adj = (kp * self.err_lpf + ki * self.int_err).clamp(-ASRC_MAX_ADJ, ASRC_MAX_ADJ);
        self.last_adj = adj;
        let step = self.base_ratio * (1.0 + adj);

        // 平滑遥测漂移估计（2 s EMA 消除分块量化锯齿，保留实时收敛可见性）
        let alpha_ppm = 1.0 - (-dt_s / 2.0).exp();
        self.drift_ppm_lpf += alpha_ppm * (adj * 1_000_000.0 - self.drift_ppm_lpf);
        self.inner
            .stats
            .asrc_drift_ppm
            .store(self.drift_ppm_lpf.round() as i32, Ordering::Relaxed);

        let mut had_underrun = false;
        let mut block_peaks = [0.0f32; MAX_LIVE_SOURCES];

        for k in 0..block_len {
            while self.frac >= 1.0 {
                if !self.pop_one_frame_into_history() {
                    had_underrun = true;
                    // 环空时保持最后历史值避免硬清零爆音，并停止继续推进消费
                    self.frac = 0.0;
                    break;
                }
                self.frac -= 1.0;
            }

            let f_idx = self.frac * (ASRC_PHASES as f64);
            let p0 = (f_idx as usize).min(ASRC_PHASES - 1);
            let t = (f_idx - p0 as f64) as f32;
            let w0 = &self.lut[p0];
            let w1 = &self.lut[p0 + 1];
            let newest = (self.hist_pos + ASRC_TAPS - 1) & (ASRC_TAPS - 1);
            // 预计算本样本 16 个权重与展开历史索引，供全部输入通道复用（12–24 通道提速 >3×）
            let mut weights = [0.0f32; ASRC_TAPS];
            for tap in 0..ASRC_TAPS {
                let idx = (newest + ASRC_TAPS - tap) & (ASRC_TAPS - 1);
                weights[idx] = w0[tap] + (w1[tap] - w0[tap]) * t;
            }

            for c in 0..out_n {
                let dst = &mut out_channels[c];
                if k < dst.len() {
                    let hist = &self.history[c];
                    let mut acc = 0.0f32;
                    for idx in 0..ASRC_TAPS {
                        acc += hist[idx] * weights[idx];
                    }
                    dst[k] = acc;
                    let ax = acc.abs();
                    if ax > block_peaks[c] {
                        block_peaks[c] = ax;
                    }
                }
            }
            self.frac += step;
        }

        if had_underrun {
            self.inner.stats.underruns.fetch_add(1, Ordering::Relaxed);
        }

        // 平滑释放各通道峰值表头（~150 ms 时间常数）
        let decay = (-dt_s as f32 / 0.15).exp();
        for (c, &bp) in block_peaks.iter().enumerate().take(out_n) {
            let cur = f32::from_bits(
                self.inner.stats.channel_peak_bits[c].load(Ordering::Relaxed),
            );
            let cur_clean = if cur.is_finite() && cur >= 0.0 {
                cur
            } else {
                0.0
            };
            let next = (cur_clean * decay).max(bp);
            self.inner.stats.channel_peak_bits[c].store(next.to_bits(), Ordering::Relaxed);
        }

        let avail_end = self.inner.available_frames();
        let end_permille = ((avail_end * 1000) / self.inner.capacity_frames).min(1000) as u32;
        self.inner
            .stats
            .fill_permille
            .store(end_permille, Ordering::Relaxed);

        true
    }
}

/// 构造默认容量（4096 帧、目标水位 1024 帧）的无锁多声道实时输入通道。
pub fn live_input_channel(
    channels: usize,
    fs_in: f64,
    fs_out: f64,
) -> Result<(LiveInputProducer, LiveInputConsumer), String> {
    live_input_channel_with_capacity(
        channels,
        fs_in,
        fs_out,
        LIVE_INPUT_CAPACITY_FRAMES,
        LIVE_INPUT_DEFAULT_TARGET_FILL,
    )
}

/// 构造自定义容量与目标水位的无锁多声道实时输入通道。
pub fn live_input_channel_with_capacity(
    channels: usize,
    fs_in: f64,
    fs_out: f64,
    capacity_frames: usize,
    target_fill_frames: usize,
) -> Result<(LiveInputProducer, LiveInputConsumer), String> {
    if channels == 0 || channels > MAX_LIVE_SOURCES {
        return Err(format!(
            "实时输入通道数 {channels} 超出范围 [1, {MAX_LIVE_SOURCES}]"
        ));
    }
    if !fs_in.is_finite() || fs_in <= 0.0 || !fs_out.is_finite() || fs_out <= 0.0 {
        return Err(format!(
            "非法实时输入采样率 fs_in={fs_in}, fs_out={fs_out}"
        ));
    }
    let cap = capacity_frames.max(256).next_power_of_two();
    let target = target_fill_frames.clamp(64, cap.saturating_sub(64));
    let inner = RingInner::new(channels, cap, fs_in.round() as u32);
    let lut = build_sinc_lut(fs_in, fs_out);
    let producer = LiveInputProducer {
        inner: Arc::clone(&inner),
    };
    let consumer = LiveInputConsumer {
        inner,
        fs_in,
        fs_out,
        base_ratio: fs_in / fs_out,
        target_fill_frames: target,
        primed: false,
        frac: 0.0,
        err_lpf: 0.0,
        int_err: 0.0,
        last_adj: 0.0,
        drift_ppm_lpf: 0.0,
        history: vec![[0.0f32; ASRC_TAPS]; channels],
        hist_pos: 0,
        lut,
    };
    Ok((producer, consumer))
}

struct LiveInputSwapInner {
    incoming: AtomicPtr<Option<LiveInputConsumer>>,
    garbage: AtomicPtr<Option<LiveInputConsumer>>,
}

impl Drop for LiveInputSwapInner {
    fn drop(&mut self) {
        let p_in = *self.incoming.get_mut();
        if !p_in.is_null() {
            unsafe { drop(Box::from_raw(p_in)) };
        }
        let p_gb = *self.garbage.get_mut();
        if !p_gb.is_null() {
            unsafe { drop(Box::from_raw(p_gb)) };
        }
    }
}

/// 非音频线程侧热插拔句柄（挂接/切换/卸载实时输入消费者并回收旧对象）。
pub struct LiveInputSwapTx {
    inner: Arc<LiveInputSwapInner>,
}

/// 音频输出回调线程独占热插拔接收端（全程零分配、零释放、零锁）。
pub struct LiveInputSwapRx {
    inner: Arc<LiveInputSwapInner>,
}

/// 构造无锁双槽实时输入热插拔通道。
pub fn live_input_swap_channel() -> (LiveInputSwapTx, LiveInputSwapRx) {
    let inner = Arc::new(LiveInputSwapInner {
        incoming: AtomicPtr::new(null_mut()),
        garbage: AtomicPtr::new(null_mut()),
    });
    (
        LiveInputSwapTx {
            inner: Arc::clone(&inner),
        },
        LiveInputSwapRx { inner },
    )
}

impl LiveInputSwapTx {
    /// 挂接或热切换至新的实时输入消费者（若旧对象未取走，在调用者线程安全释放）。
    pub fn attach(&self, consumer: LiveInputConsumer) {
        self.reclaim_garbage();
        let ptr = Box::into_raw(Box::new(Some(consumer)));
        let stale = self.inner.incoming.swap(ptr, Ordering::AcqRel);
        if !stale.is_null() {
            unsafe { drop(Box::from_raw(stale)) };
        }
    }

    /// 通知音频回调卸载当前实时输入消费者并归还至垃圾槽释放。
    pub fn detach(&self) {
        self.reclaim_garbage();
        let ptr = Box::into_raw(Box::new(None));
        let stale = self.inner.incoming.swap(ptr, Ordering::AcqRel);
        if !stale.is_null() {
            unsafe { drop(Box::from_raw(stale)) };
        }
    }

    /// 在非音频线程回收音频回调归还的旧实时输入消费者。
    pub fn reclaim_garbage(&self) -> bool {
        let ptr = self.inner.garbage.swap(null_mut(), Ordering::AcqRel);
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr)) };
            true
        } else {
            false
        }
    }
}

impl LiveInputSwapRx {
    /// 在音频回调中零分配、零释放地原地交换 `slot` 与新挂接/卸载指令。
    #[inline]
    pub fn poll_swap(&self, slot: &mut Option<LiveInputConsumer>) -> bool {
        if !self.inner.garbage.load(Ordering::Acquire).is_null() {
            return false;
        }
        let ptr = self.inner.incoming.swap(null_mut(), Ordering::AcqRel);
        if ptr.is_null() {
            return false;
        }
        // 原地交换 Box 内部 Option，再将原 Box（现承载旧 Option）直接送入垃圾槽，
        // 音频回调绝不执行 alloc 或 dealloc。
        unsafe {
            std::mem::swap(slot, &mut *ptr);
        }
        let prev = self.inner.garbage.swap(ptr, Ordering::AcqRel);
        debug_assert!(prev.is_null());
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 评估一段单频正弦输出的局部谐波/失真 SNR（dB，允许 ±500 ppm 内精确匹配表观频率以隔离纯波形失真）。
    fn sine_snr_db(samples: &[f32], freq_hz: f64, fs_out: f64) -> f64 {
        let eval = |f_try: f64| -> f64 {
            let w = 2.0 * std::f64::consts::PI * f_try / fs_out;
            let (mut s_cc, mut s_ss, mut s_cs) = (0.0f64, 0.0f64, 0.0f64);
            let (mut s_xc, mut s_xs) = (0.0f64, 0.0f64);
            for (i, &x) in samples.iter().enumerate() {
                let (si, ci) = (w * i as f64).sin_cos();
                let xf = x as f64;
                s_cc += ci * ci;
                s_ss += si * si;
                s_cs += ci * si;
                s_xc += xf * ci;
                s_xs += xf * si;
            }
            let det = s_cc * s_ss - s_cs * s_cs;
            let a = (s_ss * s_xc - s_cs * s_xs) / det;
            let b = (-s_cs * s_xc + s_cc * s_xs) / det;
            let mut sig_pow = 0.0f64;
            let mut err_pow = 0.0f64;
            for (i, &x) in samples.iter().enumerate() {
                let (si, ci) = (w * i as f64).sin_cos();
                let fit = a * ci + b * si;
                let err = x as f64 - fit;
                sig_pow += fit * fit;
                err_pow += err * err;
            }
            10.0 * (sig_pow / err_pow.max(1e-24)).log10()
        };
        // 黄金分割搜索 [freq * (1 - 5e-4), freq * (1 + 5e-4)] 内的最优单频拟合
        let mut lo = freq_hz * 0.9995;
        let mut hi = freq_hz * 1.0005;
        let gr = 0.6180339887498949;
        let mut c = hi - gr * (hi - lo);
        let mut d = lo + gr * (hi - lo);
        let mut fc = eval(c);
        let mut fd = eval(d);
        for _ in 0..24 {
            if fc < fd {
                lo = c;
                c = d;
                fc = fd;
                d = lo + gr * (hi - lo);
                fd = eval(d);
            } else {
                hi = d;
                d = c;
                fd = fc;
                c = hi - gr * (hi - lo);
                fc = eval(c);
            }
        }
        fc.max(fd)
    }

    fn run_drift_sim(drift_ppm: f64, duration_s: f64) {
        let fs_nom = 48_000.0;
        let fs_in_actual = fs_nom * (1.0 + drift_ppm * 1e-6);
        let ch = 2usize;
        let (mut prod, mut cons) = live_input_channel(ch, fs_nom, fs_nom).unwrap();
        let stats = Arc::clone(cons.stats());

        // 选用非整倍关系分块（输入 192 帧 = 4 ms，输出 128 帧 = 2.67 ms）贴近真实 OS 回调节拍
        let prod_chunk = 192usize;
        let cons_block = 128usize;
        let total_out_blocks = ((duration_s * fs_nom) / cons_block as f64).round() as usize;

        let mut prod_buf = vec![0.0f32; prod_chunk * ch];
        let mut out_bufs = vec![vec![0.0f32; cons_block]; ch];

        let mut in_sample_idx: u64 = 0;
        let mut in_accum = 0.0f64;
        let freq0 = 1000.0f64;
        let freq1 = 440.0f64;

        let mut steady_ch0 = Vec::with_capacity(4800);
        let mut min_fill_steady = usize::MAX;
        let mut max_fill_steady = 0usize;
        let mut ppm_sum_steady = 0.0f64;
        let mut ppm_cnt_steady = 0u64;

        // 预先填充 ~1024 帧模拟流启动
        let init_chunks = (cons.target_fill_frames() + prod_chunk - 1) / prod_chunk;
        for _ in 0..init_chunks {
            for f in 0..prod_chunk {
                let t = in_sample_idx as f64 / fs_in_actual;
                prod_buf[f * ch] = (0.5 * (2.0 * std::f64::consts::PI * freq0 * t).sin()) as f32;
                prod_buf[f * ch + 1] =
                    (0.4 * (2.0 * std::f64::consts::PI * freq1 * t).sin()) as f32;
                in_sample_idx += 1;
            }
            assert_eq!(prod.push_interleaved(&prod_buf), prod_chunk);
        }

        let steady_start_block = total_out_blocks / 2;
        for blk in 0..total_out_blocks {
            // 每输出 cons_block 帧对应真实时间 dt = cons_block / fs_nom，
            // 期间输入晶振产生 dt * fs_in_actual 帧
            in_accum += (cons_block as f64) * (fs_in_actual / fs_nom);
            while in_accum >= prod_chunk as f64 {
                for f in 0..prod_chunk {
                    let t = in_sample_idx as f64 / fs_in_actual;
                    prod_buf[f * ch] =
                        (0.5 * (2.0 * std::f64::consts::PI * freq0 * t).sin()) as f32;
                    prod_buf[f * ch + 1] =
                        (0.4 * (2.0 * std::f64::consts::PI * freq1 * t).sin()) as f32;
                    in_sample_idx += 1;
                }
                let pushed = prod.push_interleaved(&prod_buf);
                assert_eq!(pushed, prod_chunk, "模拟期间不应发生溢出");
                in_accum -= prod_chunk as f64;
            }

            let pulled = cons.pull_block_deinterleaved(&mut out_bufs, cons_block);
            assert!(pulled, "预填充后每块都应处于 primed 状态");

            if blk >= steady_start_block {
                let f = cons.available_frames();
                min_fill_steady = min_fill_steady.min(f);
                max_fill_steady = max_fill_steady.max(f);
                ppm_sum_steady += stats.asrc_drift_ppm.load(Ordering::Relaxed) as f64;
                ppm_cnt_steady += 1;
                if steady_ch0.len() < 4800 {
                    steady_ch0.extend_from_slice(&out_bufs[0]);
                }
            }
        }

        let underruns = stats.underruns.load(Ordering::Relaxed);
        let overruns = stats.overruns.load(Ordering::Relaxed);
        let est_ppm = stats.asrc_drift_ppm.load(Ordering::Relaxed);
        let mean_ppm = ppm_sum_steady / ppm_cnt_steady.max(1) as f64;
        let snr = sine_snr_db(&steady_ch0, freq0, fs_nom);
        let peak0_dbfs = stats.channel_peak_dbfs(0);

        println!(
            "ASRC drift={drift_ppm:+.0}ppm ({duration_s:.0}s): underruns={underruns}, overruns={overruns}, est_ppm={est_ppm:+}, mean_ppm={mean_ppm:+.1}, fill=[{min_fill_steady}..{max_fill_steady}], SNR={snr:.1} dB, peak0={peak0_dbfs:.1} dBFS"
        );

        assert_eq!(underruns, 0, "drift={drift_ppm}ppm 60s 仿真不允许欠载");
        assert_eq!(overruns, 0, "drift={drift_ppm}ppm 60s 仿真不允许溢出");
        assert!(
            (mean_ppm - drift_ppm).abs() < 20.0,
            "ASRC 稳态均值应准确收敛到 {drift_ppm:+.0} ppm，实际 mean={mean_ppm:+.1} ppm (last={est_ppm:+})"
        );
        assert!(
            min_fill_steady >= 512 && max_fill_steady <= 1600,
            "稳态水位应稳定围绕 target(1024)，实测 [{min_fill_steady}, {max_fill_steady}]"
        );
        assert!(
            snr > 65.0,
            "稳态 1 kHz 正弦波经 ASRC 后波形 SNR 过低: {snr:.1} dB"
        );
        assert!(
            peak0_dbfs > -9.0 && peak0_dbfs < -4.0,
            "0.5 幅度正弦波峰值应接近 -6 dBFS，实测 {peak0_dbfs:.1} dBFS"
        );
    }

    #[test]
    fn asrc_handles_plus_minus_200ppm_drift_zero_xrun() {
        run_drift_sim(200.0, 60.0);
        run_drift_sim(-200.0, 60.0);
    }

    #[test]
    fn asrc_handles_44100_to_48000_arbitrary_rate() {
        let fs_in = 44_100.0;
        let fs_out = 48_000.0;
        let (mut prod, mut cons) = live_input_channel(1, fs_in, fs_out).unwrap();
        let prod_chunk = 256usize;
        let cons_block = 128usize;
        let mut prod_buf = vec![0.0f32; prod_chunk];
        let mut out_bufs = vec![vec![0.0f32; cons_block]; 1];
        let mut idx = 0u64;
        let freq = 1000.0;

        for _ in 0..4 {
            for s in &mut prod_buf {
                *s = (0.5 * (2.0 * std::f64::consts::PI * freq * idx as f64 / fs_in).sin()) as f32;
                idx += 1;
            }
            prod.push_interleaved(&prod_buf);
        }

        let mut in_accum = 0.0f64;
        let mut captured = Vec::new();
        for blk in 0..6000 {
            in_accum += (cons_block as f64) * (fs_in / fs_out);
            while in_accum >= prod_chunk as f64 {
                for s in &mut prod_buf {
                    *s = (0.5 * (2.0 * std::f64::consts::PI * freq * idx as f64 / fs_in).sin())
                        as f32;
                    idx += 1;
                }
                prod.push_interleaved(&prod_buf);
                in_accum -= prod_chunk as f64;
            }
            assert!(cons.pull_block_deinterleaved(&mut out_bufs, cons_block));
            if blk >= 5500 && captured.len() < 4096 {
                captured.extend_from_slice(&out_bufs[0]);
            }
        }
        assert_eq!(cons.stats().underruns.load(Ordering::Relaxed), 0);
        assert_eq!(cons.stats().overruns.load(Ordering::Relaxed), 0);
        let snr = sine_snr_db(&captured, freq, fs_out);
        assert!(snr > 55.0, "44.1k->48k ASRC SNR 过低: {snr:.1} dB");
    }
}
