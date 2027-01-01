//! 实时音频回调引擎（`PLAN22_6 Phase 4` / `PLAN21 §4.1`）。
//!
//! # 硬约束（音频 callback 内）
//!
//! 1. **零堆分配**（`CountingAlloc` 门禁测试验证）
//! 2. **零锁**（通过 `rart_core::runtime::pose_channel` 无锁 SPSC 接收位姿）
//! 3. **零 `println!` / 零磁盘 I/O**
//! 4. **任意宿主回调帧长自适应**：OS 回调可能传入 64 / 128 / 256 / 480 / 512 甚至非 2 的幂帧数，
//!    本模块用预分配的块长 FIFO 桥接到 `BinauralEngine::render_block_into`（固定 `block` 样本）。
//!
//! 本模块核心状态机（[`RealtimeCallback`]、[`RealtimeStats`]）**无条件编译**，不依赖 `cpal`，
//! 确保 CI 与无声卡环境也能执行零分配与并发测试；OS 音频设备驱动放在 `#[cfg(feature = "realtime")]`
//! 的 [`cpal_out`] 子模块中。

use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

use rart_core::pose::math::Quat;
use rart_core::runtime::{PoseConsumer, PoseStamp, PoseTracker};

use crate::engine::{BinauralEngine, MultiSourceEngine};
use crate::live_input::{LiveInputConsumer, LiveInputSwapRx};

/// 实时多声源热路径最大并发声源数（预分配缓冲上限，保证音频回调零堆分配）。
pub const MAX_LIVE_SOURCES: usize = 24;

/// 统一单声源 / 多声源实时音频引擎包装（供 [`RealtimeCallback`] 无缝热切换）。
pub enum AudioEngine {
    Single(BinauralEngine),
    Multi(MultiSourceEngine),
}

impl AudioEngine {
    pub fn fs(&self) -> f64 {
        match self {
            Self::Single(e) => e.fs,
            Self::Multi(e) => e.fs,
        }
    }

    pub fn block(&self) -> usize {
        match self {
            Self::Single(e) => e.block,
            Self::Multi(e) => e.block,
        }
    }

    pub fn num_sources(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Multi(e) => e.num_sources(),
        }
    }

    pub fn ir_updates(&self) -> u64 {
        match self {
            Self::Single(e) => e.renderer.ir_updates,
            Self::Multi(e) => e.ir_updates(),
        }
    }

    #[inline]
    pub fn render_block_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        match self {
            Self::Single(e) => {
                debug_assert!(!inputs.is_empty());
                e.render_block_into(inputs[0], q, out_l, out_r);
            }
            Self::Multi(e) => {
                e.render_block_into(inputs, q, out_l, out_r);
            }
        }
    }

    #[inline]
    pub fn update_listener_live(&mut self, pos: [f64; 3]) {
        if let Self::Multi(e) = self {
            e.update_listener_live(pos);
        }
    }

    #[inline]
    pub fn set_freeze_hrir_updates(&mut self, freeze: bool) {
        match self {
            Self::Single(e) => e.renderer.set_freeze_hrir_updates(freeze),
            Self::Multi(e) => e.set_freeze_hrir_updates(freeze),
        }
    }

    #[inline]
    pub fn carry_over_shared_fdn_from(&mut self, prev: &mut AudioEngine) -> bool {
        match (self, prev) {
            (Self::Multi(new_e), Self::Multi(old_e)) => new_e.carry_over_shared_fdn_from(old_e),
            _ => false,
        }
    }

    #[inline]
    pub fn carry_over_continuous_state_from(&mut self, prev: &mut AudioEngine) -> bool {
        match (self, prev) {
            (Self::Multi(new_e), Self::Multi(old_e)) => {
                new_e.carry_over_continuous_state_from(old_e)
            }
            _ => false,
        }
    }

    #[inline]
    pub fn render_sources_and_shared_fdn_split_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        fdn_l: &mut [f32],
        fdn_r: &mut [f32],
        src_l: &mut [f32],
        src_r: &mut [f32],
    ) {
        if let Self::Multi(e) = self {
            e.render_sources_and_shared_fdn_split_into(inputs, q, fdn_l, fdn_r, src_l, src_r);
        } else {
            fdn_l.fill(0.0);
            fdn_r.fill(0.0);
            self.render_block_into(inputs, q, src_l, src_r);
        }
    }

    #[inline]
    pub fn render_sources_only_without_fdn_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        if let Self::Multi(e) = self {
            e.render_sources_only_without_fdn_into(inputs, q, out_l, out_r);
        } else {
            self.render_block_into(inputs, q, out_l, out_r);
        }
    }

    #[inline]
    pub fn render_split_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        cont_l: &mut [f32],
        cont_r: &mut [f32],
        early_l: &mut [f32],
        early_r: &mut [f32],
    ) {
        if let Self::Multi(e) = self {
            e.render_split_into(inputs, q, cont_l, cont_r, early_l, early_r);
        } else {
            cont_l.fill(0.0);
            cont_r.fill(0.0);
            self.render_block_into(inputs, q, early_l, early_r);
        }
    }

    #[inline]
    pub fn render_early_modal_only_into(
        &mut self,
        inputs: &[&[f32]],
        q: Quat,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        if let Self::Multi(e) = self {
            e.render_early_modal_only_into(inputs, q, out_l, out_r);
        } else {
            self.render_block_into(inputs, q, out_l, out_r);
        }
    }
}

/// 后台线程提交至音频回调线程的无锁热切换载荷（含新引擎与可选新音轨）。
pub struct HotSwapPayload {
    pub engine: AudioEngine,
    /// `None` 表示沿用当前正在播放的音轨与游标（典型场景：听者漫游/落座或拖动声源）；
    /// `Some(tracks)` 表示连同音轨一并无缝淡变替换。
    pub tracks: Option<Vec<Vec<f32>>>,
    /// 可选交叉淡变时长（秒，默认 `0.030` s = 30 ms 等功率 cos/sin 交叉淡变）。
    pub crossfade_s: f64,
}

impl HotSwapPayload {
    pub fn engine_only(engine: AudioEngine) -> Self {
        Self {
            engine,
            tracks: None,
            crossfade_s: 0.030,
        }
    }

    pub fn with_tracks(engine: AudioEngine, tracks: Vec<Vec<f32>>) -> Self {
        Self {
            engine,
            tracks: Some(tracks),
            crossfade_s: 0.030,
        }
    }
}

struct EngineSwapInner {
    incoming: AtomicPtr<HotSwapPayload>,
    garbage: AtomicPtr<HotSwapPayload>,
}

impl Drop for EngineSwapInner {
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

/// 后台场景重建线程侧句柄（推入最新引擎、回收并释放旧引擎）。
pub struct EngineSwapTx {
    inner: Arc<EngineSwapInner>,
}

/// 音频回调线程独占句柄（全程无锁、零堆分配、零 `drop`）。
pub struct EngineSwapRx {
    inner: Arc<EngineSwapInner>,
}

/// 构造无锁双槽引擎热切换通道（SPSC `incoming` + SPSC `garbage`）。
pub fn engine_swap_channel() -> (EngineSwapTx, EngineSwapRx) {
    let inner = Arc::new(EngineSwapInner {
        incoming: AtomicPtr::new(null_mut()),
        garbage: AtomicPtr::new(null_mut()),
    });
    (
        EngineSwapTx {
            inner: Arc::clone(&inner),
        },
        EngineSwapRx { inner },
    )
}

impl EngineSwapTx {
    /// 投递最新引擎载荷；若上一份尚未被音频线程取走，在调用者线程立即安全释放（自动合并高频拖动）。
    pub fn publish(&self, payload: Box<HotSwapPayload>) {
        self.reclaim_garbage();
        let ptr = Box::into_raw(payload);
        let stale = self.inner.incoming.swap(ptr, Ordering::AcqRel);
        if !stale.is_null() {
            unsafe { drop(Box::from_raw(stale)) };
        }
    }

    /// 在非音频线程回收音频回调归还的旧引擎与旧音轨（返回本次是否回收了对象）。
    pub fn reclaim_garbage(&self) -> bool {
        let ptr = self.inner.garbage.swap(null_mut(), Ordering::AcqRel);
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr)) };
            true
        } else {
            false
        }
    }

    /// 查询音频线程是否已取走最新载荷。
    pub fn has_pending(&self) -> bool {
        !self.inner.incoming.load(Ordering::Acquire).is_null()
    }
}

impl EngineSwapRx {
    /// 仅当垃圾回收槽为空时才允许开始下一次热切换，确保本次淡变结束时必能无锁归还旧引擎。
    #[inline]
    pub fn can_recycle(&self) -> bool {
        self.inner.garbage.load(Ordering::Acquire).is_null()
    }

    /// 非阻塞尝试取出最新引擎载荷（不分配、不加锁）。
    #[inline]
    pub fn try_take(&self) -> Option<Box<HotSwapPayload>> {
        if !self.can_recycle() {
            return None;
        }
        let ptr = self.inner.incoming.swap(null_mut(), Ordering::AcqRel);
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { Box::from_raw(ptr) })
        }
    }

    /// 将淡变结束的旧引擎载荷移交回后台线程释放（音频线程绝不执行 `drop`）。
    #[inline]
    pub fn recycle(&self, old: Box<HotSwapPayload>) {
        let ptr = Box::into_raw(old);
        let prev = self.inner.garbage.swap(ptr, Ordering::AcqRel);
        // 由 `can_recycle()` 前置保证 `prev` 必为空；此处仅作 debug 断言，绝不在音频线程 drop。
        debug_assert!(prev.is_null());
    }
}

/// 跨线程无锁实时播放控制面（GUI/CLI 任意线程写，音频回调线程零锁读）。
pub struct RealtimeControls {
    playing: AtomicBool,
    looping: AtomicBool,
    master_gain_bits: AtomicU32,
    seek_sample: AtomicI64,
    source_gains_bits: [AtomicU32; MAX_LIVE_SOURCES],
    source_muted: [AtomicBool; MAX_LIVE_SOURCES],
    // ── 实时听者坐标（Seqlock，GUI 每帧写入、音频回调每块零锁零分配读取直驱 Layer 1 直达声）──
    listener_seq: AtomicU64,
    listener_active: AtomicBool,
    listener_xyz_bits: [AtomicU64; 3],
    /// 声道自检纯音触发器（0 = 无，1 = 仅左声道 Ch0 440 Hz，2 = 仅右声道 Ch1 440 Hz）。
    channel_ping_cmd: AtomicU32,
    /// 是否启用实时虚拟声卡/多声道捕获输入（关闭时走内存/流式音轨）。
    live_input_enabled: AtomicBool,
    /// 逐声源输入通道路由表：`0..MAX_LIVE_SOURCES` 表示 `Some(ch)`，`u8::MAX` 表示静音/未路由 `None`。
    channel_routes: [AtomicU8; MAX_LIVE_SOURCES],
}

impl RealtimeControls {
    pub fn new(gain: f32, looping: bool) -> Arc<Self> {
        Arc::new(Self {
            playing: AtomicBool::new(true),
            looping: AtomicBool::new(looping),
            master_gain_bits: AtomicU32::new(gain.max(0.0).to_bits()),
            seek_sample: AtomicI64::new(-1),
            source_gains_bits: std::array::from_fn(|_| AtomicU32::new(1.0f32.to_bits())),
            source_muted: std::array::from_fn(|_| AtomicBool::new(false)),
            listener_seq: AtomicU64::new(0),
            listener_active: AtomicBool::new(false),
            listener_xyz_bits: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            channel_ping_cmd: AtomicU32::new(0),
            live_input_enabled: AtomicBool::new(false),
            channel_routes: std::array::from_fn(|i| AtomicU8::new(i as u8)),
        })
    }

    /// 写者互斥发布最新 RART 世界系听者坐标（米），每块实时驱动直达声距离衰减、空气吸收与双耳方位。
    pub fn set_listener_pos(&self, pos: [f64; 3]) {
        if !pos.iter().all(|v| v.is_finite()) {
            return;
        }
        loop {
            let seq = self.listener_seq.load(Ordering::Relaxed);
            if seq & 1 == 0 && self.listener_seq.compare_exchange_weak(
                seq, seq.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed,
            ).is_ok() {
                break;
            }
            std::hint::spin_loop();
        }
        // Pair with the reader fence if it observes any coordinate from this write.
        std::sync::atomic::fence(Ordering::Release);
        self.listener_xyz_bits[0].store(pos[0].to_bits(), Ordering::Relaxed);
        self.listener_xyz_bits[1].store(pos[1].to_bits(), Ordering::Relaxed);
        self.listener_xyz_bits[2].store(pos[2].to_bits(), Ordering::Relaxed);
        self.listener_active.store(true, Ordering::Release);
        self.listener_seq.fetch_add(1, Ordering::Release);
    }

    /// 音频回调零锁读取最新听者坐标（若未启用动态听者坐标则返回 `None`）。
    #[inline]
    pub fn listener_pos(&self) -> Option<[f64; 3]> {
        if !self.listener_active.load(Ordering::Acquire) {
            return None;
        }
        for _ in 0..8 {
            let s1 = self.listener_seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let x = f64::from_bits(self.listener_xyz_bits[0].load(Ordering::Relaxed));
            let y = f64::from_bits(self.listener_xyz_bits[1].load(Ordering::Relaxed));
            let z = f64::from_bits(self.listener_xyz_bits[2].load(Ordering::Relaxed));
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.listener_seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return Some([x, y, z]);
            }
        }
        None
    }

    pub fn set_playing(&self, playing: bool) {
        self.playing.store(playing, Ordering::Release);
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }

    pub fn set_looping(&self, looping: bool) {
        self.looping.store(looping, Ordering::Release);
    }

    pub fn is_looping(&self) -> bool {
        self.looping.load(Ordering::Acquire)
    }

    pub fn set_master_gain_linear(&self, gain: f32) {
        if gain.is_finite() {
            self.master_gain_bits
                .store(gain.clamp(0.0, 16.0).to_bits(), Ordering::Release);
        }
    }

    pub fn set_master_gain_db(&self, gain_db: f32) {
        if gain_db.is_finite() {
            let lin = 10.0f32.powf(gain_db.clamp(-96.0, 24.0) / 20.0);
            self.set_master_gain_linear(lin);
        }
    }

    pub fn master_gain_linear(&self) -> f32 {
        f32::from_bits(self.master_gain_bits.load(Ordering::Relaxed))
    }

    pub fn set_source_gain_db(&self, src_idx: usize, gain_db: f32) {
        if src_idx < MAX_LIVE_SOURCES && gain_db.is_finite() {
            let lin = 10.0f32.powf(gain_db.clamp(-96.0, 24.0) / 20.0);
            self.source_gains_bits[src_idx].store(lin.to_bits(), Ordering::Release);
        }
    }

    pub fn set_source_mute(&self, src_idx: usize, muted: bool) {
        if src_idx < MAX_LIVE_SOURCES {
            self.source_muted[src_idx].store(muted, Ordering::Release);
        }
    }

    pub fn source_gain_linear(&self, src_idx: usize) -> f32 {
        if src_idx >= MAX_LIVE_SOURCES {
            return 0.0;
        }
        if self.source_muted[src_idx].load(Ordering::Relaxed) {
            0.0
        } else {
            f32::from_bits(self.source_gains_bits[src_idx].load(Ordering::Relaxed))
        }
    }

    pub fn request_seek_sample(&self, sample_idx: usize) {
        let v = (sample_idx as u64).min(i64::MAX as u64) as i64;
        self.seek_sample.store(v, Ordering::Release);
    }

    #[inline]
    fn take_seek_sample(&self) -> Option<usize> {
        let v = self.seek_sample.swap(-1, Ordering::AcqRel);
        if v >= 0 {
            Some(v as usize)
        } else {
            None
        }
    }

    /// 触发一次 0.45 s 单声道 440 Hz 物理通道自检纯音（`right_channel = false` 仅 Ch0 左，`true` 仅 Ch1 右）。
    pub fn trigger_channel_ping(&self, right_channel: bool) {
        self.channel_ping_cmd
            .store(if right_channel { 2 } else { 1 }, Ordering::Release);
    }

    #[inline]
    fn take_channel_ping(&self) -> u32 {
        self.channel_ping_cmd.swap(0, Ordering::AcqRel)
    }

    /// 启停实时输入通道路由模式（零锁原子切换，音频回调块边界生效）。
    pub fn set_live_input_enabled(&self, enabled: bool) {
        self.live_input_enabled.store(enabled, Ordering::Release);
    }

    #[inline]
    pub fn is_live_input_enabled(&self) -> bool {
        self.live_input_enabled.load(Ordering::Acquire)
    }

    /// 设置第 `src_idx` 个房间扬声器绑定的实时输入通道索引（`None` 表示该路未绑定/静音）。
    pub fn set_channel_route(&self, src_idx: usize, input_ch: Option<u8>) {
        if src_idx >= MAX_LIVE_SOURCES {
            return;
        }
        let encoded = match input_ch {
            Some(ch) if (ch as usize) < MAX_LIVE_SOURCES => ch,
            _ => u8::MAX,
        };
        self.channel_routes[src_idx].store(encoded, Ordering::Release);
    }

    /// 读取第 `src_idx` 个房间扬声器当前绑定的实时输入通道（默认恒等映射 `Some(src_idx as u8)`）。
    #[inline]
    pub fn channel_route(&self, src_idx: usize) -> Option<u8> {
        if src_idx >= MAX_LIVE_SOURCES {
            return None;
        }
        let v = self.channel_routes[src_idx].load(Ordering::Acquire);
        if v == u8::MAX || (v as usize) >= MAX_LIVE_SOURCES {
            None
        } else {
            Some(v)
        }
    }
}

/// 实时播放配置。
#[derive(Debug, Clone)]
pub struct RealtimeConfig {
    /// 位姿插入缓冲（µs），默认 3000 µs（3 ms，对齐 `PLAN19 §3`）。
    pub pose_buffer_us: u64,
    /// 位姿最大角速度限幅（度/秒），默认 800 °/s。
    pub max_turn_dps: f64,
    /// 初始静止姿态（收到第一帧位姿前生效）。
    pub initial_pose: Quat,
    /// 线性输出增益（由 `--gain-db` 换算）。
    pub gain: f32,
    /// 是否循环播放干声。
    pub looping: bool,
    /// 非循环模式下，干声结束后额外排空混响尾的时长（秒）。
    pub tail_drain_s: f64,
}

impl Default for RealtimeConfig {
    fn default() -> Self {
        Self {
            pose_buffer_us: 3000,
            max_turn_dps: 800.0,
            initial_pose: Quat::IDENTITY,
            gain: 1.0,
            looping: false,
            tail_drain_s: 2.0,
        }
    }
}

/// 跨线程无锁实时遥测（音频回调仅写原子变量，主线程随时读取）。
#[derive(Debug, Default)]
pub struct RealtimeStats {
    pub blocks_rendered: AtomicU64,
    pub frames_written: AtomicU64,
    pub poses_consumed: AtomicU64,
    pub ir_updates: AtomicU64,
    pub clipped_samples: AtomicU64,
    pub max_callback_us: AtomicU64,
    /// 最近一次回调实际耗时（µs）
    pub last_callback_us: AtomicU64,
    /// 最近一次回调的时间预算（`n_frames / output_fs`，µs）
    pub last_budget_us: AtomicU64,
    /// 回调累计执行次数与累计耗时（用于计算滑动均值）
    pub callbacks_count: AtomicU64,
    pub total_callback_us: AtomicU64,
    /// 回调超时（`elapsed_us > budget_us`）累计次数（实时 Xrun 爆音指示器）
    pub xruns: AtomicU64,
    /// 峰值振幅的 `f32::to_bits()`（非负浮点数按位序单调递增，可用 `fetch_max`）。
    pub peak_bits: AtomicU32,
    /// 实时输出至驱动的 Ch0(L) / Ch1(R) 滑动 RMS（`f32::to_bits()`，用于实锤左右耳电平与 ILD）。
    pub rms_l_bits: AtomicU32,
    pub rms_r_bits: AtomicU32,
    /// 音频回调线程当前实际渲染所用头姿的 `yaw_deg`（`f32::to_bits()`，用于核对是否与 UI/IMU 同步）。
    pub active_yaw_deg_bits: AtomicU32,
    pub finished: AtomicBool,
    /// 已完成的无锁引擎热切换次数（每次交叉淡变收尾递增）。
    pub swaps_completed: AtomicU64,
}

impl RealtimeStats {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn peak(&self) -> f32 {
        f32::from_bits(self.peak_bits.load(Ordering::Relaxed))
    }

    pub fn peak_dbfs(&self) -> f64 {
        20.0 * (self.peak().max(1e-9) as f64).log10()
    }

    pub fn rms_l_dbfs(&self) -> f64 {
        let v = f32::from_bits(self.rms_l_bits.load(Ordering::Relaxed));
        20.0 * (v.max(1e-6) as f64).log10()
    }

    pub fn rms_r_dbfs(&self) -> f64 {
        let v = f32::from_bits(self.rms_r_bits.load(Ordering::Relaxed));
        20.0 * (v.max(1e-6) as f64).log10()
    }

    /// 实测输出端 `ILD = L_dBFS - R_dBFS`（负值表示 Ch1 右声道更响，正值表示 Ch0 左声道更响）。
    pub fn ild_l_minus_r_db(&self) -> f64 {
        self.rms_l_dbfs() - self.rms_r_dbfs()
    }

    pub fn active_yaw_deg(&self) -> f32 {
        f32::from_bits(self.active_yaw_deg_bits.load(Ordering::Relaxed))
    }

    pub fn avg_callback_us(&self) -> u64 {
        let c = self.callbacks_count.load(Ordering::Relaxed);
        if c == 0 {
            0
        } else {
            self.total_callback_us.load(Ordering::Relaxed) / c
        }
    }

    /// 实时回调平均 CPU 占用率（% of callback budget）。
    pub fn avg_cpu_load_pct(&self) -> f64 {
        let b = self.last_budget_us.load(Ordering::Relaxed);
        if b == 0 {
            0.0
        } else {
            self.avg_callback_us() as f64 / b as f64 * 100.0
        }
    }

    /// 最近一次回调瞬时 CPU 占用率（% of callback budget）。
    pub fn last_cpu_load_pct(&self) -> f64 {
        let b = self.last_budget_us.load(Ordering::Relaxed);
        if b == 0 {
            0.0
        } else {
            self.last_callback_us.load(Ordering::Relaxed) as f64 / b as f64 * 100.0
        }
    }

    /// 清零峰值/均值/Xrun 统计（供 HUD 一键复位重新观测）。
    pub fn reset_perf_peaks(&self) {
        self.max_callback_us.store(0, Ordering::Relaxed);
        self.callbacks_count.store(0, Ordering::Relaxed);
        self.total_callback_us.store(0, Ordering::Relaxed);
        self.xruns.store(0, Ordering::Relaxed);
    }

    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    #[inline]
    fn update_peak(&self, abs_val: f32) {
        if abs_val.is_finite() && abs_val >= 0.0 {
            self.peak_bits.fetch_max(abs_val.to_bits(), Ordering::Relaxed);
        }
    }
}

/// 零分配音频-位姿双时钟域同步器（初始锚定 + 慢速一阶 PLL，跟踪硬件晶振漂移与非零 IMU 时间戳）。
#[derive(Debug, Clone, Copy)]
struct PoseClockSync {
    anchored: bool,
    /// 整数初始偏移：`anchor_pose_us - audio_now_us`，保留 64 位时间戳（含 Unix epoch µs）的精确 1 µs 分辨率。
    base_offset_us: i128,
    /// 慢速一阶 PLL 累加修正量（µs），吸收音频 DAC 晶振与壁钟/IMU 之间的 20..100 ppm 长期漂移。
    pll_corr_us: f64,
    /// 连续落入 `[0.5 s, 2.0 s]` 大误差区的批次数（消除永久失锁死区，REV-P1-3）。
    oob_batches: u32,
}

impl PoseClockSync {
    fn new() -> Self {
        Self {
            anchored: false,
            base_offset_us: 0,
            pll_corr_us: 0.0,
            oob_batches: 0,
        }
    }

    #[inline]
    fn reanchor(&mut self, audio_now_us: u64, target_t_us: u64) {
        self.base_offset_us = target_t_us as i128 - audio_now_us as i128;
        self.pll_corr_us = 0.0;
        self.oob_batches = 0;
        self.anchored = true;
    }

    /// 返回 `true` 表示本批触发了重锚（调用方应同步清空 `PoseTracker` 历史队列）。
    #[inline]
    fn observe_batch(&mut self, audio_now_us: u64, first_t: u64, last_t: u64, count: usize) -> bool {
        if !self.anchored {
            // 首批起点接近 0（静态/回放/预填轨迹）时锚定到 first_t 保持从头回放；
            // 若起点远大于当前音频时钟（例如外部 IMU 设备运行时间或 Unix epoch µs），直接锚定到最新帧 last_t。
            let anchor_t = if first_t <= audio_now_us.saturating_add(50_000) {
                first_t
            } else {
                last_t
            };
            self.reanchor(audio_now_us, anchor_t);
            return false;
        }
        let err_us = (last_t as i128 - (audio_now_us as i128 + self.base_offset_us)) as f64
            - self.pll_corr_us;
        if err_us.abs() > 2_000_000.0 {
            // > 2 s 跳变（例如外部 IMU 重启/重新校时）：立即重锚定
            self.reanchor(audio_now_us, last_t);
            true
        } else if err_us.abs() >= 500_000.0 {
            // REV-P1-3：消除 `[0.5 s, 2.0 s]` 永久失锁死区，连续 ≥5 批偏离即重锚
            self.oob_batches = self.oob_batches.saturating_add(1);
            if self.oob_batches >= 5 {
                self.reanchor(audio_now_us, last_t);
                true
            } else {
                false
            }
        } else {
            self.oob_batches = 0;
            if count <= 128 {
                // 慢速一阶锁相：每批限幅 ±50 µs，抑制到达抖动同时平滑消除晶振漂移
                // 放宽至 count <= 128 以兼容 1615 Hz 原始流与 1024 样本（21.3 ms）大回调块
                self.pll_corr_us += (err_us * 0.005).clamp(-50.0, 50.0);
            }
            false
        }
    }

    #[inline]
    fn map_audio_to_pose_us(&self, audio_now_us: u64) -> u64 {
        if !self.anchored {
            audio_now_us
        } else {
            let mapped = audio_now_us as i128 + self.base_offset_us + self.pll_corr_us.round() as i128;
            if mapped <= 0 { 0 } else if mapped > u64::MAX as i128 { u64::MAX } else { mapped as u64 }
        }
    }
}

const RESAMP_TAPS: usize = 16;
const RESAMP_HALF: usize = RESAMP_TAPS / 2;
const RESAMP_PHASES: usize = 256;

/// 零堆分配、零三角函数查表 16 抽头 Blackman 窗 Sinc 立体声末端重采样器（`engine_fs → output_fs`）。
///
/// 当输出设备工作在高采样率（如 `96 / 192 kHz`）时，内部空间声学引擎运行在原生 `48 kHz`
/// （避免 4× 滤波器与 4× HRIR 长度拖爆 RT CPU），仅在回调末端以 16 次乘加将双耳立体声平滑升采样至设备采样率。
struct StereoOutputResampler {
    passthrough: bool,
    step: f64,
    frac: f64,
    ring_l: [f32; RESAMP_TAPS],
    ring_r: [f32; RESAMP_TAPS],
    ring_pos: usize,
    lut: Vec<[f32; RESAMP_TAPS]>,
}

impl StereoOutputResampler {
    fn new(engine_fs: f64, output_fs: f64) -> Self {
        if (engine_fs - output_fs).abs() < 0.5 || engine_fs <= 0.0 || output_fs <= 0.0 {
            return Self {
                passthrough: true,
                step: 1.0,
                frac: 0.0,
                ring_l: [0.0; RESAMP_TAPS],
                ring_r: [0.0; RESAMP_TAPS],
                ring_pos: 0,
                lut: Vec::new(),
            };
        }
        let step = engine_fs / output_fs;
        let cutoff = 0.92 * (output_fs / engine_fs).min(1.0);
        let mut lut = vec![[0.0f32; RESAMP_TAPS]; RESAMP_PHASES + 1];
        let half = RESAMP_HALF as f64;
        for p in 0..=RESAMP_PHASES {
            let mu = p as f64 / RESAMP_PHASES as f64; // [0, 1]
            let mut sum = 0.0f64;
            let mut tmp = [0.0f64; RESAMP_TAPS];
            for k in 0..RESAMP_TAPS {
                // 延迟偏移：ring 中最新样本位于索引 0，较早样本为 1..15；
                // 中心抽头位于 (RESAMP_HALF - 1) + mu（总群延迟 ~7.5 engine 样本 ≈ 0.16 ms）
                let x = (k as f64) - (half - 1.0) - (1.0 - mu);
                let sinc = if x.abs() < 1e-9 {
                    cutoff
                } else {
                    let arg = std::f64::consts::PI * cutoff * x;
                    arg.sin() / (std::f64::consts::PI * x)
                };
                // Blackman 窗（> 74 dB 阻带衰减，彻底抑制 48→192 kHz 镜像混叠）
                let wn = (x + half) / (RESAMP_TAPS as f64);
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
            for k in 0..RESAMP_TAPS {
                lut[p][k] = (tmp[k] * inv) as f32;
            }
        }
        Self {
            passthrough: false,
            step,
            frac: 1.0, // 首个输出样本前立即拉入初始引擎样本
            ring_l: [0.0; RESAMP_TAPS],
            ring_r: [0.0; RESAMP_TAPS],
            ring_pos: 0,
            lut,
        }
    }

    #[inline]
    fn push(&mut self, l: f32, r: f32) {
        self.ring_l[self.ring_pos] = l;
        self.ring_r[self.ring_pos] = r;
        self.ring_pos = (self.ring_pos + 1) & (RESAMP_TAPS - 1);
    }

    #[inline]
    fn eval(&self) -> (f32, f32) {
        let f_idx = self.frac * (RESAMP_PHASES as f64);
        let p0 = (f_idx as usize).min(RESAMP_PHASES - 1);
        let t = (f_idx - p0 as f64) as f32;
        let w0 = &self.lut[p0];
        let w1 = &self.lut[p0 + 1];
        let newest = (self.ring_pos + RESAMP_TAPS - 1) & (RESAMP_TAPS - 1);
        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        for k in 0..RESAMP_TAPS {
            let idx = (newest + RESAMP_TAPS - k) & (RESAMP_TAPS - 1);
            let w = w0[k] + (w1[k] - w0[k]) * t;
            acc_l += self.ring_l[idx] * w;
            acc_r += self.ring_r[idx] * w;
        }
        (acc_l, acc_r)
    }
}

/// 引擎热切换模式（分层移交常驻状态以最小化淡化期双引擎并发算力尖刺）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwapMode {
    None,
    /// 同房间同布局漫游：直达 + 共享 FDN 恒常 1.0 连续，仅早期+模态淡化（旧引擎 HRIR 冻结）。
    ContinuousSameLayout,
    /// 同房间跨声源数/换音箱（如 2 路 L100 ↔ 4 路线阵）：共享 FDN 恒常 1.0 连续、不双跑 96 线 FDN，仅直达+早反淡化。
    SharedFdnLayoutChange,
    /// 跨房间切换：完整整引擎交叉淡化（旧引擎 HRIR 冻结）。
    FullEngine,
}

/// 实时音频回调状态机（音频线程独占，构造后全程零分配、零锁）。
pub struct RealtimeCallback {
    engine: AudioEngine,
    fading_out: Option<Box<HotSwapPayload>>,
    swap_mode: SwapMode,
    xfade_pos: usize,
    xfade_len: usize,
    swap_rx: Option<EngineSwapRx>,
    controls: Arc<RealtimeControls>,
    pose_rx: PoseConsumer,
    tracker: PoseTracker,
    clock_sync: PoseClockSync,
    tracks: Vec<Vec<f32>>,
    read_pos: usize,
    tail_drain_samples: usize,
    tail_remaining: usize,
    current_gain: f32,
    current_play_gain: f32,
    current_src_gains: [f32; MAX_LIVE_SOURCES],
    fs: f64,
    output_fs: f64,
    out_resampler: StereoOutputResampler,
    block: usize,
    samples_rendered: u64,
    /// 预分配多路声源块输入缓冲（`MAX_LIVE_SOURCES × block`）。
    in_bufs: Vec<Vec<f32>>,
    /// 淡出引擎在音轨同步替换时使用的预分配输入缓冲。
    old_in_bufs: Vec<Vec<f32>>,
    /// 实时捕获解交错临时缓冲（`MAX_LIVE_SOURCES × block`，零堆分配）。
    live_in_bufs: Vec<Vec<f32>>,
    /// 当前挂载的实时输入消费者（由音频线程独占消费）。
    live_input: Option<LiveInputConsumer>,
    /// 无锁实时输入热插拔接收端（允许运行中无缝启停/切换虚拟声卡）。
    live_input_rx: Option<LiveInputSwapRx>,
    /// 淡出引擎渲染临时缓冲（len = block）。
    xfade_l: Vec<f32>,
    xfade_r: Vec<f32>,
    /// 三段式连续切换时的常驻连续分量缓冲（直达 + 共享 FDN，len = block）。
    cont_l: Vec<f32>,
    cont_r: Vec<f32>,
    /// 预分配双耳块输出 FIFO（len = block），适配任意宿主回调帧长。
    fifo_l: Vec<f32>,
    fifo_r: Vec<f32>,
    fifo_read: usize,
    fifo_len: usize,
    /// 单声道 440 Hz 物理声道自检纯音状态（零堆分配）。
    ping_remaining: usize,
    ping_total: usize,
    ping_channel: u8,
    ping_phase: f64,
    /// 输出端 L/R 滑动平均功率（~120 ms 时间常数）。
    ema_pow_l: f32,
    ema_pow_r: f32,
    stats: Arc<RealtimeStats>,
}

impl RealtimeCallback {
    /// 构造单声源回调状态机（兼容既有 CLI 与单测，一次性完成所有缓冲分配）。
    pub fn new(
        engine: BinauralEngine,
        pose_rx: PoseConsumer,
        source_pcm: Vec<f32>,
        cfg: RealtimeConfig,
        stats: Arc<RealtimeStats>,
    ) -> Self {
        let controls = RealtimeControls::new(cfg.gain, cfg.looping);
        Self::new_live(
            AudioEngine::Single(engine),
            pose_rx,
            vec![source_pcm],
            cfg,
            stats,
            controls,
            None,
        )
    }

    /// 构造支持多声源、无锁原子控制面与 30 ms 等功率热切换的完整实时回调状态机。
    pub fn new_live(
        engine: AudioEngine,
        pose_rx: PoseConsumer,
        tracks: Vec<Vec<f32>>,
        cfg: RealtimeConfig,
        stats: Arc<RealtimeStats>,
        controls: Arc<RealtimeControls>,
        swap_rx: Option<EngineSwapRx>,
    ) -> Self {
        let fs = engine.fs();
        Self::new_live_with_output_fs(engine, pose_rx, tracks, cfg, stats, controls, swap_rx, fs)
    }

    /// 构造支持内部声学引擎与输出设备独立采样率（如内部 `48 kHz` → 输出 `192 kHz` 零分配升采样）的实时回调状态机。
    #[allow(clippy::too_many_arguments)]
    pub fn new_live_with_output_fs(
        engine: AudioEngine,
        pose_rx: PoseConsumer,
        tracks: Vec<Vec<f32>>,
        cfg: RealtimeConfig,
        stats: Arc<RealtimeStats>,
        controls: Arc<RealtimeControls>,
        swap_rx: Option<EngineSwapRx>,
        output_fs: f64,
    ) -> Self {
        let block = engine.block();
        let fs = engine.fs();
        let out_resampler = StereoOutputResampler::new(fs, output_fs);
        let tail_drain_samples = (cfg.tail_drain_s.max(0.0) * fs).round() as usize;
        let tail_remaining = if controls.is_looping() {
            0
        } else {
            tail_drain_samples
        };
        let tracker = PoseTracker::new(
            4096,
            cfg.pose_buffer_us,
            cfg.max_turn_dps,
            cfg.initial_pose,
        );
        let init_gain = controls.master_gain_linear();
        let init_play = if controls.is_playing() { 1.0 } else { 0.0 };
        let init_src_gains = std::array::from_fn(|i| controls.source_gain_linear(i));
        Self {
            engine,
            fading_out: None,
            swap_mode: SwapMode::None,
            xfade_pos: 0,
            xfade_len: 0,
            swap_rx,
            controls,
            pose_rx,
            tracker,
            clock_sync: PoseClockSync::new(),
            tracks,
            read_pos: 0,
            tail_drain_samples,
            tail_remaining,
            current_gain: init_gain,
            current_play_gain: init_play,
            current_src_gains: init_src_gains,
            fs,
            output_fs,
            out_resampler,
            block,
            samples_rendered: 0,
            in_bufs: (0..MAX_LIVE_SOURCES).map(|_| vec![0.0; block]).collect(),
            old_in_bufs: (0..MAX_LIVE_SOURCES).map(|_| vec![0.0; block]).collect(),
            live_in_bufs: (0..MAX_LIVE_SOURCES).map(|_| vec![0.0; block]).collect(),
            live_input: None,
            live_input_rx: None,
            xfade_l: vec![0.0; block],
            xfade_r: vec![0.0; block],
            cont_l: vec![0.0; block],
            cont_r: vec![0.0; block],
            fifo_l: vec![0.0; block],
            fifo_r: vec![0.0; block],
            fifo_read: 0,
            fifo_len: 0,
            ping_remaining: 0,
            ping_total: 0,
            ping_channel: 0,
            ping_phase: 0.0,
            ema_pow_l: 0.0,
            ema_pow_r: 0.0,
            stats,
        }
    }

    /// 填充一帧交错浮点输出缓冲（`out.len() == n_frames * channels`）。
    ///
    /// **硬保证**：零堆分配、零锁、零日志、支持任意帧长与任意声道数（1 声道下混，≥2 声道前两路写 L/R 其余写 0）。
    pub fn fill_interleaved(&mut self, out: &mut [f32], channels: usize) {
        if channels == 0 || out.is_empty() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = Instant::now();
        let n_frames = out.len() / channels;

        // 1. 排空无锁 SPSC 位姿队列到音频线程私有 PoseQueue，并同步双时钟域
        let mut drained = 0usize;
        let mut first_t = 0u64;
        let mut last_t = 0u64;
        let mut last_q = Quat::IDENTITY;
        let mut rewound = false;
        while let Some(s) = self.pose_rx.try_pop() {
            // REV-P1-3：检测外部位姿源时间戳倒退归零（> 0.5 s 倒跳），立即清空旧队列防止冻结
            if let Some(prev) = self.tracker.queue.newest() {
                if s.t_us.saturating_add(500_000) < prev.t_us {
                    self.tracker.reset_timebase();
                    rewound = true;
                }
            }
            if drained == 0 {
                first_t = s.t_us;
            }
            last_t = s.t_us;
            last_q = s.q;
            self.tracker.queue.push(s.t_us, s.q);
            while self.tracker.queue.span_us() > 4_000_000 && self.tracker.queue.len() > 2 {
                self.tracker.queue.drop_oldest();
            }
            drained += 1;
        }
        if drained > 0 {
            self.stats.poses_consumed.fetch_add(drained as u64, Ordering::Relaxed);
            let audio_now_us = ((self.samples_rendered as f64) / self.fs * 1e6) as u64;
            if rewound {
                self.clock_sync.reanchor(audio_now_us, last_t);
            } else if self.clock_sync.observe_batch(audio_now_us, first_t, last_t, drained) {
                self.tracker.reset_timebase();
                self.tracker.queue.push(last_t, last_q);
            }
        }

        let target_gain = self.controls.master_gain_linear();
        let target_play = if self.controls.is_playing() { 1.0f32 } else { 0.0f32 };
        let ramp_step = 1.0 / (0.005 * self.output_fs as f32).max(1.0); // 5 ms 无咔哒平滑斜坡

        let mut written = 0usize;
        let mut local_peak = 0.0f32;
        let mut local_clipped = 0u64;

        if self.out_resampler.passthrough {
            while written < n_frames {
                if self.fifo_read >= self.fifo_len {
                    self.render_next_block();
                }
                let avail = self.fifo_len - self.fifo_read;
                let take = avail.min(n_frames - written);

                if channels == 2 {
                    for i in 0..take {
                        self.current_gain = approach(
                            self.current_gain,
                            target_gain,
                            ramp_step * target_gain.max(1.0),
                        );
                        self.current_play_gain =
                            approach(self.current_play_gain, target_play, ramp_step);
                        let g = self.current_gain * self.current_play_gain;
                        let sl = self.fifo_l[self.fifo_read + i] * g;
                        let sr = self.fifo_r[self.fifo_read + i] * g;
                        local_peak = local_peak.max(sl.abs()).max(sr.abs());
                        let cl = clamp_sample(sl, &mut local_clipped);
                        let cr = clamp_sample(sr, &mut local_clipped);
                        let base = (written + i) * 2;
                        out[base] = cl;
                        out[base + 1] = cr;
                    }
                } else if channels == 1 {
                    for i in 0..take {
                        self.current_gain = approach(
                            self.current_gain,
                            target_gain,
                            ramp_step * target_gain.max(1.0),
                        );
                        self.current_play_gain =
                            approach(self.current_play_gain, target_play, ramp_step);
                        let g = self.current_gain * self.current_play_gain;
                        let s = 0.5
                            * (self.fifo_l[self.fifo_read + i] + self.fifo_r[self.fifo_read + i])
                            * g;
                        local_peak = local_peak.max(s.abs());
                        out[written + i] = clamp_sample(s, &mut local_clipped);
                    }
                } else {
                    for i in 0..take {
                        self.current_gain = approach(
                            self.current_gain,
                            target_gain,
                            ramp_step * target_gain.max(1.0),
                        );
                        self.current_play_gain =
                            approach(self.current_play_gain, target_play, ramp_step);
                        let g = self.current_gain * self.current_play_gain;
                        let sl = self.fifo_l[self.fifo_read + i] * g;
                        let sr = self.fifo_r[self.fifo_read + i] * g;
                        local_peak = local_peak.max(sl.abs()).max(sr.abs());
                        let base = (written + i) * channels;
                        out[base] = clamp_sample(sl, &mut local_clipped);
                        out[base + 1] = clamp_sample(sr, &mut local_clipped);
                        for c in 2..channels {
                            out[base + c] = 0.0;
                        }
                    }
                }

                self.fifo_read += take;
                written += take;
            }
        } else {
            // 零分配 16 抽头查表多相 Sinc 末端升采样（如内部 48 kHz 引擎 → 192 kHz 设备输出）
            for i in 0..n_frames {
                while self.out_resampler.frac >= 1.0 {
                    if self.fifo_read >= self.fifo_len {
                        self.render_next_block();
                    }
                    let l_in = self.fifo_l[self.fifo_read];
                    let r_in = self.fifo_r[self.fifo_read];
                    self.fifo_read += 1;
                    self.out_resampler.push(l_in, r_in);
                    self.out_resampler.frac -= 1.0;
                }
                let (raw_l, raw_r) = self.out_resampler.eval();
                self.out_resampler.frac += self.out_resampler.step;

                self.current_gain = approach(
                    self.current_gain,
                    target_gain,
                    ramp_step * target_gain.max(1.0),
                );
                self.current_play_gain = approach(self.current_play_gain, target_play, ramp_step);
                let g = self.current_gain * self.current_play_gain;
                let sl = raw_l * g;
                let sr = raw_r * g;
                if channels == 2 {
                    local_peak = local_peak.max(sl.abs()).max(sr.abs());
                    let base = i * 2;
                    out[base] = clamp_sample(sl, &mut local_clipped);
                    out[base + 1] = clamp_sample(sr, &mut local_clipped);
                } else if channels == 1 {
                    let s = 0.5 * (sl + sr);
                    local_peak = local_peak.max(s.abs());
                    out[i] = clamp_sample(s, &mut local_clipped);
                } else {
                    local_peak = local_peak.max(sl.abs()).max(sr.abs());
                    let base = i * channels;
                    out[base] = clamp_sample(sl, &mut local_clipped);
                    out[base + 1] = clamp_sample(sr, &mut local_clipped);
                    for c in 2..channels {
                        out[base + c] = 0.0;
                    }
                }
            }
            written = n_frames;
        }

        let ping_cmd = self.controls.take_channel_ping();
        if ping_cmd == 1 || ping_cmd == 2 {
            self.ping_channel = (ping_cmd - 1) as u8;
            self.ping_total = (0.45 * self.output_fs).round().max(64.0) as usize;
            self.ping_remaining = self.ping_total;
            self.ping_phase = 0.0;
        }

        // 若触发了物理声道自检纯音（Ping L / Ping R），直接在最终驱动缓冲上覆写严格单声道 440 Hz 纯音
        // （另一声道严格置 0.0），彻底排除引擎算法影响，1 秒实锤下游声卡/耳机左右声道接线。
        if self.ping_remaining > 0 && channels >= 2 {
            let phase_inc = 2.0 * std::f64::consts::PI * 440.0 / self.output_fs.max(1.0);
            let amp = 0.20f32; // ~ -14 dBFS
            let fade_len = (0.015 * self.output_fs).round().max(16.0) as usize;
            for i in 0..written {
                if self.ping_remaining == 0 {
                    break;
                }
                let done = self.ping_total.saturating_sub(self.ping_remaining);
                let env_in = (done as f32 / fade_len as f32).min(1.0);
                let env_out = (self.ping_remaining as f32 / fade_len as f32).min(1.0);
                let s = (self.ping_phase.sin() as f32) * amp * env_in * env_out;
                self.ping_phase += phase_inc;
                if self.ping_phase > 2.0 * std::f64::consts::PI {
                    self.ping_phase -= 2.0 * std::f64::consts::PI;
                }
                self.ping_remaining -= 1;
                let base = i * channels;
                if self.ping_channel == 0 {
                    out[base] = s;
                    out[base + 1] = 0.0;
                } else {
                    out[base] = 0.0;
                    out[base + 1] = s;
                }
            }
        }

        // 统计最终交到 cpal 驱动的 Ch0(L) / Ch1(R) 滑动 RMS（严格零分配）
        if channels >= 2 && written > 0 {
            let (mut sum_l2, mut sum_r2) = (0.0f32, 0.0f32);
            for i in 0..written {
                let base = i * channels;
                let l = out[base];
                let r = out[base + 1];
                sum_l2 += l * l;
                sum_r2 += r * r;
            }
            let inv_n = 1.0 / written as f32;
            let dt = written as f32 / self.output_fs.max(1.0) as f32;
            let alpha = 1.0 - (-dt / 0.12).exp();
            self.ema_pow_l += alpha * (sum_l2 * inv_n - self.ema_pow_l);
            self.ema_pow_r += alpha * (sum_r2 * inv_n - self.ema_pow_r);
            self.stats
                .rms_l_bits
                .store(self.ema_pow_l.max(0.0).sqrt().to_bits(), Ordering::Relaxed);
            self.stats
                .rms_r_bits
                .store(self.ema_pow_r.max(0.0).sqrt().to_bits(), Ordering::Relaxed);
        }

        self.stats.frames_written.fetch_add(written as u64, Ordering::Relaxed);
        self.stats.update_peak(local_peak);
        if local_clipped > 0 {
            self.stats.clipped_samples.fetch_add(local_clipped, Ordering::Relaxed);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let elapsed_us = t0.elapsed().as_micros() as u64;
        #[cfg(target_arch = "wasm32")]
        let elapsed_us = 0u64;
        let budget_us = ((n_frames as f64 / self.output_fs) * 1e6).round().max(1.0) as u64;
        self.stats.last_callback_us.store(elapsed_us, Ordering::Relaxed);
        self.stats.last_budget_us.store(budget_us, Ordering::Relaxed);
        self.stats.callbacks_count.fetch_add(1, Ordering::Relaxed);
        self.stats.total_callback_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.stats.max_callback_us.fetch_max(elapsed_us, Ordering::Relaxed);
        if elapsed_us > budget_us {
            self.stats.xruns.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 绑定无锁实时输入热插拔通道接收端（构造阶段调用，运行期热插拔零分配）。
    pub fn set_live_input_rx(&mut self, rx: LiveInputSwapRx) {
        self.live_input_rx = Some(rx);
    }

    /// 链式绑定无锁实时输入热插拔通道接收端。
    pub fn with_live_input_rx(mut self, rx: LiveInputSwapRx) -> Self {
        self.live_input_rx = Some(rx);
        self
    }

    /// 直接挂载/替换实时输入消费者（主要用于离线单测或非热插拔场景）。
    pub fn set_live_input_consumer(&mut self, consumer: Option<LiveInputConsumer>) {
        self.live_input = consumer;
    }

    /// 块边界无锁检查是否有新的实时输入挂载或卸载指令（零分配、零释放）。
    #[inline]
    fn poll_live_input_swap(&mut self) {
        if let Some(ref rx) = self.live_input_rx {
            let _ = rx.poll_swap(&mut self.live_input);
        }
    }

    /// 按无锁路由矩阵将解交错实时输入写入各声源块缓冲（零堆分配，带 5 ms 平滑增益斜坡）。
    fn fill_live_routed_buffers(
        live_in_bufs: &[Vec<f32>],
        in_channels: usize,
        n_sources: usize,
        playing: bool,
        block: usize,
        out_bufs: &mut [Vec<f32>],
        src_gains: &mut [f32; MAX_LIVE_SOURCES],
        controls: &RealtimeControls,
        ramp_step: f32,
    ) {
        let active_n = n_sources.min(MAX_LIVE_SOURCES);
        for si in 0..active_n {
            let target_sg = if playing {
                controls.source_gain_linear(si)
            } else {
                0.0
            };
            let dst = &mut out_bufs[si];
            if let Some(ch) = controls.channel_route(si) {
                let ch_idx = ch as usize;
                if ch_idx < in_channels {
                    let src = &live_in_bufs[ch_idx];
                    for k in 0..block {
                        src_gains[si] = approach(src_gains[si], target_sg, ramp_step);
                        dst[k] = src[k] * src_gains[si];
                    }
                    continue;
                }
            }
            dst.fill(0.0);
            src_gains[si] = approach(src_gains[si], target_sg, ramp_step * block as f32);
        }
    }

    /// 块边界检查并启动无锁引擎热切换（音频线程不分配、不释放旧引擎）。
    fn poll_engine_swap(&mut self) {
        if self.fading_out.is_some() {
            return;
        }
        let Some(rx) = self.swap_rx.as_ref() else {
            return;
        };
        let Some(mut incoming) = rx.try_take() else {
            return;
        };
        let compatible = (incoming.engine.fs() - self.fs).abs() < 0.5
            && incoming.engine.block() == self.block
            && incoming.engine.num_sources() >= 1
            && incoming.engine.num_sources() <= MAX_LIVE_SOURCES;
        if !compatible {
            rx.recycle(incoming);
            return;
        }

        // 将现有引擎换入 `incoming`（变为淡出槽），新引擎原地成为 `self.engine`，零堆分配
        std::mem::swap(&mut self.engine, &mut incoming.engine);
        let tracks_changed = incoming.tracks.is_some();
        if let Some(ref mut new_tracks) = incoming.tracks {
            std::mem::swap(&mut self.tracks, new_tracks);
        }
        // 同房间热切换尽量移交常驻状态，避免双跑共享 FDN 与无效 HRIR FFT 尖刺：
        // 1) 同声源数且音轨不变（漫游/调参）：直达 + FDN 全部连续移交，仅早反淡化；
        // 2) 同房间但声源数或音轨变化（如 2 路箱 ↔ 4 路线阵切换）：共享 FDN 依然连续移交，不双跑 96 线 FDN；
        // 3) 跨房间：整引擎淡化；所有模式下均立即冻结淡出旧引擎的 HRIR 刷新。
        incoming.engine.set_freeze_hrir_updates(true);
        self.swap_mode = if !tracks_changed
            && self
                .engine
                .carry_over_continuous_state_from(&mut incoming.engine)
        {
            SwapMode::ContinuousSameLayout
        } else if self.engine.carry_over_shared_fdn_from(&mut incoming.engine) {
            SwapMode::SharedFdnLayoutChange
        } else {
            SwapMode::FullEngine
        };
        let xfade_samples = (incoming.crossfade_s.clamp(0.002, 0.50) * self.fs).round() as usize;
        self.xfade_len = xfade_samples.max(self.block);
        self.xfade_pos = 0;
        self.fading_out = Some(incoming);
    }

    /// 按当前游标填充各路声源输入块（全程零堆分配）。
    fn fill_track_buffers(
        tracks: &[Vec<f32>],
        n_sources: usize,
        read_pos: usize,
        looping: bool,
        block: usize,
        out_bufs: &mut [Vec<f32>],
        src_gains: &mut [f32; MAX_LIVE_SOURCES],
        controls: &RealtimeControls,
        ramp_step: f32,
    ) -> (usize, usize) {
        let max_len = tracks.iter().map(|t| t.len()).max().unwrap_or(0);
        let active_n = n_sources.min(MAX_LIVE_SOURCES);

        for si in 0..active_n {
            let target_sg = controls.source_gain_linear(si);
            let buf = &mut out_bufs[si];
            let track = tracks.get(si).map(|v| v.as_slice()).unwrap_or(&[]);
            let tlen = track.len();
            if tlen == 0 {
                buf.fill(0.0);
                src_gains[si] = approach(src_gains[si], target_sg, ramp_step * block as f32);
                continue;
            }
            if looping {
                let mut pos = read_pos % tlen;
                for slot in buf.iter_mut() {
                    src_gains[si] = approach(src_gains[si], target_sg, ramp_step);
                    *slot = track[pos] * src_gains[si];
                    pos += 1;
                    if pos >= tlen {
                        pos = 0;
                    }
                }
            } else {
                let mut pos = read_pos;
                for slot in buf.iter_mut() {
                    src_gains[si] = approach(src_gains[si], target_sg, ramp_step);
                    if pos < tlen {
                        *slot = track[pos] * src_gains[si];
                        pos += 1;
                    } else {
                        *slot = 0.0;
                    }
                }
            }
        }

        if max_len == 0 {
            return (0, block);
        }
        if looping {
            ((read_pos + block) % max_len, 0)
        } else {
            let end = read_pos.saturating_add(block);
            let zeros = end.saturating_sub(max_len).min(block);
            (end.min(max_len), zeros)
        }
    }

    /// 渲染下一个固定块长的双耳音频（全程零堆分配）。
    fn render_next_block(&mut self) {
        self.poll_live_input_swap();
        self.poll_engine_swap();

        let looping = self.controls.is_looping();
        if let Some(seek_pos) = self.controls.take_seek_sample() {
            let max_len = self.tracks.iter().map(|t| t.len()).max().unwrap_or(0);
            self.read_pos = if max_len == 0 {
                0
            } else if looping {
                seek_pos % max_len
            } else {
                seek_pos.min(max_len)
            };
            self.tail_remaining = if looping { 0 } else { self.tail_drain_samples };
            self.stats.finished.store(false, Ordering::Release);
        }

        let playing = self.controls.is_playing();
        let ramp_step = 1.0 / (0.005 * self.fs as f32).max(1.0);
        let n_src = self.engine.num_sources().min(MAX_LIVE_SOURCES);

        let prev_read_pos = self.read_pos;
        let using_live_input = self.controls.is_live_input_enabled() && self.live_input.is_some();
        let mut live_in_ch = 0usize;
        if using_live_input {
            if let Some(cons) = self.live_input.as_mut() {
                live_in_ch = cons.channels().min(MAX_LIVE_SOURCES);
                let pulled = cons.pull_block_deinterleaved(&mut self.live_in_bufs, self.block);
                if pulled && (playing || self.current_play_gain > 0.0) {
                    Self::fill_live_routed_buffers(
                        &self.live_in_bufs,
                        live_in_ch,
                        n_src,
                        playing,
                        self.block,
                        &mut self.in_bufs,
                        &mut self.current_src_gains,
                        &self.controls,
                        ramp_step,
                    );
                } else {
                    for si in 0..n_src {
                        self.in_bufs[si].fill(0.0);
                    }
                }
            }
        } else if playing || self.current_play_gain > 0.0 {
            let (next_pos, zeros) = Self::fill_track_buffers(
                &self.tracks,
                n_src,
                self.read_pos,
                looping,
                self.block,
                &mut self.in_bufs,
                &mut self.current_src_gains,
                &self.controls,
                ramp_step,
            );
            if playing {
                self.read_pos = next_pos;
            }
            if !looping && zeros > 0 {
                if self.tracks.iter().all(|t| t.is_empty()) {
                    self.stats.finished.store(true, Ordering::Release);
                } else if self.tail_remaining <= zeros {
                    self.tail_remaining = 0;
                    self.stats.finished.store(true, Ordering::Release);
                } else {
                    self.tail_remaining -= zeros;
                }
            }
        } else {
            for si in 0..n_src {
                self.in_bufs[si].fill(0.0);
            }
        }

        let audio_now_us = ((self.samples_rendered as f64) / self.fs * 1e6) as u64;
        let pose_now_us = self.clock_sync.map_audio_to_pose_us(audio_now_us);
        let q = self.tracker.sample_at(pose_now_us);
        let (audio_yaw_deg, _, _) = q.to_ypr_deg();
        self.stats
            .active_yaw_deg_bits
            .store((audio_yaw_deg as f32).to_bits(), Ordering::Relaxed);

        let mut slice_refs: [&[f32]; MAX_LIVE_SOURCES] = [&[]; MAX_LIVE_SOURCES];
        for i in 0..n_src {
            slice_refs[i] = &self.in_bufs[i];
        }
        // Layer 1：若宿主启用了实时听者坐标，每块（2.67 ms）零分配连续更新直达声增益与方位
        if let Some(pos) = self.controls.listener_pos() {
            self.engine.update_listener_live(pos);
        }

        // 若正处于无锁引擎热切换的等功率交叉淡变窗口内：
        // - 同房间连续切换（continuous_swap）：直达 + 共享 FDN 恒常 1.0 连续，仅早期+模态做长淡化；
        // - 跨房间 / 换音轨切换：完整整引擎交叉淡化。
        let mut finish_swap = false;
        if self.fading_out.is_some() && self.swap_mode == SwapMode::ContinuousSameLayout {
            self.engine.render_split_into(
                &slice_refs[..n_src],
                q,
                &mut self.cont_l,
                &mut self.cont_r,
                &mut self.fifo_l,
                &mut self.fifo_r,
            );
            let old_payload = self.fading_out.as_mut().unwrap();
            let old_n = old_payload.engine.num_sources().min(MAX_LIVE_SOURCES);
            let mut old_refs: [&[f32]; MAX_LIVE_SOURCES] = [&[]; MAX_LIVE_SOURCES];
            for i in 0..old_n {
                old_refs[i] = &self.in_bufs[i];
            }
            old_payload.engine.render_early_modal_only_into(
                &old_refs[..old_n],
                q,
                &mut self.xfade_l,
                &mut self.xfade_r,
            );
            let xlen = self.xfade_len.max(1) as f32;
            for k in 0..self.block {
                let t = ((self.xfade_pos + k) as f32 / xlen).clamp(0.0, 1.0);
                let ang = t * std::f32::consts::FRAC_PI_2;
                let g_old = ang.cos();
                let g_new = ang.sin();
                self.fifo_l[k] = self.cont_l[k] + g_old * self.xfade_l[k] + g_new * self.fifo_l[k];
                self.fifo_r[k] = self.cont_r[k] + g_old * self.xfade_r[k] + g_new * self.fifo_r[k];
            }
            self.xfade_pos += self.block;
            if self.xfade_pos >= self.xfade_len {
                finish_swap = true;
            }
        } else if self.fading_out.is_some() && self.swap_mode == SwapMode::SharedFdnLayoutChange {
            self.engine.render_sources_and_shared_fdn_split_into(
                &slice_refs[..n_src],
                q,
                &mut self.cont_l,
                &mut self.cont_r,
                &mut self.fifo_l,
                &mut self.fifo_r,
            );
            let old_payload = self.fading_out.as_mut().unwrap();
            let old_n = old_payload.engine.num_sources().min(MAX_LIVE_SOURCES);
            let mut old_refs: [&[f32]; MAX_LIVE_SOURCES] = [&[]; MAX_LIVE_SOURCES];
            if using_live_input {
                if old_n > n_src {
                    let mut tmp_gains = self.current_src_gains;
                    Self::fill_live_routed_buffers(
                        &self.live_in_bufs,
                        live_in_ch,
                        old_n,
                        playing,
                        self.block,
                        &mut self.old_in_bufs,
                        &mut tmp_gains,
                        &self.controls,
                        ramp_step,
                    );
                    for i in 0..old_n {
                        old_refs[i] = &self.old_in_bufs[i];
                    }
                } else {
                    for i in 0..old_n {
                        old_refs[i] = &self.in_bufs[i];
                    }
                }
            } else if let Some(ref old_tracks) = old_payload.tracks {
                let mut tmp_gains = self.current_src_gains;
                Self::fill_track_buffers(
                    old_tracks,
                    old_n,
                    prev_read_pos,
                    looping,
                    self.block,
                    &mut self.old_in_bufs,
                    &mut tmp_gains,
                    &self.controls,
                    ramp_step,
                );
                for i in 0..old_n {
                    old_refs[i] = &self.old_in_bufs[i];
                }
            } else if old_n > n_src {
                let mut tmp_gains = self.current_src_gains;
                Self::fill_track_buffers(
                    &self.tracks,
                    old_n,
                    prev_read_pos,
                    looping,
                    self.block,
                    &mut self.old_in_bufs,
                    &mut tmp_gains,
                    &self.controls,
                    ramp_step,
                );
                for i in 0..old_n {
                    old_refs[i] = &self.old_in_bufs[i];
                }
            } else {
                for i in 0..old_n {
                    old_refs[i] = &self.in_bufs[i];
                }
            }
            old_payload.engine.render_sources_only_without_fdn_into(
                &old_refs[..old_n],
                q,
                &mut self.xfade_l,
                &mut self.xfade_r,
            );
            let xlen = self.xfade_len.max(1) as f32;
            for k in 0..self.block {
                let t = ((self.xfade_pos + k) as f32 / xlen).clamp(0.0, 1.0);
                let ang = t * std::f32::consts::FRAC_PI_2;
                let g_old = ang.cos();
                let g_new = ang.sin();
                self.fifo_l[k] = self.cont_l[k] + g_old * self.xfade_l[k] + g_new * self.fifo_l[k];
                self.fifo_r[k] = self.cont_r[k] + g_old * self.xfade_r[k] + g_new * self.fifo_r[k];
            }
            self.xfade_pos += self.block;
            if self.xfade_pos >= self.xfade_len {
                finish_swap = true;
            }
        } else {
            self.engine
                .render_block_into(&slice_refs[..n_src], q, &mut self.fifo_l, &mut self.fifo_r);

            if let Some(old_payload) = self.fading_out.as_mut() {
                let old_n = old_payload.engine.num_sources().min(MAX_LIVE_SOURCES);
                let mut old_refs: [&[f32]; MAX_LIVE_SOURCES] = [&[]; MAX_LIVE_SOURCES];
                if using_live_input {
                    if old_n > n_src {
                        let mut tmp_gains = self.current_src_gains;
                        Self::fill_live_routed_buffers(
                            &self.live_in_bufs,
                            live_in_ch,
                            old_n,
                            playing,
                            self.block,
                            &mut self.old_in_bufs,
                            &mut tmp_gains,
                            &self.controls,
                            ramp_step,
                        );
                        for i in 0..old_n {
                            old_refs[i] = &self.old_in_bufs[i];
                        }
                    } else {
                        for i in 0..old_n {
                            old_refs[i] = &self.in_bufs[i];
                        }
                    }
                } else if let Some(ref old_tracks) = old_payload.tracks {
                    let mut tmp_gains = self.current_src_gains;
                    Self::fill_track_buffers(
                        old_tracks,
                        old_n,
                        prev_read_pos,
                        looping,
                        self.block,
                        &mut self.old_in_bufs,
                        &mut tmp_gains,
                        &self.controls,
                        ramp_step,
                    );
                    for i in 0..old_n {
                        old_refs[i] = &self.old_in_bufs[i];
                    }
                } else if old_n > n_src {
                    let mut tmp_gains = self.current_src_gains;
                    Self::fill_track_buffers(
                        &self.tracks,
                        old_n,
                        prev_read_pos,
                        looping,
                        self.block,
                        &mut self.old_in_bufs,
                        &mut tmp_gains,
                        &self.controls,
                        ramp_step,
                    );
                    for i in 0..old_n {
                        old_refs[i] = &self.old_in_bufs[i];
                    }
                } else {
                    for i in 0..old_n {
                        old_refs[i] = &self.in_bufs[i];
                    }
                }
                old_payload.engine.render_block_into(
                    &old_refs[..old_n],
                    q,
                    &mut self.xfade_l,
                    &mut self.xfade_r,
                );
                let xlen = self.xfade_len.max(1) as f32;
                for k in 0..self.block {
                    let t = ((self.xfade_pos + k) as f32 / xlen).clamp(0.0, 1.0);
                    let ang = t * std::f32::consts::FRAC_PI_2;
                    let g_old = ang.cos();
                    let g_new = ang.sin();
                    self.fifo_l[k] = g_old * self.xfade_l[k] + g_new * self.fifo_l[k];
                    self.fifo_r[k] = g_old * self.xfade_r[k] + g_new * self.fifo_r[k];
                }
                self.xfade_pos += self.block;
                if self.xfade_pos >= self.xfade_len {
                    finish_swap = true;
                }
            }
        }
        if finish_swap {
            self.swap_mode = SwapMode::None;
            if let Some(old_box) = self.fading_out.take() {
                if let Some(rx) = self.swap_rx.as_ref() {
                    rx.recycle(old_box);
                }
                self.stats.swaps_completed.fetch_add(1, Ordering::Relaxed);
            }
        }

        self.fifo_read = 0;
        self.fifo_len = self.block;
        self.samples_rendered += self.block as u64;
        self.stats.blocks_rendered.fetch_add(1, Ordering::Relaxed);
        self.stats
            .ir_updates
            .store(self.engine.ir_updates(), Ordering::Relaxed);
    }

    pub fn stats(&self) -> &Arc<RealtimeStats> {
        &self.stats
    }

    pub fn controls(&self) -> &Arc<RealtimeControls> {
        &self.controls
    }

    pub fn current_pose(&self) -> Quat {
        self.tracker.current()
    }
}

#[inline]
fn approach(cur: f32, target: f32, step: f32) -> f32 {
    if (cur - target).abs() <= step {
        target
    } else if cur < target {
        cur + step
    } else {
        cur - step
    }
}

#[inline]
fn clamp_sample(v: f32, clipped: &mut u64) -> f32 {
    // -1 dBFS (0.89) 以内严格透明线性（保证低/常规电平与参考渲染逐位一致）；
    // 超过后采用与 rart-showcase 一致的平滑 tanh 软限幅（输出严格 < 0.999），
    // 支持高 Master Gain（最高 +20 dB）不产生硬削波爆音；
    // 输入超过 0.99 或非有限值时仍累计 clipped_samples 供过载/限幅监测。
    const KNEE: f32 = 0.89;
    const HEAD: f32 = 0.109;
    if !v.is_finite() {
        *clipped += 1;
        return 0.0;
    }
    let ax = v.abs();
    if ax <= KNEE {
        v
    } else {
        if ax > 0.99 {
            *clipped += 1;
        }
        v.signum() * (KNEE + HEAD * ((ax - KNEE) / HEAD).tanh())
    }
}

/// 离线启动前单声道重采样（Hann 窗控抗混叠 sinc，用于将输入 WAV 匹配到音频设备采样率）。
///
/// 降采样（如 96 kHz → 48 kHz）时自动将低通截止设为 `fc = dst_fs / src_fs`，
/// 避免高频折叠混叠；每点核归一化保证直流与通带幅度精确为 1。
pub fn resample_mono(input: &[f32], src_fs: f64, dst_fs: f64) -> Vec<f32> {
    if input.is_empty() || src_fs <= 0.0 || dst_fs <= 0.0 || (src_fs - dst_fs).abs() < 0.5 {
        return input.to_vec();
    }
    let ratio = src_fs / dst_fs;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let fc = (dst_fs / src_fs).min(1.0);
    let half = (12.0 / fc).ceil();
    let n_in = input.len() as isize;
    let pi = std::f64::consts::PI;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let x_src = i as f64 * ratio;
        let lo = (x_src - half).ceil() as isize;
        let hi = (x_src + half).floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for m in lo..=hi {
            if m < 0 || m >= n_in {
                continue;
            }
            let u = x_src - m as f64;
            let arg = fc * u;
            let sinc = if arg.abs() < 1e-12 {
                1.0
            } else {
                (pi * arg).sin() / (pi * arg)
            };
            let win = 0.5 * (1.0 + (pi * u / half).cos());
            let w = sinc * win;
            acc += input[m as usize] as f64 * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 { (acc / wsum) as f32 } else { 0.0 });
    }
    out
}

/// 解析一行 JSONL 位姿（`{"t_us":123,"q":[w,x,y,z]}`），供 `--pose-stdin` 与实时桥接复用。
pub fn parse_pose_jsonl_line(line: &str) -> Result<PoseStamp, String> {
    let v: serde_json::Value =
        serde_json::from_str(line).map_err(|e| format!("JSONL 解析失败: {e}"))?;
    let t_us = v
        .get("t_us")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| "缺少 t_us 字段".to_string())?;
    let q = v
        .get("q")
        .and_then(|x| x.as_array())
        .ok_or_else(|| "缺少 q 字段".to_string())?;
    if q.len() != 4 {
        return Err("q 必须是 4 个分量 [w,x,y,z]".into());
    }
    let g = |k: usize| q[k].as_f64().unwrap_or(0.0);
    Ok(PoseStamp {
        t_us,
        q: Quat::new(g(0), g(1), g(2), g(3)).normalize(),
    })
}

/// 实时播放位姿驱动模式（生产者线程侧）。
#[derive(Debug, Clone)]
pub enum PoseDriver {
    /// 静止姿态（只写入初始值）。
    Static(Quat),
    /// 匀速水平旋转（deg/s），用于无硬件快速双耳听感验收。
    OrbitDps(f64),
    /// 回放 JSONL 位姿轨迹（按壁钟时间推进）。
    Replay(crate::pose::ReplayPose),
    /// 从标准输入实时读取 JSONL 行（兼容旧版，可对接外部 USB/IMU/AirPods 桥接进程）。
    StdinJsonl,
    /// 开放可拓展头追配置驱动（RP2040 串口 / `.bin` 回放 / 开放 JSONL / OpenTrack UDP 等，
    /// 统一走 `TrackerProcessor` 标定、三轴零偏跟踪、重锚与降级保护）。
    Tracker(crate::tracker::TrackerConfig),
    /// OpenTrack 标准 UDP 6DoF 头追驱动（默认 `127.0.0.1:4242`，兼容 AITrack / SmoothTrack / OpenSeeFace / TrackIR）。
    OpenTrackUdp {
        bind_addr: String,
        config: Option<crate::tracker::TrackerConfig>,
    },
    /// 宿主外部驱动（供 Bevy 等 GUI 鼠标环视/自定义位姿通过 `SpatialSession::set_external_pose` 实时写入）。
    External,
}

#[cfg(all(feature = "realtime", not(target_arch = "wasm32")))]
pub mod cpal_out {
    //! `cpal` 音频设备后端（仅在 `--features realtime` 时编译）。

    use std::io::BufRead;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use rart_core::pose::math::Quat;
    use rart_core::runtime::{pose_channel, PoseStamp};

    use super::{parse_pose_jsonl_line, resample_mono, PoseDriver, RealtimeCallback, RealtimeConfig, RealtimeStats};
    use crate::engine::BinauralEngine;
    use crate::pose::PoseSource;

    /// 已发现的输出设备摘要。
    #[derive(Debug, Clone)]
    pub struct OutputDeviceInfo {
        pub name: String,
        pub is_default: bool,
        pub default_fs: u32,
        pub channels: u16,
    }

    /// 已发现的实时音频输入设备摘要（支持 VB-Cable / BlackHole 16ch / PipeWire / 麦克风等）。
    #[derive(Debug, Clone)]
    pub struct InputDeviceInfo {
        pub name: String,
        pub max_channels: usize,
        pub default_fs: f64,
        pub is_default: bool,
    }

    /// 枚举当前系统可用的音频输入设备。
    pub fn list_input_devices() -> Vec<InputDeviceInfo> {
        let host = cpal::default_host();
        let default_name = host.default_input_device().and_then(|d| d.name().ok());
        let Ok(devices) = host.input_devices() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for d in devices {
            let name = d.name().unwrap_or_else(|_| "<unknown>".into());
            let is_default = default_name.as_deref() == Some(name.as_str());
            let default_cfg = d.default_input_config().ok();
            let mut max_channels = default_cfg
                .as_ref()
                .map(|c| c.channels() as usize)
                .unwrap_or(0);
            let mut default_fs = default_cfg
                .as_ref()
                .map(|c| c.sample_rate().0 as f64)
                .unwrap_or(48_000.0);
            if let Ok(ranges) = d.supported_input_configs() {
                for r in ranges {
                    max_channels = max_channels.max(r.channels() as usize);
                    if default_cfg.is_none() {
                        default_fs = r.max_sample_rate().0 as f64;
                    }
                }
            }
            if max_channels > 0 {
                out.push(InputDeviceInfo {
                    name,
                    max_channels,
                    default_fs,
                    is_default,
                });
            }
        }
        out
    }

    /// 打开指定（或默认）音频输入设备并返回 `(Device, InputDeviceInfo)`。
    pub fn select_input_device(
        name_substr: Option<&str>,
    ) -> Result<(cpal::Device, InputDeviceInfo), String> {
        let host = cpal::default_host();
        let default_name = host.default_input_device().and_then(|d| d.name().ok());
        let device = match name_substr {
            Some(q) if !q.is_empty() => {
                let q_low = q.to_ascii_lowercase();
                let mut found = None;
                for d in host
                    .input_devices()
                    .map_err(|e| format!("枚举输入设备失败: {e}"))?
                {
                    if let Ok(n) = d.name() {
                        if n.to_ascii_lowercase().contains(&q_low) {
                            found = Some(d);
                            break;
                        }
                    }
                }
                found.ok_or_else(|| format!("找不到名称包含 {q:?} 的音频输入设备"))?
            }
            _ => host
                .default_input_device()
                .ok_or_else(|| "系统没有默认音频输入设备".to_string())?,
        };
        let name = device.name().unwrap_or_else(|_| "<unknown>".into());
        let is_default = default_name.as_deref() == Some(name.as_str());
        let default_cfg = device.default_input_config().ok();
        let mut max_channels = default_cfg
            .as_ref()
            .map(|c| c.channels() as usize)
            .unwrap_or(0);
        let default_fs = default_cfg
            .as_ref()
            .map(|c| c.sample_rate().0 as f64)
            .unwrap_or(48_000.0);
        if let Ok(ranges) = device.supported_input_configs() {
            for r in ranges {
                max_channels = max_channels.max(r.channels() as usize);
            }
        }
        if max_channels == 0 {
            return Err(format!("输入设备 `{name}` 不支持任何可用输入通道"));
        }
        Ok((
            device,
            InputDeviceInfo {
                name,
                max_channels,
                default_fs,
                is_default,
            },
        ))
    }

    /// 枚举当前系统可用的音频输出设备。
    pub fn list_output_devices() -> Result<Vec<OutputDeviceInfo>, String> {
        let host = cpal::default_host();
        let default_name = host
            .default_output_device()
            .and_then(|d| d.name().ok());
        let devices = host
            .output_devices()
            .map_err(|e| format!("枚举输出设备失败: {e}"))?;
        let mut out = Vec::new();
        for d in devices {
            let name = d.name().unwrap_or_else(|_| "<unknown>".into());
            let is_default = default_name.as_deref() == Some(name.as_str());
            if let Ok(cfg) = d.default_output_config() {
                out.push(OutputDeviceInfo {
                    name,
                    is_default,
                    default_fs: cfg.sample_rate().0,
                    channels: cfg.channels(),
                });
            }
        }
        Ok(out)
    }

    /// 打开指定（或默认）音频输出设备，返回 `(Device, default_fs, channels)`。
    pub fn select_output_device(name_substr: Option<&str>) -> Result<(cpal::Device, f64, usize), String> {
        let host = cpal::default_host();
        let device = match name_substr {
            Some(q) => {
                let q_low = q.to_ascii_lowercase();
                let mut found = None;
                for d in host.output_devices().map_err(|e| format!("枚举输出设备失败: {e}"))? {
                    if let Ok(n) = d.name() {
                        if n.to_ascii_lowercase().contains(&q_low) {
                            found = Some(d);
                            break;
                        }
                    }
                }
                found.ok_or_else(|| format!("找不到名称包含 {q:?} 的音频输出设备"))?
            }
            None => host
                .default_output_device()
                .ok_or_else(|| "系统没有默认音频输出设备".to_string())?,
        };
        let cfg = device
            .default_output_config()
            .map_err(|e| format!("查询设备默认流配置失败: {e}"))?;
        Ok((device, cfg.sample_rate().0 as f64, cfg.channels() as usize))
    }

    /// 实时播放汇总报告。
    #[derive(Debug, Clone)]
    pub struct PlaySummary {
        pub device_name: String,
        pub device_fs: f64,
        pub channels: usize,
        pub blocks_rendered: u64,
        pub frames_written: u64,
        pub poses_consumed: u64,
        pub poses_dropped: u64,
        pub ir_updates: u64,
        pub max_callback_us: u64,
        pub peak_dbfs: f64,
        pub clipped_samples: u64,
        pub elapsed_s: f64,
        pub tracker_snapshot: Option<crate::tracker::TrackerSnapshot>,
    }

    /// 启动实时音频流并阻塞至播放完毕或达到 `max_duration_s`（若提供）。
    pub fn run_live_playback(
        device: cpal::Device,
        engine: BinauralEngine,
        source_mono: &[f32],
        source_fs: f64,
        cfg: RealtimeConfig,
        driver: PoseDriver,
        max_duration_s: Option<f64>,
    ) -> Result<PlaySummary, String> {
        let device_name = device.name().unwrap_or_else(|_| "<unknown>".into());
        let supported = device
            .default_output_config()
            .map_err(|e| format!("读取设备配置失败: {e}"))?;
        let device_fs = supported.sample_rate().0 as f64;
        let channels = supported.channels() as usize;

        if (engine.fs - device_fs).abs() > 0.5 {
            return Err(format!(
                "引擎采样率 {:.0} Hz 与设备采样率 {:.0} Hz 不一致（请按设备采样率构造引擎）",
                engine.fs, device_fs
            ));
        }

        let pcm = resample_mono(source_mono, source_fs, device_fs);
        let (mut pose_tx, pose_rx) = pose_channel(1024);
        let stats = RealtimeStats::new();
        let init_pose = cfg.initial_pose;
        let mut cb = RealtimeCallback::new(engine, pose_rx, pcm, cfg, Arc::clone(&stats));

        let stream_cfg = cpal::StreamConfig {
            channels: supported.channels(),
            sample_rate: supported.sample_rate(),
            buffer_size: cpal::BufferSize::Default,
        };

        // 音频错误回调禁做 eprintln! / 分配 / 锁，仅记录原子计数，待主线程退出流后报告
        let err_count = Arc::new(AtomicU64::new(0));
        let err_count_cb = Arc::clone(&err_count);
        let err_fn = move |_err: cpal::StreamError| {
            err_count_cb.fetch_add(1, Ordering::Release);
        };
        let stream = match supported.sample_format() {
            cpal::SampleFormat::F32 => device
                .build_output_stream(
                    &stream_cfg,
                    move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                        cb.fill_interleaved(data, channels);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("建立 F32 输出音频流失败: {e}"))?,
            cpal::SampleFormat::I16 => {
                // 预分配固定转换缓冲并分块渲染，确保音频回调对任意宿主缓冲长严格零堆分配
                let mut scratch = vec![0.0f32; 4096 * channels.max(1)];
                device
                    .build_output_stream(
                        &stream_cfg,
                        move |data: &mut [i16], _: &cpal::OutputCallbackInfo| {
                            let step = scratch.len().max(channels.max(1));
                            let mut off = 0usize;
                            while off < data.len() {
                                let n = (data.len() - off).min(step);
                                cb.fill_interleaved(&mut scratch[..n], channels);
                                for i in 0..n {
                                    data[off + i] =
                                        (scratch[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                                }
                                off += n;
                            }
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 I16 输出音频流失败: {e}"))?
            }
            cpal::SampleFormat::U16 => {
                let mut scratch = vec![0.0f32; 4096 * channels.max(1)];
                device
                    .build_output_stream(
                        &stream_cfg,
                        move |data: &mut [u16], _: &cpal::OutputCallbackInfo| {
                            let step = scratch.len().max(channels.max(1));
                            let mut off = 0usize;
                            while off < data.len() {
                                let n = (data.len() - off).min(step);
                                cb.fill_interleaved(&mut scratch[..n], channels);
                                for i in 0..n {
                                    data[off + i] = ((scratch[i].clamp(-1.0, 1.0) * 0.5 + 0.5)
                                        * 65535.0)
                                        .round() as u16;
                                }
                                off += n;
                            }
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 U16 输出音频流失败: {e}"))?
            }
            cpal::SampleFormat::I32 => {
                let mut scratch = vec![0.0f32; 4096 * channels.max(1)];
                device
                    .build_output_stream(
                        &stream_cfg,
                        move |data: &mut [i32], _: &cpal::OutputCallbackInfo| {
                            let step = scratch.len().max(channels.max(1));
                            let mut off = 0usize;
                            while off < data.len() {
                                let n = (data.len() - off).min(step);
                                cb.fill_interleaved(&mut scratch[..n], channels);
                                for i in 0..n {
                                    data[off + i] = (scratch[i].clamp(-1.0, 1.0) as f64
                                        * 2_147_483_647.0)
                                        .round()
                                        as i32;
                                }
                                off += n;
                            }
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 I32 输出音频流失败: {e}"))?
            }
            other => {
                return Err(format!(
                    "不支持的设备采样格式: {other:?}（支持 F32 / I16 / U16 / I32）"
                ));
            }
        };

        let is_stdin = matches!(
            driver,
            PoseDriver::StdinJsonl
                | PoseDriver::Tracker(crate::tracker::TrackerConfig {
                    backend: crate::tracker::BackendConfig::JsonlStdin,
                    ..
                })
        );
        // 若为流式 Tracker 后端，在启动音频流前先行打开设备/文件，确保串口/文件/端口错误立即暴露
        let preopened_tracker = match &driver {
            PoseDriver::Tracker(tcfg) => match &tcfg.backend {
                crate::tracker::BackendConfig::Rp2040Serial { .. }
                | crate::tracker::BackendConfig::Rp2040Bin { .. }
                | crate::tracker::BackendConfig::JsonlStdin
                | crate::tracker::BackendConfig::OpenTrackUdp { .. } => {
                    let backend = crate::imu_serial::open_backend(&tcfg.backend)?;
                    let (proc, handle) = crate::tracker::TrackerProcessor::new(tcfg.clone());
                    Some((backend, proc, handle))
                }
                _ => None,
            },
            PoseDriver::OpenTrackUdp { bind_addr, config } => {
                let mut tcfg = config.clone().unwrap_or_default();
                tcfg.backend = crate::tracker::BackendConfig::OpenTrackUdp {
                    bind_addr: bind_addr.clone(),
                };
                let backend = crate::imu_serial::open_backend(&tcfg.backend)?;
                let (proc, handle) = crate::tracker::TrackerProcessor::new(tcfg);
                Some((backend, proc, handle))
            }
            _ => None,
        };
        let save_cal_path = match &driver {
            PoseDriver::Tracker(tcfg) => tcfg.save_calibration_on_exit.clone(),
            PoseDriver::OpenTrackUdp { config, .. } => {
                config.as_ref().and_then(|c| c.save_calibration_on_exit.clone())
            }
            _ => None,
        };
        let tracker_handle = preopened_tracker.as_ref().map(|(_, _, h)| h.clone());

        let stop = Arc::new(AtomicBool::new(false));
        let stop_prod = Arc::clone(&stop);
        let start = Instant::now();

        // 启动独立位姿生产者线程（与音频回调之间完全无锁）
        let prod_handle = std::thread::spawn(move || {
            if let Some((mut backend, mut proc, _handle)) = preopened_tracker {
                let mut events = Vec::with_capacity(64);
                let mut last_event_at = Instant::now();
                while !stop_prod.load(Ordering::Acquire) {
                    events.clear();
                    match backend.poll(Duration::from_millis(50), &mut events) {
                        Ok(false) => break,
                        Ok(true) => {
                            let mut got_motion = false;
                            for ev in events.drain(..) {
                                if matches!(
                                    ev,
                                    crate::tracker::TrackerEvent::RawImu { .. }
                                        | crate::tracker::TrackerEvent::FusedPose { .. }
                                ) {
                                    got_motion = true;
                                }
                                if let Some(stamp) = proc.process_event(ev) {
                                    let _ = pose_tx.try_push(stamp);
                                }
                            }
                            if got_motion {
                                last_event_at = Instant::now();
                            } else {
                                let silence_ms = last_event_at.elapsed().as_secs_f64() * 1e3;
                                let _ = proc.tick_silence(silence_ms);
                            }
                        }
                        Err(_) => {
                            let silence_ms = last_event_at.elapsed().as_secs_f64() * 1e3;
                            let _ = proc.tick_silence(silence_ms);
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
                proc.publish_snapshot();
                return pose_tx.dropped_count();
            }

            match driver {
                PoseDriver::Static(q) => {
                    let _ = pose_tx.try_push(PoseStamp { t_us: 0, q });
                    pose_tx.dropped_count()
                }
                PoseDriver::External | PoseDriver::OpenTrackUdp { .. } => {
                    let _ = pose_tx.try_push(PoseStamp {
                        t_us: 0,
                        q: init_pose,
                    });
                    pose_tx.dropped_count()
                }
                PoseDriver::OrbitDps(dps) => {
                    while !stop_prod.load(Ordering::Acquire) {
                        let t_us = start.elapsed().as_micros() as u64;
                        let yaw_deg = dps * (t_us as f64 * 1e-6);
                        // 绕世界 +Z 轴水平旋转（对齐 rart_core::hrtf / pose::math 的 X前/Y左/Z上 坐标系）
                        let q = Quat::from_ypr_deg(yaw_deg, 0.0, 0.0);
                        let _ = pose_tx.try_push(PoseStamp { t_us, q });
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    pose_tx.dropped_count()
                }
                PoseDriver::Replay(rp) => {
                    while !stop_prod.load(Ordering::Acquire) {
                        let t_us = start.elapsed().as_micros() as u64;
                        let f = rp.at(t_us);
                        let _ = pose_tx.try_push(PoseStamp { t_us, q: f.q });
                        if rp.finished(t_us) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    pose_tx.dropped_count()
                }
                PoseDriver::StdinJsonl => {
                    let stdin = std::io::stdin();
                    for line in stdin.lock().lines() {
                        if stop_prod.load(Ordering::Acquire) {
                            break;
                        }
                        let Ok(l) = line else { break };
                        let l = l.trim();
                        if l.is_empty() || l.starts_with('#') {
                            continue;
                        }
                        if let Ok(mut stamp) = parse_pose_jsonl_line(l) {
                            if stamp.t_us == 0 {
                                stamp.t_us = start.elapsed().as_micros() as u64;
                            }
                            let _ = pose_tx.try_push(stamp);
                        }
                    }
                    pose_tx.dropped_count()
                }
                PoseDriver::Tracker(tcfg) => match tcfg.backend {
                    crate::tracker::BackendConfig::Static {
                        yaw_deg,
                        pitch_deg,
                        roll_deg,
                    } => {
                        let q = tcfg
                            .calibration
                            .apply_fused_pose(Quat::from_ypr_deg(yaw_deg, pitch_deg, roll_deg))
                            .yaw_offset(tcfg.reference_yaw_deg);
                        let _ = pose_tx.try_push(PoseStamp { t_us: 0, q });
                        pose_tx.dropped_count()
                    }
                    crate::tracker::BackendConfig::Orbit { dps } => {
                        while !stop_prod.load(Ordering::Acquire) {
                            let t_us = start.elapsed().as_micros() as u64;
                            let q = tcfg
                                .calibration
                                .apply_fused_pose(Quat::from_ypr_deg(
                                    dps * (t_us as f64 * 1e-6),
                                    0.0,
                                    0.0,
                                ))
                                .yaw_offset(tcfg.reference_yaw_deg);
                            let _ = pose_tx.try_push(PoseStamp { t_us, q });
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        pose_tx.dropped_count()
                    }
                    crate::tracker::BackendConfig::ReplayJsonl { path } => {
                        if let Ok(rp) = crate::pose::ReplayPose::from_jsonl(path) {
                            while !stop_prod.load(Ordering::Acquire) {
                                let t_us = start.elapsed().as_micros() as u64;
                                let q = tcfg
                                    .calibration
                                    .apply_fused_pose(rp.at(t_us).q)
                                    .yaw_offset(tcfg.reference_yaw_deg);
                                let _ = pose_tx.try_push(PoseStamp { t_us, q });
                                if rp.finished(t_us) {
                                    break;
                                }
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        }
                        pose_tx.dropped_count()
                    }
                    _ => pose_tx.dropped_count(),
                },
            }
        });
        // Open-3：非 stdin 位姿模式下监听终端回车 / `r`，支持软件快捷一键平滑回中（遇 EOF 立即退出防死循环）
        if let Some(h_kb) = tracker_handle.clone().filter(|_| !is_stdin) {
            let stop_kb = Arc::clone(&stop);
            std::thread::spawn(move || {
                let stdin = std::io::stdin();
                let mut line = String::new();
                while !stop_kb.load(Ordering::Acquire) {
                    line.clear();
                    match stdin.read_line(&mut line) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            let cmd = line.trim();
                            if cmd.is_empty() || cmd.eq_ignore_ascii_case("r") {
                                let _ = h_kb.recenter();
                                println!("  ↺ 已触发软件回中（正对声源）");
                            }
                        }
                    }
                }
            });
        }

        stream.play().map_err(|e| format!("启动音频流失败: {e}"))?;

        loop {
            if stats.is_finished() || err_count.load(Ordering::Acquire) > 0 {
                break;
            }
            if let Some(limit) = max_duration_s {
                if start.elapsed().as_secs_f64() >= limit {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        stop.store(true, Ordering::Release);
        drop(stream);
        let n_errs = err_count.load(Ordering::Acquire);
        if n_errs > 0 {
            eprintln!("⚠️ 音频流运行期间发生 {n_errs} 次驱动错误");
        }
        // `StdinJsonl` 的生产者阻塞在 OS `stdin.lines()` 上，设置 stop 后不阻塞 join 避免挂死
        let poses_dropped = if is_stdin {
            0
        } else {
            prod_handle.join().unwrap_or(0)
        };

        let tracker_snapshot = tracker_handle.as_ref().map(|h| h.snapshot());
        if let (Some(path), Some(snap)) = (&save_cal_path, &tracker_snapshot) {
            if let Err(e) = snap.calibration.to_json_file(path) {
                eprintln!("⚠️ 保存标定档案到 {path} 失败: {e}");
            }
        }

        Ok(PlaySummary {
            device_name,
            device_fs,
            channels,
            blocks_rendered: stats.blocks_rendered.load(Ordering::Relaxed),
            frames_written: stats.frames_written.load(Ordering::Relaxed),
            poses_consumed: stats.poses_consumed.load(Ordering::Relaxed),
            poses_dropped,
            ir_updates: stats.ir_updates.load(Ordering::Relaxed),
            max_callback_us: stats.max_callback_us.load(Ordering::Relaxed),
            peak_dbfs: stats.peak_dbfs(),
            clipped_samples: stats.clipped_samples.load(Ordering::Relaxed),
            elapsed_s: start.elapsed().as_secs_f64(),
            tracker_snapshot,
        })
    }
}

#[cfg(test)]
mod soft_limit_tests {
    use super::clamp_sample;

    #[test]
    fn clamp_sample_is_linear_below_knee_and_soft_limits_high_gain() {
        let mut clipped = 0u64;
        for v in [-0.89f32, -0.5, 0.0, 0.42, 0.89] {
            let out = clamp_sample(v, &mut clipped);
            assert_eq!(out, v, "below -1 dBFS knee must be bit-exact linear");
        }
        assert_eq!(clipped, 0);

        // 0.95 处于软拐点内（已平滑压缩，尚未超 0.99 过载阈值）
        let mid = clamp_sample(0.95, &mut clipped);
        assert!(mid > 0.89 && mid < 0.95, "soft knee should compress smoothly: {mid}");
        assert_eq!(clipped, 0);

        // +20 dB 过载（10.0）应平滑收敛至 < 0.999 且记录过载计数
        let hi_pos = clamp_sample(10.0, &mut clipped);
        let hi_neg = clamp_sample(-10.0, &mut clipped);
        assert!(hi_pos > 0.99 && hi_pos < 0.9995, "positive overload out of soft ceiling: {hi_pos}");
        assert_eq!(hi_neg, -hi_pos);
        assert_eq!(clipped, 2);

        // 非有限值归零并计入过载
        assert_eq!(clamp_sample(f32::NAN, &mut clipped), 0.0);
        assert_eq!(clamp_sample(f32::INFINITY, &mut clipped), 0.0);
        assert_eq!(clipped, 4);
    }
}
