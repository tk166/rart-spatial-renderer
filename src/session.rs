//! 面向 GUI（如 `rart-ar` / Bevy）与嵌入式宿主的非阻塞实时空间音频会话层（`PLAN25 Phase 0`）。
//!
//! # 架构职责
//! 1. **后台场景热重建器（[`SceneRebuildWorker`]，无条件编译不依赖 `cpal`）**：
//!    在独立工作线程接收听点移动、声源拖动、指向性变更或音轨替换请求，自动合并高频请求，
//!    重建 [`MultiSourceEngine`] 并经 [`EngineSwapTx`] 无锁投递至音频回调（30 ms 等功率交叉淡变），
//!    同时定期回收音频线程归还的旧引擎与旧音轨在后台安全释放（确保音频回调全程零堆分配）。
//! 2. **非阻塞实时会话句柄（[`SpatialSession`]，`feature = "realtime"`）**：
//!    接管 `cpal::Stream` 生命周期、位姿生产者线程与后台重建线程，立即返回非阻塞句柄供 GUI 长期持有；
//!    提供播放/暂停、跳转、总音量、逐声源增益/静音、场景热更新、零锁读取最新四元数与完整遥测接口。

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use rart_core::bundle::Bundle;
use rart_core::hrtf::Map;
use rart_core::pose::math::Quat;
use rart_core::render::directivity::Directivity;
use rart_core::render::split::SourceDspSpec;

use crate::engine::{MultiSourceEngine, RenderProfile, RoomAcousticsCache};
use crate::realtime::{
    resample_mono, AudioEngine, EngineSwapTx, HotSwapPayload, MAX_LIVE_SOURCES,
};
use crate::scene::Scene;
use crate::tracker::AtomicPose;

/// 单路单声道音频轨（带原始采样率，后台自动重采样至引擎采样率）。
#[derive(Debug, Clone)]
pub struct TrackAudio {
    pub samples: Vec<f32>,
    pub fs: f64,
}

impl TrackAudio {
    pub fn new(samples: Vec<f32>, fs: f64) -> Self {
        Self { samples, fs }
    }

    pub fn silence(fs: f64) -> Self {
        Self {
            samples: Vec::new(),
            fs,
        }
    }
}

/// 异步场景 / 音轨热更新请求（投递给 [`SceneRebuildWorker`]）。
#[derive(Debug, Clone)]
pub struct SceneUpdateRequest {
    /// 新的场景摆位（听者坐标、各声源坐标与静态增益）；`None` 表示沿用上一份场景仅替换音轨。
    pub scene: Option<Scene>,
    /// 可选逐声源指向性与世界系朝向（长度须与 `scene.sources.len()` 一致；`None` 则全向或沿用上次）。
    pub directivities: Option<Vec<(Directivity, [f64; 3])>>,
    /// 可选逐声源前端零分配 Biquad DSP 链（LR4 分频 / PEQ / 对齐延迟；`None` 沿用上次）。
    pub source_dsp: Option<Vec<SourceDspSpec>>,
    /// 可选新音轨列表（`None` 表示保留正在播放的音轨与游标，仅更新房间声学响应）。
    pub tracks: Option<Vec<TrackAudio>>,
    /// 交叉淡变时长（秒，默认 `0.030` = 30 ms）。
    pub crossfade_s: f64,
}

impl SceneUpdateRequest {
    pub fn scene_only(scene: Scene, directivities: Option<Vec<(Directivity, [f64; 3])>>) -> Self {
        Self {
            scene: Some(scene),
            directivities,
            source_dsp: None,
            tracks: None,
            crossfade_s: 0.030,
        }
    }

    pub fn tracks_only(tracks: Vec<TrackAudio>) -> Self {
        Self {
            scene: None,
            directivities: None,
            source_dsp: None,
            tracks: Some(tracks),
            crossfade_s: 0.030,
        }
    }
}

/// 后台场景热重建与旧引擎垃圾回收工作线程句柄（无声卡依赖，可直接用于无头测试）。
pub struct SceneRebuildWorker {
    req_tx: Sender<SceneUpdateRequest>,
    stop: Arc<AtomicBool>,
    rebuilds_completed: Arc<AtomicU64>,
    last_rebuild_us: Arc<AtomicU64>,
    side_cache_hits: Arc<AtomicU64>,
    side_cache_misses: Arc<AtomicU64>,
    last_error: Arc<Mutex<Option<String>>>,
    join: Option<JoinHandle<()>>,
}

impl SceneRebuildWorker {
    /// 启动后台场景热重建与旧引擎回收线程。
    ///
    /// `hrtf_at_fs` 应预先重采样至 `fs`，避免每次场景变更重复重采样 HRTF。
    pub fn spawn(
        bundle: Arc<Bundle>,
        hrtf_at_fs: Arc<Map>,
        initial_scene: Scene,
        initial_dirs: Vec<(Directivity, [f64; 3])>,
        fs: f64,
        block: usize,
        swap_tx: EngineSwapTx,
    ) -> Self {
        Self::spawn_with_dsp(
            bundle,
            hrtf_at_fs,
            initial_scene,
            initial_dirs,
            Vec::new(),
            fs,
            block,
            swap_tx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_dsp(
        bundle: Arc<Bundle>,
        hrtf_at_fs: Arc<Map>,
        initial_scene: Scene,
        initial_dirs: Vec<(Directivity, [f64; 3])>,
        initial_dsp: Vec<SourceDspSpec>,
        fs: f64,
        block: usize,
        swap_tx: EngineSwapTx,
    ) -> Self {
        Self::spawn_with_dsp_and_pose(
            bundle,
            hrtf_at_fs,
            initial_scene,
            initial_dirs,
            initial_dsp,
            fs,
            block,
            swap_tx,
            None,
        )
    }

    /// 启动带实时头姿预对齐的后台场景重建线程：每次重建新引擎时直接按 `atomic_pose` 预算 HRIR，
    /// 彻底消除音频线程热切换 Block 0 集中 HRIR FFT 峰值尖刺。
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_dsp_and_pose(
        bundle: Arc<Bundle>,
        hrtf_at_fs: Arc<Map>,
        initial_scene: Scene,
        initial_dirs: Vec<(Directivity, [f64; 3])>,
        initial_dsp: Vec<SourceDspSpec>,
        fs: f64,
        block: usize,
        swap_tx: EngineSwapTx,
        atomic_pose: Option<Arc<AtomicPose>>,
    ) -> Self {
        Self::spawn_with_dsp_pose_and_profile(
            bundle,
            hrtf_at_fs,
            initial_scene,
            initial_dirs,
            initial_dsp,
            fs,
            block,
            swap_tx,
            atomic_pose,
            None,
        )
    }

    /// 启动带实时头姿预对齐与可选显式渲染档位的后台场景重建线程。
    ///
    /// 当 `profile` 为 `None` 时，自动按声源数采用 [`RenderProfile::adaptive`]
    /// （`<= 4` 源原生逐反射 HRTF，`> 4` 源共享 FOA 早反 + 超低快路径）。
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_dsp_pose_and_profile(
        bundle: Arc<Bundle>,
        hrtf_at_fs: Arc<Map>,
        initial_scene: Scene,
        initial_dirs: Vec<(Directivity, [f64; 3])>,
        initial_dsp: Vec<SourceDspSpec>,
        fs: f64,
        block: usize,
        swap_tx: EngineSwapTx,
        atomic_pose: Option<Arc<AtomicPose>>,
        profile: Option<RenderProfile>,
    ) -> Self {
        let (req_tx, req_rx) = mpsc::channel::<SceneUpdateRequest>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = Arc::clone(&stop);
        let rebuilds_completed = Arc::new(AtomicU64::new(0));
        let rebuilds_w = Arc::clone(&rebuilds_completed);
        let last_rebuild_us = Arc::new(AtomicU64::new(0));
        #[cfg(not(target_arch = "wasm32"))]
        let last_rebuild_w = Arc::clone(&last_rebuild_us);
        let side_cache_hits = Arc::new(AtomicU64::new(0));
        let side_cache_hits_w = Arc::clone(&side_cache_hits);
        let side_cache_misses = Arc::new(AtomicU64::new(0));
        let side_cache_misses_w = Arc::clone(&side_cache_misses);
        let last_error = Arc::new(Mutex::new(None));
        let last_err_w = Arc::clone(&last_error);

        let join = std::thread::spawn(move || {
            worker_loop(
                bundle,
                hrtf_at_fs,
                initial_scene,
                initial_dirs,
                initial_dsp,
                fs,
                block,
                swap_tx,
                req_rx,
                stop_w,
                rebuilds_w,
                #[cfg(not(target_arch = "wasm32"))]
                last_rebuild_w,
                side_cache_hits_w,
                side_cache_misses_w,
                last_err_w,
                atomic_pose,
                profile,
            );
        });

        Self {
            req_tx,
            stop,
            rebuilds_completed,
            last_rebuild_us,
            side_cache_hits,
            side_cache_misses,
            last_error,
            join: Some(join),
        }
    }

    /// 非阻塞提交一次场景或音轨热更新请求（高频拖动时后台自动合并为最新一帧）。
    pub fn request(&self, req: SceneUpdateRequest) -> Result<(), String> {
        self.req_tx
            .send(req)
            .map_err(|_| "后台场景重建线程已停止".to_string())
    }

    pub fn rebuilds_completed(&self) -> u64 {
        self.rebuilds_completed.load(Ordering::Acquire)
    }

    pub fn last_rebuild_us(&self) -> u64 {
        self.last_rebuild_us.load(Ordering::Acquire)
    }

    /// 返回后台房间缓存按声源坐标索引的 `SideAnalyzer` 累计 `(hits, misses)` 快照。
    pub fn side_cache_stats(&self) -> (u64, u64) {
        (
            self.side_cache_hits.load(Ordering::Acquire),
            self.side_cache_misses.load(Ordering::Acquire),
        )
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for SceneRebuildWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    bundle: Arc<Bundle>,
    hrtf_at_fs: Arc<Map>,
    mut cur_scene: Scene,
    mut cur_dirs: Vec<(Directivity, [f64; 3])>,
    mut cur_dsp: Vec<SourceDspSpec>,
    fs: f64,
    block: usize,
    swap_tx: EngineSwapTx,
    req_rx: Receiver<SceneUpdateRequest>,
    stop: Arc<AtomicBool>,
    rebuilds_completed: Arc<AtomicU64>,
    #[cfg(not(target_arch = "wasm32"))]
    last_rebuild_us: Arc<AtomicU64>,
    side_cache_hits: Arc<AtomicU64>,
    side_cache_misses: Arc<AtomicU64>,
    last_error: Arc<Mutex<Option<String>>>,
    atomic_pose: Option<Arc<AtomicPose>>,
    explicit_profile: Option<RenderProfile>,
) {
    // 一次性预构建房间静态几何与平面组缓存，后续漫游听点重算提速 5–10×
    let room_cache = match RoomAcousticsCache::new(&bundle) {
        Ok(c) => Some(c),
        Err(e) => {
            set_err(&last_error, Some(e));
            None
        }
    };

    while !stop.load(Ordering::Acquire) {
        // 定期在非音频线程回收音频回调归还的旧引擎/旧音轨
        swap_tx.reclaim_garbage();

        let first = match req_rx.recv_timeout(Duration::from_millis(15)) {
            Ok(r) => r,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };

        // 合并队列中积压的高频请求，仅构建最新一次状态
        let mut latest_scene = first.scene;
        let mut latest_dirs = first.directivities;
        let mut latest_dsp = first.source_dsp;
        let mut latest_tracks = first.tracks;
        let mut crossfade_s = first.crossfade_s;
        while let Ok(more) = req_rx.try_recv() {
            if more.scene.is_some() {
                latest_scene = more.scene;
            }
            if more.directivities.is_some() {
                latest_dirs = more.directivities;
            }
            if more.source_dsp.is_some() {
                latest_dsp = more.source_dsp;
            }
            if more.tracks.is_some() {
                latest_tracks = more.tracks;
            }
            crossfade_s = more.crossfade_s;
        }

        if let Some(s) = latest_scene {
            cur_scene = s;
        }
        if let Some(d) = latest_dirs {
            cur_dirs = d;
        }
        if let Some(dsp) = latest_dsp {
            cur_dsp = dsp;
        }
        let n_src = cur_scene.sources.len();
        if n_src == 0 || n_src > MAX_LIVE_SOURCES {
            set_err(
                &last_error,
                Some(format!(
                    "声源数 {n_src} 超出实时支持范围 [1, {MAX_LIVE_SOURCES}]"
                )),
            );
            continue;
        }
        if cur_dirs.len() != n_src {
            cur_dirs.resize_with(n_src, || (Directivity::omni(), [1.0, 0.0, 0.0]));
        }
        if cur_dsp.len() != n_src {
            cur_dsp.resize_with(n_src, SourceDspSpec::bypass);
        }

        let dir_refs: Vec<(&Directivity, [f64; 3])> =
            cur_dirs.iter().map(|(d, aim)| (d, *aim)).collect();

        let init_q = atomic_pose
            .as_ref()
            .map(|ap| ap.load().q)
            .unwrap_or(Quat::IDENTITY);
        let profile = explicit_profile.unwrap_or_else(|| RenderProfile::adaptive(n_src));
        #[cfg(not(target_arch = "wasm32"))]
        let t_rebuild = std::time::Instant::now();
        let build_res = if let Some(ref cache) = room_cache {
            MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
                &bundle,
                cache,
                &cur_scene,
                &hrtf_at_fs,
                fs,
                block,
                &dir_refs,
                &cur_dsp,
                init_q,
                profile,
            )
        } else {
            RoomAcousticsCache::new(&bundle).and_then(|tmp_cache| {
                MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
                    &bundle,
                    &tmp_cache,
                    &cur_scene,
                    &hrtf_at_fs,
                    fs,
                    block,
                    &dir_refs,
                    &cur_dsp,
                    init_q,
                    profile,
                )
            })
        };
        match build_res {
            Ok(engine) => {
                let tracks_resampled = latest_tracks.map(|ts| {
                    ts.into_iter()
                        .map(|t| resample_mono(&t.samples, t.fs, fs))
                        .collect::<Vec<_>>()
                });
                let payload = Box::new(HotSwapPayload {
                    engine: AudioEngine::Multi(engine),
                    tracks: tracks_resampled,
                    crossfade_s,
                });
                swap_tx.publish(payload);
                if let Some(ref cache) = room_cache {
                    let (hits, misses) = cache.side_cache_stats();
                    side_cache_hits.store(hits as u64, Ordering::Release);
                    side_cache_misses.store(misses as u64, Ordering::Release);
                }
                #[cfg(not(target_arch = "wasm32"))]
                last_rebuild_us.store(t_rebuild.elapsed().as_micros() as u64, Ordering::Release);
                rebuilds_completed.fetch_add(1, Ordering::Release);
                set_err(&last_error, None);
            }
            Err(e) => {
                if let Some(ref cache) = room_cache {
                    let (hits, misses) = cache.side_cache_stats();
                    side_cache_hits.store(hits as u64, Ordering::Release);
                    side_cache_misses.store(misses as u64, Ordering::Release);
                }
                set_err(&last_error, Some(e));
            }
        }
    }
    // 退出前再回收一次残余旧引擎
    swap_tx.reclaim_garbage();
}

fn set_err(slot: &Arc<Mutex<Option<String>>>, val: Option<String>) {
    if let Ok(mut g) = slot.lock() {
        *g = val;
    }
}

#[cfg(all(feature = "realtime", not(target_arch = "wasm32")))]
pub mod live {
    //! 基于 `cpal` 的非阻塞实时播放会话 [`SpatialSession`]。

    use std::io::BufRead;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{mpsc, Arc};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use cpal::traits::{DeviceTrait, StreamTrait};
    use rart_core::bundle::Bundle;
    use rart_core::hrtf::Map;
    use rart_core::pose::math::Quat;
    use rart_core::render::directivity::Directivity;
    use rart_core::render::split::SourceDspSpec;
    use rart_core::runtime::{pose_channel, PoseProducer, PoseStamp};

    use super::{SceneRebuildWorker, SceneUpdateRequest, TrackAudio};
    use crate::engine::{MultiSourceEngine, RenderProfile};
    use crate::live_input::{
        live_input_channel, live_input_swap_channel, LiveInputStats, LiveInputSwapTx,
    };
    use crate::pose::PoseSource;
    pub use crate::realtime::cpal_out::{list_input_devices, InputDeviceInfo};
    use crate::realtime::cpal_out::{select_input_device, select_output_device, PlaySummary};
    use crate::realtime::{
        engine_swap_channel, parse_pose_jsonl_line, resample_mono, AudioEngine, PoseDriver,
        RealtimeCallback, RealtimeConfig, RealtimeControls, RealtimeStats, MAX_LIVE_SOURCES,
    };
    use crate::scene::Scene;
    use crate::tracker::{
        AtomicPose, BackendConfig, HeadTrackerBackend, TrackerEvent, TrackerHandle,
        TrackerProcessor,
    };

    /// [`SpatialSession::start`] 启动配置。
    pub struct SpatialSessionConfig {
        /// 输出设备子串（`None` 使用系统默认输出设备）。
        pub device_name: Option<String>,
        /// 预烘焙的房间声学产物（`.sabundle`）。
        pub bundle: Arc<Bundle>,
        /// HRTF 表（启动时自动按设备采样率重采样一次并缓存）。
        pub hrtf: Arc<Map>,
        /// 初始场景摆位（听者 + 1..=`MAX_LIVE_SOURCES` 个声源）。
        pub initial_scene: Scene,
        /// 可选初始各声源指向性与朝向（留空则全部默认全向）。
        pub source_directivities: Vec<(Directivity, [f64; 3])>,
        /// 可选初始各声源前端零分配 Biquad DSP 链（LR4 分频 / PEQ / 延迟；留空则全部直通）。
        pub source_dsp: Vec<SourceDspSpec>,
        /// 各声源对应的单声道音轨（若仅 1 轨而多声源，超出部分静音）。
        pub tracks: Vec<TrackAudio>,
        /// DSP 内部块长（默认 128 samples）。
        pub block: usize,
        /// 实时回调基础配置（位姿缓冲、限速、初始增益、循环与尾排空）。
        pub realtime: RealtimeConfig,
        /// 位姿驱动源（静止 / 旋转 / 回放 / RP2040 串口 / OpenTrack UDP / 开放 JSONL 等）。
        pub driver: PoseDriver,
    }

    struct PreparedTracker {
        backend: Box<dyn HeadTrackerBackend>,
        proc: TrackerProcessor,
        handle: TrackerHandle,
        save_cal_on_exit: Option<String>,
    }

    fn prepare_streaming_tracker(
        driver: &PoseDriver,
        atomic_pose: &Arc<AtomicPose>,
    ) -> Result<Option<PreparedTracker>, String> {
        match driver {
            PoseDriver::Tracker(tcfg) => match &tcfg.backend {
                BackendConfig::Rp2040Serial { .. }
                | BackendConfig::Rp2040Bin { .. }
                | BackendConfig::JsonlStdin
                | BackendConfig::OpenTrackUdp { .. } => {
                    let backend = crate::imu_serial::open_backend(&tcfg.backend)?;
                    let (proc, handle) = TrackerProcessor::new_with_atomic_pose(
                        tcfg.clone(),
                        Arc::clone(atomic_pose),
                    );
                    Ok(Some(PreparedTracker {
                        backend,
                        proc,
                        handle,
                        save_cal_on_exit: tcfg.save_calibration_on_exit.clone(),
                    }))
                }
                _ => Ok(None),
            },
            PoseDriver::OpenTrackUdp { bind_addr, config } => {
                let mut tcfg = config.clone().unwrap_or_default();
                tcfg.backend = BackendConfig::OpenTrackUdp {
                    bind_addr: bind_addr.clone(),
                };
                let backend = crate::imu_serial::open_backend(&tcfg.backend)?;
                let save_cal_on_exit = tcfg.save_calibration_on_exit.clone();
                let (proc, handle) =
                    TrackerProcessor::new_with_atomic_pose(tcfg, Arc::clone(atomic_pose));
                Ok(Some(PreparedTracker {
                    backend,
                    proc,
                    handle,
                    save_cal_on_exit,
                }))
            }
            _ => Ok(None),
        }
    }

    fn spawn_pose_producer(
        driver: PoseDriver,
        preopened: Option<(Box<dyn HeadTrackerBackend>, TrackerProcessor)>,
        mut pose_tx: PoseProducer,
        stop_prod: Arc<AtomicBool>,
        atomic_pose_prod: Arc<AtomicPose>,
        started_at: Instant,
    ) -> JoinHandle<(PoseProducer, u64)> {
        std::thread::spawn(move || {
            let start_dropped = pose_tx.dropped_count();
            if let Some((mut backend, mut proc)) = preopened {
                let mut events = Vec::with_capacity(64);
                let mut last_event_at = Instant::now();
                while !stop_prod.load(Ordering::Acquire) {
                    events.clear();
                    match backend.poll(Duration::from_millis(20), &mut events) {
                        Ok(false) => break,
                        Ok(true) => {
                            let mut got_motion = false;
                            for ev in events.drain(..) {
                                if matches!(
                                    ev,
                                    TrackerEvent::RawImu { .. } | TrackerEvent::FusedPose { .. }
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
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    }
                }
                proc.publish_snapshot();
                let delta = pose_tx.dropped_count().saturating_sub(start_dropped);
                return (pose_tx, delta);
            }

            match driver {
                PoseDriver::Static(q) => {
                    let t_us = started_at.elapsed().as_micros() as u64;
                    let stamp = PoseStamp { t_us, q };
                    atomic_pose_prod.store(stamp);
                    let _ = pose_tx.try_push(stamp);
                }
                PoseDriver::External => {
                    while !stop_prod.load(Ordering::Acquire) {
                        let t_us = started_at.elapsed().as_micros() as u64;
                        let q = atomic_pose_prod.load().q;
                        let _ = pose_tx.try_push(PoseStamp { t_us, q });
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                PoseDriver::OrbitDps(dps) => {
                    while !stop_prod.load(Ordering::Acquire) {
                        let t_us = started_at.elapsed().as_micros() as u64;
                        let yaw_deg = dps * (t_us as f64 * 1e-6);
                        let q = Quat::from_ypr_deg(yaw_deg, 0.0, 0.0);
                        let stamp = PoseStamp { t_us, q };
                        atomic_pose_prod.store(stamp);
                        let _ = pose_tx.try_push(stamp);
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                PoseDriver::Replay(rp) => {
                    let replay_start = Instant::now();
                    while !stop_prod.load(Ordering::Acquire) {
                        let t_rel = replay_start.elapsed().as_micros() as u64;
                        let t_us = started_at.elapsed().as_micros() as u64;
                        let f = rp.at(t_rel);
                        let stamp = PoseStamp { t_us, q: f.q };
                        atomic_pose_prod.store(stamp);
                        let _ = pose_tx.try_push(stamp);
                        if rp.finished(t_rel) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
                PoseDriver::StdinJsonl => {
                    let (line_tx, line_rx) = mpsc::channel::<Option<String>>();
                    std::thread::spawn(move || {
                        let stdin = std::io::stdin();
                        let mut lock = stdin.lock();
                        let mut line = String::new();
                        loop {
                            line.clear();
                            match lock.read_line(&mut line) {
                                Ok(0) | Err(_) => {
                                    let _ = line_tx.send(None);
                                    break;
                                }
                                Ok(_) => {
                                    if line_tx.send(Some(line.clone())).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    });
                    while !stop_prod.load(Ordering::Acquire) {
                        match line_rx.recv_timeout(Duration::from_millis(20)) {
                            Ok(Some(l)) => {
                                let l = l.trim();
                                if l.is_empty() || l.starts_with('#') {
                                    continue;
                                }
                                if let Ok(mut stamp) = parse_pose_jsonl_line(l) {
                                    if stamp.t_us == 0 {
                                        stamp.t_us = started_at.elapsed().as_micros() as u64;
                                    }
                                    atomic_pose_prod.store(stamp);
                                    let _ = pose_tx.try_push(stamp);
                                }
                            }
                            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        }
                    }
                }
                PoseDriver::OpenTrackUdp { .. } => {}
                PoseDriver::Tracker(tcfg) => match tcfg.backend {
                    BackendConfig::Static {
                        yaw_deg,
                        pitch_deg,
                        roll_deg,
                    } => {
                        let q = tcfg
                            .calibration
                            .apply_fused_pose(Quat::from_ypr_deg(yaw_deg, pitch_deg, roll_deg))
                            .yaw_offset(tcfg.reference_yaw_deg);
                        let t_us = started_at.elapsed().as_micros() as u64;
                        let stamp = PoseStamp { t_us, q };
                        atomic_pose_prod.store(stamp);
                        let _ = pose_tx.try_push(stamp);
                    }
                    BackendConfig::Orbit { dps } => {
                        while !stop_prod.load(Ordering::Acquire) {
                            let t_us = started_at.elapsed().as_micros() as u64;
                            let yaw_deg = tcfg.reference_yaw_deg + dps * (t_us as f64 * 1e-6);
                            let q = Quat::from_ypr_deg(yaw_deg, 0.0, 0.0);
                            let stamp = PoseStamp { t_us, q };
                            atomic_pose_prod.store(stamp);
                            let _ = pose_tx.try_push(stamp);
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                    BackendConfig::ReplayJsonl { ref path } => {
                        if let Ok(rp) = crate::pose::ReplayPose::from_jsonl(path) {
                            let replay_start = Instant::now();
                            while !stop_prod.load(Ordering::Acquire) {
                                let t_rel = replay_start.elapsed().as_micros() as u64;
                                let t_us = started_at.elapsed().as_micros() as u64;
                                let f = rp.at(t_rel);
                                let q = tcfg
                                    .calibration
                                    .apply_fused_pose(f.q)
                                    .yaw_offset(tcfg.reference_yaw_deg);
                                let stamp = PoseStamp { t_us, q };
                                atomic_pose_prod.store(stamp);
                                let _ = pose_tx.try_push(stamp);
                                if rp.finished(t_rel) {
                                    break;
                                }
                                std::thread::sleep(Duration::from_millis(2));
                            }
                        }
                    }
                    _ => {}
                },
            }
            let delta = pose_tx.dropped_count().saturating_sub(start_dropped);
            (pose_tx, delta)
        })
    }

    fn pick_input_stream_config(
        device: &cpal::Device,
        requested_channels: Option<usize>,
        preferred_fs: f64,
    ) -> Result<cpal::SupportedStreamConfig, String> {
        let default_cfg = device.default_input_config().ok();
        let target_ch = requested_channels
            .map(|c| c.clamp(1, MAX_LIVE_SOURCES))
            .unwrap_or_else(|| {
                default_cfg
                    .as_ref()
                    .map(|c| (c.channels() as usize).clamp(1, MAX_LIVE_SOURCES))
                    .unwrap_or(2)
            });

        let fmt_rank = |f: cpal::SampleFormat| -> u8 {
            match f {
                cpal::SampleFormat::F32 => 4,
                cpal::SampleFormat::I32 => 3,
                cpal::SampleFormat::I16 => 2,
                cpal::SampleFormat::U16 => 1,
                _ => 0,
            }
        };

        let target_sr = preferred_fs.round().clamp(8_000.0, 384_000.0) as u32;
        if let Ok(ranges) = device.supported_input_configs() {
            let mut best: Option<(i64, cpal::SupportedStreamConfig)> = None;
            for r in ranges {
                let rank = fmt_rank(r.sample_format());
                if rank == 0 {
                    continue;
                }
                let ch = r.channels() as usize;
                if ch == 0 || ch > MAX_LIVE_SOURCES {
                    continue;
                }
                let min_sr = r.min_sample_rate().0;
                let max_sr = r.max_sample_rate().0;
                let chosen_sr = target_sr.clamp(min_sr, max_sr);
                let exact_ch = if ch == target_ch { 10_000i64 } else { 0 };
                let enough_ch = if ch >= target_ch { 2_000i64 } else { 0 };
                let ch_dist = -((ch as i64 - target_ch as i64).abs() * 50);
                let sr_match = if chosen_sr == target_sr { 1_000i64 } else { 0 };
                let score = exact_ch + enough_ch + ch_dist + sr_match + (rank as i64 * 100);
                let cfg = r.with_sample_rate(cpal::SampleRate(chosen_sr));
                if best.as_ref().map_or(true, |(s, _)| score > *s) {
                    best = Some((score, cfg));
                }
            }
            if let Some((_, cfg)) = best {
                return Ok(cfg);
            }
        }

        if let Some(def) = default_cfg {
            if (def.channels() as usize) <= MAX_LIVE_SOURCES && fmt_rank(def.sample_format()) > 0 {
                return Ok(def);
            }
        }
        Err("输入设备没有可用的受支持流配置（支持 F32 / I32 / I16 / U16，通道 ≤ 24）".into())
    }

    /// 独立可测的位姿驱动生命周期与热切换控制器（供 [`SpatialSession`] 持有）。
    struct PoseDriverController {
        stop_flag: Arc<AtomicBool>,
        prod_join: Option<JoinHandle<(PoseProducer, u64)>>,
        pose_tx_spare: Option<PoseProducer>,
        poses_dropped_accum: u64,
        tracker_handle: Option<TrackerHandle>,
        atomic_pose: Arc<AtomicPose>,
        save_cal_on_exit: Option<String>,
        started_at: Instant,
    }

    impl PoseDriverController {
        fn start(
            driver: PoseDriver,
            pose_tx: PoseProducer,
            atomic_pose: Arc<AtomicPose>,
            started_at: Instant,
        ) -> Result<Self, String> {
            let prepared = prepare_streaming_tracker(&driver, &atomic_pose)?;
            let (preopened_tracker, tracker_handle, save_cal_on_exit) = match prepared {
                Some(p) => (Some((p.backend, p.proc)), Some(p.handle), p.save_cal_on_exit),
                None => (None, None, None),
            };
            let stop_flag = Arc::new(AtomicBool::new(false));
            let prod_join = spawn_pose_producer(
                driver,
                preopened_tracker,
                pose_tx,
                Arc::clone(&stop_flag),
                Arc::clone(&atomic_pose),
                started_at,
            );
            Ok(Self {
                stop_flag,
                prod_join: Some(prod_join),
                pose_tx_spare: None,
                poses_dropped_accum: 0,
                tracker_handle,
                atomic_pose,
                save_cal_on_exit,
                started_at,
            })
        }

        /// 先释放旧驱动占用的独占资源（UDP 端口 / 串口句柄）并回收 `PoseProducer`，再打开新驱动；
        /// 若新驱动打开失败，自动回退拉起 `External` 驱动保持会话存活与后续可切换，同时返回 `Err`。
        fn switch(&mut self, driver: PoseDriver) -> Result<(), String> {
            // 1. 先停并等待旧生产者线程退出，彻底释放独占端口/串口句柄
            self.stop_flag.store(true, Ordering::Release);
            let mut old_panicked = false;
            if let Some(j) = self.prod_join.take() {
                match j.join() {
                    Ok((tx, dropped)) => {
                        self.poses_dropped_accum =
                            self.poses_dropped_accum.saturating_add(dropped);
                        self.pose_tx_spare = Some(tx);
                    }
                    Err(_) => {
                        old_panicked = true;
                    }
                }
            }
            if let (Some(path), Some(handle)) = (&self.save_cal_on_exit, &self.tracker_handle) {
                let snap = handle.snapshot();
                let _ = snap.calibration.to_json_file(path);
            }
            self.tracker_handle = None;
            self.save_cal_on_exit = None;
            // 始终复位为全新未停机标志，杜绝异常路径遗留 `stop_flag == true`
            self.stop_flag = Arc::new(AtomicBool::new(false));

            if old_panicked {
                return Err("旧位姿生产者线程异常退出，位姿通道句柄不可恢复".into());
            }
            let Some(pose_tx) = self.pose_tx_spare.take() else {
                return Err("无法回收位姿通道生产者句柄（通道已关闭或先前异常退出）".into());
            };

            // 2. 在旧资源完全释放后打开新后端；若失败则回退 `External` 保持会话活性
            let prepared = match prepare_streaming_tracker(&driver, &self.atomic_pose) {
                Ok(p) => p,
                Err(e) => {
                    let fallback_stop = Arc::new(AtomicBool::new(false));
                    self.stop_flag = Arc::clone(&fallback_stop);
                    self.prod_join = Some(spawn_pose_producer(
                        PoseDriver::External,
                        None,
                        pose_tx,
                        fallback_stop,
                        Arc::clone(&self.atomic_pose),
                        self.started_at,
                    ));
                    return Err(e);
                }
            };

            // 3. 拉起新生产者线程（沿用同一个 `atomic_pose` 与 `started_at` 时基）
            let (preopened_tracker, new_handle, new_save_cal) = match prepared {
                Some(p) => (Some((p.backend, p.proc)), Some(p.handle), p.save_cal_on_exit),
                None => (None, None, None),
            };
            self.tracker_handle = new_handle;
            self.save_cal_on_exit = new_save_cal;
            let new_stop = Arc::new(AtomicBool::new(false));
            self.stop_flag = Arc::clone(&new_stop);
            self.prod_join = Some(spawn_pose_producer(
                driver,
                preopened_tracker,
                pose_tx,
                new_stop,
                Arc::clone(&self.atomic_pose),
                self.started_at,
            ));
            Ok(())
        }

        fn shutdown(&mut self) -> u64 {
            self.stop_flag.store(true, Ordering::Release);
            if let Some(j) = self.prod_join.take() {
                if let Ok((tx, dropped)) = j.join() {
                    self.poses_dropped_accum = self.poses_dropped_accum.saturating_add(dropped);
                    self.pose_tx_spare = Some(tx);
                }
            }
            if let (Some(path), Some(handle)) = (&self.save_cal_on_exit, &self.tracker_handle) {
                let snap = handle.snapshot();
                let _ = snap.calibration.to_json_file(path);
            }
            self.poses_dropped_accum
        }
    }

    /// 面向 GUI 的非阻塞实时空间音频会话句柄。
    ///
    /// 持有 `cpal::Stream`（输出 + 可选实时多声道输入）、位姿生产者线程与后台场景重建线程；
    /// 销毁时自动停流、安全回收后台线程并按配置保存标定档案。
    pub struct SpatialSession {
        device_name: String,
        device_fs: f64,
        engine_fs: f64,
        channels: usize,
        stream: Option<cpal::Stream>,
        input_stream: Option<cpal::Stream>,
        live_input_tx: LiveInputSwapTx,
        live_input_stats: Option<Arc<LiveInputStats>>,
        _input_err_count: Arc<AtomicU64>,
        pose_driver: PoseDriverController,
        rebuild_worker: SceneRebuildWorker,
        controls: Arc<RealtimeControls>,
        stats: Arc<RealtimeStats>,
        atomic_pose: Arc<AtomicPose>,
        started_at: Instant,
        _stream_err_count: Arc<AtomicU64>,
    }

    impl SpatialSession {
        /// 打开音频设备、启动头追与后台重建线程并立即返回非阻塞会话句柄（默认启用 [`RenderProfile::adaptive`]）。
        pub fn start(cfg: SpatialSessionConfig) -> Result<Self, String> {
            Self::start_with_profile(cfg, None)
        }

        /// 打开音频设备并可选指定显式 [`RenderProfile`]（`None` 时按声源数自动采用 [`RenderProfile::adaptive`]）。
        pub fn start_with_profile(
            cfg: SpatialSessionConfig,
            profile: Option<RenderProfile>,
        ) -> Result<Self, String> {
            let n_src = cfg.initial_scene.sources.len();
            if n_src == 0 || n_src > MAX_LIVE_SOURCES {
                return Err(format!(
                    "初始场景声源数 {n_src} 超出实时支持范围 [1, {MAX_LIVE_SOURCES}]"
                ));
            }
            let block = cfg.block.max(16);
            let (device, device_fs, channels) =
                select_output_device(cfg.device_name.as_deref())?;
            let device_name = device.name().unwrap_or_else(|_| "<unknown>".into());
            let supported = device
                .default_output_config()
                .map_err(|e| format!("读取设备配置失败: {e}"))?;

            // 当设备运行在高采样率（如 96 / 192 kHz）时，内部声学 DSP 恒定运行在原生 48 kHz
            // （避免 4× FDN/LR4 与 4× HRIR 长度压爆实时回调 CPU），仅在回调末端零分配 16 抽头升采样至设备采样率。
            let engine_fs = if device_fs > 50_000.0 {
                48_000.0
            } else {
                device_fs
            };

            // 一次性按内部引擎采样率重采样 HRTF，供初始引擎与后续热重建共享
            let hrtf_at_fs = if (cfg.hrtf.fs as f64 - engine_fs).abs() > 0.5 {
                Arc::new(cfg.hrtf.resample_to(engine_fs as f32))
            } else {
                Arc::clone(&cfg.hrtf)
            };

            let mut init_dirs = cfg.source_directivities;
            if init_dirs.len() != n_src {
                init_dirs.resize_with(n_src, || (Directivity::omni(), [1.0, 0.0, 0.0]));
            }
            let mut init_dsp = cfg.source_dsp;
            if init_dsp.len() != n_src {
                init_dsp.resize_with(n_src, SourceDspSpec::bypass);
            }
            let dir_refs: Vec<(&Directivity, [f64; 3])> =
                init_dirs.iter().map(|(d, aim)| (d, *aim)).collect();

            let init_cache = crate::engine::RoomAcousticsCache::new(&cfg.bundle)?;
            let init_profile = profile.unwrap_or_else(|| RenderProfile::adaptive(n_src));
            let engine = MultiSourceEngine::new_with_cache_dsp_pose_and_profile(
                &cfg.bundle,
                &init_cache,
                &cfg.initial_scene,
                &hrtf_at_fs,
                engine_fs,
                block,
                &dir_refs,
                &init_dsp,
                cfg.realtime.initial_pose,
                init_profile,
            )?;

            let mut tracks_pcm: Vec<Vec<f32>> = cfg
                .tracks
                .iter()
                .map(|t| resample_mono(&t.samples, t.fs, engine_fs))
                .collect();
            if tracks_pcm.is_empty() {
                tracks_pcm.push(Vec::new());
            }

            let (pose_tx, pose_rx) = pose_channel(1024);
            let (swap_tx, swap_rx) = engine_swap_channel();
            let (live_input_tx, live_input_rx) = live_input_swap_channel();
            let stats = RealtimeStats::new();
            let controls = RealtimeControls::new(cfg.realtime.gain, cfg.realtime.looping);

            let atomic_pose = Arc::new(AtomicPose::new(PoseStamp {
                t_us: 0,
                q: cfg.realtime.initial_pose,
            }));

            let started_at = Instant::now();
            // 若为流式 Tracker 后端，先打开硬件/文件/UDP 端口以确保错误立刻返回
            let pose_driver = PoseDriverController::start(
                cfg.driver,
                pose_tx,
                Arc::clone(&atomic_pose),
                started_at,
            )?;

            let mut cb = RealtimeCallback::new_live_with_output_fs(
                AudioEngine::Multi(engine),
                pose_rx,
                tracks_pcm,
                cfg.realtime.clone(),
                Arc::clone(&stats),
                Arc::clone(&controls),
                Some(swap_rx),
                device_fs,
            )
            .with_live_input_rx(live_input_rx);

            let stream_cfg = cpal::StreamConfig {
                channels: supported.channels(),
                sample_rate: supported.sample_rate(),
                buffer_size: cpal::BufferSize::Default,
            };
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
                    // Linux ALSA / 部分 USB DAC 硬件输出格式支持（保持零堆分配）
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

            let rebuild_worker = SceneRebuildWorker::spawn_with_dsp_pose_and_profile(
                cfg.bundle,
                hrtf_at_fs,
                cfg.initial_scene,
                init_dirs,
                init_dsp,
                engine_fs,
                block,
                swap_tx,
                Some(Arc::clone(&atomic_pose)),
                profile,
            );

            stream
                .play()
                .map_err(|e| format!("启动音频输出流失败: {e}"))?;

            Ok(Self {
                device_name,
                device_fs,
                engine_fs,
                channels,
                stream: Some(stream),
                input_stream: None,
                live_input_tx,
                live_input_stats: None,
                _input_err_count: Arc::new(AtomicU64::new(0)),
                pose_driver,
                rebuild_worker,
                controls,
                stats,
                atomic_pose,
                started_at,
                _stream_err_count: err_count,
            })
        }

        /// 启动或切换外置虚拟声卡/多声道音频设备实时捕获（经无锁 SPSC 环 + PI-ASRC 送入运行中回调，零中断）。
        pub fn start_live_input(
            &mut self,
            device_name: Option<&str>,
            requested_channels: Option<usize>,
        ) -> Result<InputDeviceInfo, String> {
            let (device, mut info) = select_input_device(device_name)?;
            let supported =
                pick_input_stream_config(&device, requested_channels, self.engine_fs)?;
            let in_ch = (supported.channels() as usize).clamp(1, MAX_LIVE_SOURCES);
            let in_fs = supported.sample_rate().0 as f64;

            let (mut producer, consumer) = live_input_channel(in_ch, in_fs, self.engine_fs)?;
            let in_stats = Arc::clone(consumer.stats());

            let in_stream_cfg = cpal::StreamConfig {
                channels: supported.channels(),
                sample_rate: supported.sample_rate(),
                buffer_size: cpal::BufferSize::Default,
            };
            let in_err_count = Arc::new(AtomicU64::new(0));
            let in_err_cb = Arc::clone(&in_err_count);
            let err_fn = move |_err: cpal::StreamError| {
                in_err_cb.fetch_add(1, Ordering::Release);
            };

            let in_stream = match supported.sample_format() {
                cpal::SampleFormat::F32 => device
                    .build_input_stream(
                        &in_stream_cfg,
                        move |data: &[f32], _: &cpal::InputCallbackInfo| {
                            producer.push_interleaved(data);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 F32 输入音频流失败: {e}"))?,
                cpal::SampleFormat::I16 => device
                    .build_input_stream(
                        &in_stream_cfg,
                        move |data: &[i16], _: &cpal::InputCallbackInfo| {
                            producer.push_interleaved_converted(data, |s| s as f32 / 32768.0);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 I16 输入音频流失败: {e}"))?,
                cpal::SampleFormat::U16 => device
                    .build_input_stream(
                        &in_stream_cfg,
                        move |data: &[u16], _: &cpal::InputCallbackInfo| {
                            producer.push_interleaved_converted(data, |s| {
                                (s as f32 / 32767.5) - 1.0
                            });
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 U16 输入音频流失败: {e}"))?,
                cpal::SampleFormat::I32 => device
                    .build_input_stream(
                        &in_stream_cfg,
                        move |data: &[i32], _: &cpal::InputCallbackInfo| {
                            producer.push_interleaved_converted(data, |s| {
                                (s as f64 / 2_147_483_648.0) as f32
                            });
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("建立 I32 输入音频流失败: {e}"))?,
                other => {
                    return Err(format!("不支持的输入设备采样格式: {other:?}"));
                }
            };

            // 先停旧输入流再无锁挂接新消费者并启动新输入流
            self.stop_live_input();
            self.live_input_tx.attach(consumer);
            self.controls.set_live_input_enabled(true);
            if let Err(e) = in_stream.play() {
                self.controls.set_live_input_enabled(false);
                self.live_input_tx.detach();
                in_stats.active.store(false, Ordering::Release);
                return Err(format!("启动音频输入流失败: {e}"));
            }
            self.input_stream = Some(in_stream);
            self.live_input_stats = Some(in_stats);
            self._input_err_count = in_err_count;
            info.default_fs = in_fs;
            Ok(info)
        }

        /// 停止实时音频捕获输入并无缝回退至音轨播放模式（不中断输出流）。
        pub fn stop_live_input(&mut self) {
            self.controls.set_live_input_enabled(false);
            drop(self.input_stream.take());
            if let Some(st) = self.live_input_stats.take() {
                st.active.store(false, Ordering::Release);
            }
            self.live_input_tx.detach();
            self.live_input_tx.reclaim_garbage();
        }

        /// 获取当前运行中实时输入的无锁遥测句柄（未启用实时输入时返回 `None`）。
        pub fn live_input_stats(&self) -> Option<Arc<LiveInputStats>> {
            self.live_input_stats.clone()
        }

        /// 设置第 `src_idx` 个房间声源绑定的实时输入通道（`None` 静音/解绑）。
        pub fn set_channel_route(&self, src_idx: usize, input_ch: Option<u8>) {
            self.controls.set_channel_route(src_idx, input_ch);
        }

        /// 查询第 `src_idx` 个房间声源当前绑定的实时输入通道。
        pub fn channel_route(&self, src_idx: usize) -> Option<u8> {
            self.controls.channel_route(src_idx)
        }

        /// 运行期热切换头追驱动（`External` / `Rp2040Serial` / `OpenTrackUdp` / `Tracker` 等），
        /// 全程不重启音频输出流：先停止旧驱动释放独占端口/串口，再打开新驱动；
        /// 若新驱动打开失败，自动回退至 `External` 驱动保持会话存活并可继续切换。
        pub fn switch_pose_driver(&mut self, driver: PoseDriver) -> Result<(), String> {
            self.pose_driver.switch(driver)
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        pub fn device_fs(&self) -> f64 {
            self.device_fs
        }

        pub fn engine_fs(&self) -> f64 {
            self.engine_fs
        }

        pub fn last_rebuild_ms(&self) -> f64 {
            self.rebuild_worker.last_rebuild_us() as f64 * 1e-3
        }

        /// 返回后台房间缓存按声源坐标索引的 `SideAnalyzer` 累计 `(hits, misses)` 快照。
        pub fn side_cache_stats(&self) -> (u64, u64) {
            self.rebuild_worker.side_cache_stats()
        }

        pub fn channels(&self) -> usize {
            self.channels
        }

        pub fn set_playing(&self, playing: bool) {
            self.controls.set_playing(playing);
        }

        pub fn is_playing(&self) -> bool {
            self.controls.is_playing()
        }

        pub fn set_looping(&self, looping: bool) {
            self.controls.set_looping(looping);
        }

        pub fn set_master_gain_db(&self, gain_db: f32) {
            self.controls.set_master_gain_db(gain_db);
        }

        pub fn set_source_gain_db(&self, src_idx: usize, gain_db: f32) {
            self.controls.set_source_gain_db(src_idx, gain_db);
        }

        pub fn set_source_mute(&self, src_idx: usize, muted: bool) {
            self.controls.set_source_mute(src_idx, muted);
        }

        pub fn seek_sec(&self, sec: f64) {
            let sample = (sec.max(0.0) * self.engine_fs).round() as usize;
            self.controls.request_seek_sample(sample);
        }

        /// 触发一次 0.45 s 物理单声道 440 Hz 自检纯音（`right_channel = false` 仅 Ch0 左，`true` 仅 Ch1 右）。
        pub fn trigger_channel_ping(&self, right_channel: bool) {
            self.controls.trigger_channel_ping(right_channel);
        }

        /// 非阻塞提交新听点/声源场景，后台重建并以等功率交叉淡变无缝切换。
        pub fn request_scene_update(
            &self,
            scene: Scene,
            directivities: Option<Vec<(Directivity, [f64; 3])>>,
        ) -> Result<(), String> {
            self.rebuild_worker
                .request(SceneUpdateRequest::scene_only(scene, directivities))
        }

        /// 非阻塞提交新听点/声源场景并指定早期+模态交叉淡化时长（秒，如漫游时用 `0.120`）。
        pub fn request_scene_update_with_crossfade(
            &self,
            scene: Scene,
            directivities: Option<Vec<(Directivity, [f64; 3])>>,
            crossfade_s: f64,
        ) -> Result<(), String> {
            let mut req = SceneUpdateRequest::scene_only(scene, directivities);
            req.crossfade_s = crossfade_s;
            self.rebuild_worker.request(req)
        }

        /// 零锁写入最新 RART 世界系听者位置（米），每音频块（2.67 ms）连续更新直达声距离衰减与双耳方位。
        #[inline]
        pub fn set_listener_position(&self, pos_rart: [f64; 3]) {
            self.controls.set_listener_pos(pos_rart);
        }

        /// 非阻塞提交新音轨列表（后台重采样并无缝淡变切换）。
        pub fn request_tracks_update(&self, tracks: Vec<TrackAudio>) -> Result<(), String> {
            self.rebuild_worker
                .request(SceneUpdateRequest::tracks_only(tracks))
        }

        /// 非阻塞提交完整场景/音轨热更新请求。
        pub fn request_full_update(&self, req: SceneUpdateRequest) -> Result<(), String> {
            self.rebuild_worker.request(req)
        }

        pub fn tracker(&self) -> Option<&TrackerHandle> {
            self.pose_driver.tracker_handle.as_ref()
        }

        /// 获取当前活跃流式头追后端的线程安全控制与遥测句柄（`tracker()` 的显式别名）。
        pub fn tracker_handle(&self) -> Option<&TrackerHandle> {
            self.pose_driver.tracker_handle.as_ref()
        }

        /// 零锁读取最新头追位姿四元数（供 Bevy 每帧驱动 3D 相机）。
        #[inline]
        pub fn latest_pose(&self) -> PoseStamp {
            self.atomic_pose.load()
        }

        /// 外部位姿写入（在 `PoseDriver::External` 模式下供 Bevy 鼠标环视/相机朝向实时驱动双耳 HRTF）。
        #[inline]
        pub fn set_external_pose(&self, q: Quat) {
            let t_us = self.started_at.elapsed().as_micros() as u64;
            self.atomic_pose.store(PoseStamp {
                t_us,
                q: q.normalize(),
            });
        }

        pub fn atomic_pose(&self) -> Arc<AtomicPose> {
            Arc::clone(&self.atomic_pose)
        }

        pub fn controls(&self) -> &Arc<RealtimeControls> {
            &self.controls
        }

        pub fn stats(&self) -> &Arc<RealtimeStats> {
            &self.stats
        }

        pub fn rebuilds_completed(&self) -> u64 {
            self.rebuild_worker.rebuilds_completed()
        }

        pub fn last_rebuild_error(&self) -> Option<String> {
            self.rebuild_worker.last_error()
        }

        fn shutdown_inner(&mut self) -> u64 {
            self.stop_live_input();
            drop(self.stream.take());
            let dropped = self.pose_driver.shutdown();
            self.rebuild_worker.shutdown();
            dropped
        }

        /// 优雅停止实时会话并返回本次播放汇总统计。
        pub fn stop(mut self) -> PlaySummary {
            let poses_dropped = self.shutdown_inner();
            let tracker_snapshot = self.pose_driver.tracker_handle.as_ref().map(|h| h.snapshot());
            PlaySummary {
                device_name: self.device_name.clone(),
                device_fs: self.device_fs,
                channels: self.channels,
                blocks_rendered: self.stats.blocks_rendered.load(Ordering::Relaxed),
                frames_written: self.stats.frames_written.load(Ordering::Relaxed),
                poses_consumed: self.stats.poses_consumed.load(Ordering::Relaxed),
                poses_dropped,
                ir_updates: self.stats.ir_updates.load(Ordering::Relaxed),
                max_callback_us: self.stats.max_callback_us.load(Ordering::Relaxed),
                peak_dbfs: self.stats.peak_dbfs(),
                clipped_samples: self.stats.clipped_samples.load(Ordering::Relaxed),
                elapsed_s: self.started_at.elapsed().as_secs_f64(),
                tracker_snapshot,
            }
        }
    }

    impl Drop for SpatialSession {
        fn drop(&mut self) {
            let _ = self.shutdown_inner();
        }
    }

    #[cfg(test)]
    mod tests {
        use std::net::UdpSocket;

        use super::*;

        fn send_opentrack_ypr(target: &str, yaw_ot: f64, pitch_ot: f64, roll_ot: f64) {
            let vals = [0.0f64, 0.0, 0.0, yaw_ot, pitch_ot, roll_ot];
            let mut pkt = [0u8; 48];
            for (i, v) in vals.iter().enumerate() {
                pkt[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            let sender = UdpSocket::bind("127.0.0.1:0").expect("bind UDP sender");
            for _ in 0..5 {
                sender.send_to(&pkt, target).expect("send UDP packet");
                std::thread::sleep(Duration::from_millis(4));
            }
        }

        #[test]
        fn switch_pose_driver_rebinds_opentrack_udp_same_port_and_recovers_on_error() {
            // 申请一个空闲本地端口，随即释放供 OpenTrackUdp 绑定
            let addr = {
                let probe = UdpSocket::bind("127.0.0.1:0").expect("probe ephemeral port");
                probe.local_addr().unwrap().to_string()
            };

            let (pose_tx, _pose_rx) = pose_channel(256);
            let atomic_pose = Arc::new(AtomicPose::default());
            let mut ctrl = PoseDriverController::start(
                PoseDriver::OpenTrackUdp {
                    bind_addr: addr.clone(),
                    config: None,
                },
                pose_tx,
                Arc::clone(&atomic_pose),
                Instant::now(),
            )
            .expect("start OpenTrackUdp on ephemeral port");

            // 1) 首轮接收 yaw_ot = -25° ⇒ RART yaw = +25°
            send_opentrack_ypr(&addr, -25.0, 0.0, 0.0);
            let deadline = Instant::now() + Duration::from_secs(2);
            while (atomic_pose.load().q.to_ypr_deg().0 - 25.0).abs() > 0.2
                && Instant::now() < deadline
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(
                (atomic_pose.load().q.to_ypr_deg().0 - 25.0).abs() < 0.2,
                "初始 OpenTrack 应收到 +25°，实得 {:?}",
                atomic_pose.load().q.to_ypr_deg()
            );

            // 2) [M1] 在同一 UDP 端口上热切换至 OpenTrackUdp ⇒ 必须先停旧线程释放端口，再绑定成功
            ctrl.switch(PoseDriver::OpenTrackUdp {
                bind_addr: addr.clone(),
                config: None,
            })
            .expect("re-binding OpenTrackUdp on the exact same port must succeed");

            send_opentrack_ypr(&addr, 40.0, 0.0, 0.0); // yaw_ot = +40° ⇒ RART yaw = -40°
            let deadline2 = Instant::now() + Duration::from_secs(2);
            while (atomic_pose.load().q.to_ypr_deg().0 + 40.0).abs() > 0.2
                && Instant::now() < deadline2
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(
                (atomic_pose.load().q.to_ypr_deg().0 + 40.0).abs() < 0.2,
                "同端口重绑 OpenTrack 后应收到 -40°，实得 {:?}",
                atomic_pose.load().q.to_ypr_deg()
            );

            // 3) 打开失败时必须返回 Err 且自动回退 External 保持会话存活与后续可再次切换
            let err = ctrl.switch(PoseDriver::OpenTrackUdp {
                bind_addr: "invalid-host-that-cannot-bind:99999".into(),
                config: None,
            });
            assert!(err.is_err(), "非法绑定地址应返回 Err");
            assert!(
                !ctrl.stop_flag.load(Ordering::Acquire) && ctrl.prod_join.is_some(),
                "失败后应回退至活跃 External 生产者而不遗留停机态"
            );

            // 4) 从回退态再次切回原 UDP 端口仍可正常工作
            ctrl.switch(PoseDriver::OpenTrackUdp {
                bind_addr: addr.clone(),
                config: None,
            })
            .expect("should recover cleanly from External fallback back to OpenTrackUdp");
            ctrl.shutdown();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod worker_tests {
    use std::collections::BTreeMap;
    use std::time::{Duration, Instant};

    use rart_core::bundle::{
        Bundle, Geometry, Manifest, Material, Materials, Poles, Topology, FORMAT_VERSION,
    };

    use super::*;
    use crate::realtime::engine_swap_channel;
    use crate::scene::Source;

    fn test_box_bundle() -> Bundle {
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
                generator: "session_worker_tests".into(),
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

    fn wait_rebuilds(worker: &SceneRebuildWorker, want: u64) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while worker.rebuilds_completed() < want && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            worker.rebuilds_completed(),
            want,
            "timeout waiting for rebuild {want}, last_error={:?}",
            worker.last_error()
        );
    }

    #[test]
    fn rebuild_worker_exposes_side_cache_stats_across_moves_and_drags() {
        let bundle = Arc::new(test_box_bundle());
        let hrtf = Arc::new(
            Map::parse(include_bytes!("../tests/assets/sadie2_d1_az30_el15.sahrf"))
                .expect("HRTF fixture"),
        );
        let scene0 = Scene {
            listener: [2.0, 1.5, 1.2],
            sources: vec![
                Source { name: "L".into(), pos: [3.0, 2.2, 1.2], gain_db: 0.0 },
                Source { name: "R".into(), pos: [3.0, 0.8, 1.2], gain_db: 0.0 },
            ],
        };
        let (swap_tx, _swap_rx) = engine_swap_channel();
        let mut worker = SceneRebuildWorker::spawn(
            bundle,
            hrtf,
            scene0.clone(),
            vec![],
            48_000.0,
            128,
            swap_tx,
        );
        assert_eq!(worker.side_cache_stats(), (0, 0));

        // 1) 首次重建：2 声源全部未命中缓存 → (0, 2)
        worker
            .request(SceneUpdateRequest::scene_only(scene0.clone(), None))
            .unwrap();
        wait_rebuilds(&worker, 1);
        assert_eq!(worker.side_cache_stats(), (0, 2));

        // 2) 仅移动听者：2 声源全部命中缓存 → (2, 2)
        let mut scene1 = scene0.clone();
        scene1.listener = [1.8, 1.6, 1.2];
        worker
            .request(SceneUpdateRequest::scene_only(scene1, None))
            .unwrap();
        wait_rebuilds(&worker, 2);
        assert_eq!(worker.side_cache_stats(), (2, 2));

        // 3) 仅拖动右声源：左声源命中 (+1 hit)，右声源重算 (+1 miss) → (3, 3)
        let mut scene2 = scene0;
        scene2.sources[1].pos = [3.0, 0.6, 1.3];
        worker
            .request(SceneUpdateRequest::scene_only(scene2, None))
            .unwrap();
        wait_rebuilds(&worker, 3);
        assert_eq!(worker.side_cache_stats(), (3, 3));

        worker.shutdown();
    }
}
