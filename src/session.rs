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

use crate::engine::{MultiSourceEngine, RoomAcousticsCache};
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
        let (req_tx, req_rx) = mpsc::channel::<SceneUpdateRequest>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_w = Arc::clone(&stop);
        let rebuilds_completed = Arc::new(AtomicU64::new(0));
        let rebuilds_w = Arc::clone(&rebuilds_completed);
        let last_rebuild_us = Arc::new(AtomicU64::new(0));
        #[cfg(not(target_arch = "wasm32"))]
        let last_rebuild_w = Arc::clone(&last_rebuild_us);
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
                last_err_w,
                atomic_pose,
            );
        });

        Self {
            req_tx,
            stop,
            rebuilds_completed,
            last_rebuild_us,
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
    last_error: Arc<Mutex<Option<String>>>,
    atomic_pose: Option<Arc<AtomicPose>>,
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
        #[cfg(not(target_arch = "wasm32"))]
        let t_rebuild = std::time::Instant::now();
        let build_res = if let Some(ref cache) = room_cache {
            MultiSourceEngine::new_with_cache_dsp_and_pose(
                &bundle,
                cache,
                &cur_scene,
                &hrtf_at_fs,
                fs,
                block,
                &dir_refs,
                &cur_dsp,
                init_q,
            )
        } else {
            MultiSourceEngine::new_with_sources_and_dsp(
                &bundle,
                &cur_scene,
                &hrtf_at_fs,
                fs,
                block,
                &dir_refs,
                &cur_dsp,
            )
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
                #[cfg(not(target_arch = "wasm32"))]
                last_rebuild_us.store(t_rebuild.elapsed().as_micros() as u64, Ordering::Release);
                rebuilds_completed.fetch_add(1, Ordering::Release);
                set_err(&last_error, None);
            }
            Err(e) => {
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
    use std::sync::Arc;
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use cpal::traits::{DeviceTrait, StreamTrait};
    use rart_core::bundle::Bundle;
    use rart_core::hrtf::Map;
    use rart_core::pose::math::Quat;
    use rart_core::render::directivity::Directivity;
    use rart_core::render::split::SourceDspSpec;
    use rart_core::runtime::{pose_channel, PoseStamp};

    use super::{SceneRebuildWorker, SceneUpdateRequest, TrackAudio};
    use crate::engine::MultiSourceEngine;
    use crate::pose::PoseSource;
    use crate::realtime::cpal_out::{select_output_device, PlaySummary};
    use crate::realtime::{
        engine_swap_channel, parse_pose_jsonl_line, resample_mono, AudioEngine, PoseDriver,
        RealtimeCallback, RealtimeConfig, RealtimeControls, RealtimeStats, MAX_LIVE_SOURCES,
    };
    use crate::scene::Scene;
    use crate::tracker::{AtomicPose, BackendConfig, TrackerHandle, TrackerProcessor};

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
        /// 位姿驱动源（静止 / 旋转 / 回放 / RP2040 串口 / 开放 JSONL 等）。
        pub driver: PoseDriver,
    }

    /// 面向 GUI 的非阻塞实时空间音频会话句柄。
    ///
    /// 持有 `cpal::Stream`、位姿生产者线程与后台场景重建线程；
    /// 销毁时自动停流、安全回收后台线程并按配置保存标定档案。
    pub struct SpatialSession {
        device_name: String,
        device_fs: f64,
        engine_fs: f64,
        channels: usize,
        stream: Option<cpal::Stream>,
        stop_flag: Arc<AtomicBool>,
        prod_join: Option<JoinHandle<u64>>,
        rebuild_worker: SceneRebuildWorker,
        controls: Arc<RealtimeControls>,
        stats: Arc<RealtimeStats>,
        tracker_handle: Option<TrackerHandle>,
        atomic_pose: Arc<AtomicPose>,
        save_cal_on_exit: Option<String>,
        started_at: Instant,
        _stream_err_count: Arc<AtomicU64>,
    }

    impl SpatialSession {
        /// 打开音频设备、启动头追与后台重建线程并立即返回非阻塞会话句柄。
        pub fn start(cfg: SpatialSessionConfig) -> Result<Self, String> {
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
            let engine = MultiSourceEngine::new_with_cache_dsp_and_pose(
                &cfg.bundle,
                &init_cache,
                &cfg.initial_scene,
                &hrtf_at_fs,
                engine_fs,
                block,
                &dir_refs,
                &init_dsp,
                cfg.realtime.initial_pose,
            )?;

            let mut tracks_pcm: Vec<Vec<f32>> = cfg
                .tracks
                .iter()
                .map(|t| resample_mono(&t.samples, t.fs, engine_fs))
                .collect();
            if tracks_pcm.is_empty() {
                tracks_pcm.push(Vec::new());
            }

            let (mut pose_tx, pose_rx) = pose_channel(1024);
            let (swap_tx, swap_rx) = engine_swap_channel();
            let stats = RealtimeStats::new();
            let controls = RealtimeControls::new(cfg.realtime.gain, cfg.realtime.looping);

            // 若为流式 Tracker 后端，先打开硬件/文件以确保错误立刻返回
            let preopened_tracker = match &cfg.driver {
                PoseDriver::Tracker(tcfg) => match &tcfg.backend {
                    BackendConfig::Rp2040Serial { .. }
                    | BackendConfig::Rp2040Bin { .. }
                    | BackendConfig::JsonlStdin => {
                        let backend = crate::imu_serial::open_backend(&tcfg.backend)?;
                        let (proc, handle) = TrackerProcessor::new(tcfg.clone());
                        Some((backend, proc, handle))
                    }
                    _ => None,
                },
                _ => None,
            };
            let save_cal_on_exit = match &cfg.driver {
                PoseDriver::Tracker(tcfg) => tcfg.save_calibration_on_exit.clone(),
                _ => None,
            };
            let tracker_handle = preopened_tracker.as_ref().map(|(_, _, h)| h.clone());
            let atomic_pose = tracker_handle
                .as_ref()
                .map(|h| h.atomic_pose())
                .unwrap_or_else(|| {
                    Arc::new(AtomicPose::new(PoseStamp {
                        t_us: 0,
                        q: cfg.realtime.initial_pose,
                    }))
                });

            let mut cb = RealtimeCallback::new_live_with_output_fs(
                AudioEngine::Multi(engine),
                pose_rx,
                tracks_pcm,
                cfg.realtime.clone(),
                Arc::clone(&stats),
                Arc::clone(&controls),
                Some(swap_rx),
                device_fs,
            );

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

            let rebuild_worker = SceneRebuildWorker::spawn_with_dsp_and_pose(
                cfg.bundle,
                hrtf_at_fs,
                cfg.initial_scene,
                init_dirs,
                init_dsp,
                engine_fs,
                block,
                swap_tx,
                Some(Arc::clone(&atomic_pose)),
            );

            let stop_flag = Arc::new(AtomicBool::new(false));
            let stop_prod = Arc::clone(&stop_flag);
            let atomic_pose_prod = Arc::clone(&atomic_pose);
            let started_at = Instant::now();
            let driver = cfg.driver;

            let prod_join = std::thread::spawn(move || {
                if let Some((mut backend, mut proc, _handle)) = preopened_tracker {
                    let mut events = Vec::with_capacity(64);
                    let mut last_event_at = Instant::now();
                    while !stop_prod.load(Ordering::Acquire) {
                        events.clear();
                        match backend.poll(Duration::from_millis(50), &mut events) {
                            Ok(false) => break,
                            Ok(true) => {
                                if events.is_empty() {
                                    let silence_ms = last_event_at.elapsed().as_secs_f64() * 1e3;
                                    let _ = proc.tick_silence(silence_ms);
                                } else {
                                    last_event_at = Instant::now();
                                    for ev in events.drain(..) {
                                        if let Some(stamp) = proc.process_event(ev) {
                                            let _ = pose_tx.try_push(stamp);
                                        }
                                    }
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
                        let stamp = PoseStamp { t_us: 0, q };
                        atomic_pose_prod.store(stamp);
                        let _ = pose_tx.try_push(stamp);
                        pose_tx.dropped_count()
                    }
                    PoseDriver::External => {
                        while !stop_prod.load(Ordering::Acquire) {
                            let t_us = started_at.elapsed().as_micros() as u64;
                            let q = atomic_pose_prod.load().q;
                            let _ = pose_tx.try_push(PoseStamp { t_us, q });
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        pose_tx.dropped_count()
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
                        pose_tx.dropped_count()
                    }
                    PoseDriver::Replay(rp) => {
                        while !stop_prod.load(Ordering::Acquire) {
                            let t_us = started_at.elapsed().as_micros() as u64;
                            let f = rp.at(t_us);
                            let stamp = PoseStamp { t_us, q: f.q };
                            atomic_pose_prod.store(stamp);
                            let _ = pose_tx.try_push(stamp);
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
                                    stamp.t_us = started_at.elapsed().as_micros() as u64;
                                }
                                atomic_pose_prod.store(stamp);
                                let _ = pose_tx.try_push(stamp);
                            }
                        }
                        pose_tx.dropped_count()
                    }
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
                            let stamp = PoseStamp { t_us: 0, q };
                            atomic_pose_prod.store(stamp);
                            let _ = pose_tx.try_push(stamp);
                            pose_tx.dropped_count()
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
                            pose_tx.dropped_count()
                        }
                        BackendConfig::ReplayJsonl { ref path } => {
                            if let Ok(rp) = crate::pose::ReplayPose::from_jsonl(path) {
                                while !stop_prod.load(Ordering::Acquire) {
                                    let t_us = started_at.elapsed().as_micros() as u64;
                                    let f = rp.at(t_us);
                                    let q = tcfg
                                        .calibration
                                        .apply_fused_pose(f.q)
                                        .yaw_offset(tcfg.reference_yaw_deg);
                                    let stamp = PoseStamp { t_us, q };
                                    atomic_pose_prod.store(stamp);
                                    let _ = pose_tx.try_push(stamp);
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

            stream
                .play()
                .map_err(|e| format!("启动音频输出流失败: {e}"))?;

            Ok(Self {
                device_name,
                device_fs,
                engine_fs,
                channels,
                stream: Some(stream),
                stop_flag,
                prod_join: Some(prod_join),
                rebuild_worker,
                controls,
                stats,
                tracker_handle,
                atomic_pose,
                save_cal_on_exit,
                started_at,
                _stream_err_count: err_count,
            })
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
            self.tracker_handle.as_ref()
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
            self.stop_flag.store(true, Ordering::Release);
            drop(self.stream.take());
            let dropped = self
                .prod_join
                .take()
                .and_then(|j| j.join().ok())
                .unwrap_or(0);
            self.rebuild_worker.shutdown();
            if let (Some(path), Some(handle)) = (&self.save_cal_on_exit, &self.tracker_handle) {
                let snap = handle.snapshot();
                let _ = snap.calibration.to_json_file(path);
            }
            dropped
        }

        /// 优雅停止实时会话并返回本次播放汇总统计。
        pub fn stop(mut self) -> PlaySummary {
            let poses_dropped = self.shutdown_inner();
            let tracker_snapshot = self.tracker_handle.as_ref().map(|h| h.snapshot());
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
}
