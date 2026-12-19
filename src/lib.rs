//! # RART Spatial Audio
//!
//! 实时房间声学 + HRTF 渲染 + 头追 + 3D 场景漫游。
//! 架构见 `rart-core` 仓的 `doc/PLAN21_全链路架构_RART_Core_Baker_SpatialAudio.md`。
//!
//! # 现状（M3 骨架）
//!
//! | 能力 | 状态 |
//! |---|---|
//! | 产物 + 场景 → 双耳引擎（直达 + 一阶镜面 + 晚期尾）| ✅ `engine` |
//! | 头追位姿源（静止 / JSONL 回放）| ✅ `pose`（真机 IMU 待接）|
//! | 离线渲染（WAV 进 → 双耳 WAV 出）| ✅ `wav` + `render` 子命令 |
//! | 实时播放（系统音频设备）| ❌ 未接（要 `cpal`，见 README）|
//! | 3D 场景渲染（贴图 / 漫游）| ❌ 未做（`PLAN21 §4.4`，M4）|
//! | 多声源同时渲染 | ❌ 骨架只渲染单声源（`engine` 已按 `src_idx` 参数化）|

pub mod calibration;
pub mod engine;
pub mod imu_serial;
pub mod pose;
pub mod realtime;
pub mod scene;
pub mod session;
pub mod tracker;
pub mod wav;

pub use calibration::{
    mount_quat_from_gravity, mount_quat_from_up_and_pitch_axis, CalibrationProfile,
    CalibrationStatus, LiveBiasTracker, PitchAxisCalibrationStatus, PitchAxisCalibrator,
    PitchAxisResult, StationaryCalibrator,
};
pub use engine::{
    align_band_t60, align_bands, BinauralEngine, Diag, EarlyMoveSnapshot, EarlyTapDto,
    MultiSourceEngine, RenderProfile, RoomAcousticsCache,
};
pub use imu_serial::{
    autodetect_rp2040_port, list_serial_candidates, open_backend, JsonlStdinBackend,
    Rp2040BinBackend, Rp2040SerialBackend,
};
pub use pose::{PoseFrame, PoseSource, ReplayPose, StaticPose};
pub use realtime::{
    engine_swap_channel, parse_pose_jsonl_line, resample_mono, AudioEngine, EngineSwapRx,
    EngineSwapTx, HotSwapPayload, PoseDriver, RealtimeCallback, RealtimeConfig, RealtimeControls,
    RealtimeStats, MAX_LIVE_SOURCES,
};
pub use rart_core::render::spatial::{EarlySpatialMode, FoaBinauralDecoder};
pub use rart_core::render::split::{
    CrossoverFilter, PeqBand, PeqKind, SourceDspChain, SourceDspSpec,
};
pub use scene::{Scene, Source};
#[cfg(all(feature = "realtime", not(target_arch = "wasm32")))]
pub use session::live::{SpatialSession, SpatialSessionConfig};
pub use session::{SceneRebuildWorker, SceneUpdateRequest, TrackAudio};
pub use tracker::{
    parse_tracker_jsonl_line, AtomicPose, AutoYawRecenterConfig, BackendConfig, BackendTelemetry,
    HeadTrackerBackend, TrackerCommand, TrackerConfig, TrackerEvent, TrackerHandle,
    TrackerProcessor, TrackerSnapshot,
};
