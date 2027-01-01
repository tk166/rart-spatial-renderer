//! 开放可拓展头追接入与状态编排层（`PLAN24 §12`）。
//!
//! # 设计目标
//! 1. **输入后端可插拔（[`HeadTrackerBackend`]）**：统一承载 RP2040 原始 6 轴串口流、
//!    实板 `.bin` 离线回放、外部桥接 JSONL（如 `mousepods` / AirPods Pro CoreMotion / OSC）、
//!    轨迹回放与合成匀速旋转，未来接入新耳机陀螺仪只需新增一个后端实现。
//! 2. **两类物理输入同构收敛（[`TrackerEvent`]）**：
//!    - `RawImu`（原始 6 轴加速度+角速度）→ `CalibrationProfile`（安装外参 + 三轴零偏）→
//!      `Fusion` → `YawAnchor` → `ModeSelector` → `PoseStamp`；
//!    - `FusedPose`（已融合四元数，如 AirPods Pro）→ `CalibrationProfile`（安装外参 + 偏航归零）→
//!      `ModeSelector` → `PoseStamp`。
//! 3. **面向未来 GUI UX 的无锁/非阻塞控制面（[`TrackerHandle`] / [`TrackerCommand`] / [`TrackerSnapshot`]）**：
//!    GUI / CLI 线程通过 `TrackerHandle` 下发重锚、静止零偏校准、水平佩戴校准、冻结与档案保存命令并轮询状态快照；
//!    **音频回调线程绝不接触任何锁**，仅从 `rart_core::runtime::PoseConsumer` 无锁 SPSC 消费 `PoseStamp`。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rart_core::pose::anchor::{quality, wrap180, AnchorConfig, YawAnchor};
use rart_core::pose::fusion::{Fusion, FusionConfig};
use rart_core::pose::math::{norm, Quat, Vec3};
use rart_core::pose::mode::{ModeOut, ModeSelector, ModeSelectorConfig, TrackMode};
#[cfg(test)]
use rart_core::pose::mode::DegradeReason;
use rart_core::pose::translate::{LeakyPosition, TranslateConfig};
use rart_core::pose::RxStats;
use rart_core::runtime::PoseStamp;
use serde::{Deserialize, Serialize};

use crate::calibration::{
    CalibrationProfile, CalibrationStatus, LiveBiasTracker, PitchAxisCalibrationStatus,
    PitchAxisCalibrator, StationaryCalibrator,
};

/// 零互斥锁的原子最新位姿槽（单写多读 seqlock，供 GUI 3D 相机 60–120 Hz 无阻塞读取）。
pub struct AtomicPose {
    seq: AtomicU64,
    t_us: AtomicU64,
    w: AtomicU64,
    x: AtomicU64,
    y: AtomicU64,
    z: AtomicU64,
}

impl AtomicPose {
    pub fn new(initial: PoseStamp) -> Self {
        Self {
            seq: AtomicU64::new(0),
            t_us: AtomicU64::new(initial.t_us),
            w: AtomicU64::new(initial.q.w.to_bits()),
            x: AtomicU64::new(initial.q.x.to_bits()),
            y: AtomicU64::new(initial.q.y.to_bits()),
            z: AtomicU64::new(initial.q.z.to_bits()),
        }
    }

    /// 单写者原子发布最新位姿（保证读端绝不会读到撕裂四元数）。
    #[inline]
    pub fn store(&self, stamp: PoseStamp) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Release);
        std::sync::atomic::fence(Ordering::Release);
        self.t_us.store(stamp.t_us, Ordering::Relaxed);
        self.w.store(stamp.q.w.to_bits(), Ordering::Relaxed);
        self.x.store(stamp.q.x.to_bits(), Ordering::Relaxed);
        self.y.store(stamp.q.y.to_bits(), Ordering::Relaxed);
        self.z.store(stamp.q.z.to_bits(), Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// 多读者无锁读取一致的最新 `PoseStamp`。
    #[inline]
    pub fn load(&self) -> PoseStamp {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let t_us = self.t_us.load(Ordering::Relaxed);
            let w = f64::from_bits(self.w.load(Ordering::Relaxed));
            let x = f64::from_bits(self.x.load(Ordering::Relaxed));
            let y = f64::from_bits(self.y.load(Ordering::Relaxed));
            let z = f64::from_bits(self.z.load(Ordering::Relaxed));
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return PoseStamp {
                    t_us,
                    q: Quat { w, x, y, z },
                };
            }
            std::hint::spin_loop();
        }
    }
}

impl Default for AtomicPose {
    fn default() -> Self {
        Self::new(PoseStamp {
            t_us: 0,
            q: Quat::IDENTITY,
        })
    }
}

/// 可选：Apple/AOSP 风格平视慢速水平零位自校准配置（`PLAN24 §15.3 Open-3`）。
///
/// 与 `YawAnchor` 解耦：仅在头部回到近似平视（`|pitch| <= max_pitch_deg`）且保持小幅活动超过
/// `hold_s` 秒后，以极慢速率（默认 `2.0 dps`）把水平零位拉回正前方；低头打字或短时转头时完全锁定世界系。
/// 接入绝对光学锚（Phase 4）或需严格世界锁定时可直接设 `enabled = false`。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoYawRecenterConfig {
    pub enabled: bool,
    pub hold_s: f64,
    pub max_pitch_deg: f64,
    pub max_gyro_dps: f64,
    pub rate_dps: f64,
    pub deadband_deg: f64,
}

impl Default for AutoYawRecenterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            hold_s: 8.0,
            max_pitch_deg: 20.0,
            max_gyro_dps: 6.0,
            rate_dps: 2.0,
            deadband_deg: 2.0,
        }
    }
}

/// 可序列化的头追配置文件（JSON，供 `--tracker-config <file.json>` 与未来 GUI 配置持久化）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackerConfig {
    pub backend: BackendConfig,
    /// 推送至无锁 SPSC 音频位姿通道的目标频率（Hz，默认 400 Hz；内部仍以 1615 Hz 满速积分）。
    pub output_hz: f64,
    /// 系统级安装外参与三轴零偏标定档案。
    pub calibration: CalibrationProfile,
    /// 是否在静止窗口内持续慢速跟踪三轴陀螺温漂（默认 true）。
    pub live_3axis_bias_tracking: bool,
    /// 是否启用 AOSP+VQF 静止检测与自动锚定标记（默认 true）。
    pub auto_recenter: bool,
    /// 可选：平视慢速水平零位自校准（`Open-3`，默认关闭，可按需开启）。
    #[serde(default)]
    pub auto_yaw_recenter: AutoYawRecenterConfig,
    /// 断流判定超时（ms，默认 50 ms，对齐 `PLAN24 §5.8`）。
    pub freshness_timeout_ms: f64,
    /// 是否启用 6DoF 漏积分平移（默认 false，且启用时严格执行 `PLAN19 R12` 启动 40 s 静默门控）。
    pub enable_translation: bool,
    /// 启动后禁止平移的静默期（秒，默认 40.0 s，对应 `PLAN19 R12`）。
    pub translation_warmup_s: f64,
    /// 倾斜修正时间常数（秒，默认 0.5 s）。
    pub accel_tilt_tau_s: f64,
    /// 可选：启动时自动执行静止零偏校准的持续时长（秒，如 `2.5`）。
    #[serde(default)]
    pub startup_bias_cal_s: Option<f64>,
    /// 可选：启动静止校准时是否一并用重力估计安装倾角（默认 false）。
    #[serde(default)]
    pub startup_calibrate_mount_tilt: bool,
    /// 可选：退出播放时将最新标定档案（含三轴零偏与偏航归零）持久化到指定 JSON 路径。
    #[serde(default)]
    pub save_calibration_on_exit: Option<String>,
    /// 房间世界坐标系下“正对前方/正对声源”的参考偏航角（度，默认 `0.0`；`--face-source` 自动设为听者→声源方位角）。
    #[serde(default)]
    pub reference_yaw_deg: f64,
    /// 启动时自动将初始/标定结束时的 IMU 姿态对齐到 `reference_yaw_deg`（模拟开机校准朝向声源）。
    #[serde(default)]
    pub recenter_on_start: bool,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            backend: BackendConfig::Static {
                yaw_deg: 0.0,
                pitch_deg: 0.0,
                roll_deg: 0.0,
            },
            output_hz: 400.0,
            calibration: CalibrationProfile::default(),
            live_3axis_bias_tracking: true,
            auto_recenter: true,
            auto_yaw_recenter: AutoYawRecenterConfig::default(),
            freshness_timeout_ms: 50.0,
            enable_translation: false,
            translation_warmup_s: 40.0,
            accel_tilt_tau_s: 0.5,
            startup_bias_cal_s: None,
            startup_calibrate_mount_tilt: false,
            save_calibration_on_exit: None,
            reference_yaw_deg: 0.0,
            recenter_on_start: false,
        }
    }
}

impl TrackerConfig {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let txt = std::fs::read_to_string(p)
            .map_err(|e| format!("读取头追配置 {} 失败: {e}", p.display()))?;
        serde_json::from_str(&txt)
            .map_err(|e| format!("解析头追配置 {} 失败: {e}", p.display()))
    }

    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let p = path.as_ref();
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| format!("序列化头追配置失败: {e}"))?;
        std::fs::write(p, txt).map_err(|e| format!("写入头追配置 {} 失败: {e}", p.display()))
    }
}

/// 可拓展头追后端配置枚举（按 `kind` 分派；未来接入 AirPods Pro / OSC 只需新增变体）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BackendConfig {
    /// RP2040 接收板 USB CDC 二进制流（`"auto"` 自动发现或指定 `/dev/cu.usbmodem*`）。
    Rp2040Serial {
        #[serde(default = "default_auto_port")]
        port: String,
    },
    /// RP2040 实板抓包 `.bin` 离线回放（零硬件 CI 与算法复现）。
    Rp2040Bin {
        path: String,
        #[serde(default = "default_true")]
        realtime_pacing: bool,
    },
    /// 开放 JSONL 标准输入管道（可无缝对接 `mousepods` / AirPods Pro CoreMotion 桥接脚本 / OSC 桥）。
    ///
    /// 支持三类行格式：
    /// - 已融合四元数：`{"t_us":123,"q":[w,x,y,z]}`（可选 `"p":[x,y,z]`, `"quality":0`）
    /// - 原始 6 轴 IMU：`{"t_us":123,"accel_g":[ax,ay,az],"gyro_dps":[gx,gy,gz]}`（可选 `"temp_c":25.0`）
    /// - 控制命令：`{"cmd":"recenter"|"calibrate_bias"|"calibrate_mount"|"freeze"|"unfreeze"}`
    JsonlStdin,
    /// OpenTrack 标准 UDP 6DoF 协议（48 字节小端 `6 × f64`，默认监听 `127.0.0.1:4242`）。
    OpenTrackUdp {
        #[serde(default = "default_opentrack_addr")]
        bind_addr: String,
    },
    /// JSONL 离线位姿轨迹文件回放。
    ReplayJsonl { path: String },
    /// 合成匀速水平旋转（deg/s，开发听感验证用）。
    Orbit { dps: f64 },
    /// 静态固定姿态。
    Static {
        #[serde(default)]
        yaw_deg: f64,
        #[serde(default)]
        pitch_deg: f64,
        #[serde(default)]
        roll_deg: f64,
    },
}

fn default_auto_port() -> String {
    "auto".into()
}
fn default_opentrack_addr() -> String {
    "127.0.0.1:4242".into()
}
fn default_true() -> bool {
    true
}

/// 后端遥测快照（统一表达 RP2040 接收板统计与未来 AirPods/BLE 连接态）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BackendTelemetry {
    pub backend_name: String,
    pub connected: bool,
    pub sample_rate_hz: f64,
    pub samples: u64,
    pub seq_gaps: u64,
    pub bad_crc: u64,
    pub button_presses: u64,
    pub imu_fault: bool,
    pub rx_rate_hz: Option<u16>,
    pub rx_crc_bad: Option<u32>,
    pub rx_ring_ovf: Option<u32>,
    pub rx_boot_count: Option<u16>,
    pub rx_fwd_drop: Option<u32>,
}

impl BackendTelemetry {
    pub fn apply_rx_stats(&mut self, rx: RxStats) {
        self.rx_rate_hz = Some(rx.rx_rate_hz);
        self.rx_crc_bad = Some(rx.crc_bad);
        self.rx_ring_ovf = Some(rx.ring_ovf);
        self.rx_boot_count = Some(rx.boot_count);
        self.rx_fwd_drop = Some(rx.fwd_drop);
    }
}

/// 后端向 [`TrackerProcessor`] 投递的统一事件流（彻底隔离硬件传输协议与姿态处理管线）。
#[derive(Debug, Clone)]
pub enum TrackerEvent {
    /// 原始 6 轴 IMU 样本（例如 RP2040 ICM-45686、或未来原始陀螺仪流）。
    RawImu {
        head_us: u64,
        dt_us: u32,
        accel_g: Vec3,
        gyro_dps: Vec3,
        temp_c: Option<f64>,
        host_ns: u64,
    },
    /// 外部已融合位姿（例如 AirPods Pro / CoreMotion `mousepods` / JSONL / OSC）。
    FusedPose {
        t_us: u64,
        q: Quat,
        p: Vec3,
        quality: u8,
        host_ns: u64,
    },
    /// 重锚请求（物理按键 `SW1` / 外部管道命令）。
    RecenterRequested,
    /// 设备重启/重连（重置融合时间基，保持输出单调平滑）。
    DeviceReset,
    /// 链路健康遥测更新。
    Telemetry(BackendTelemetry),
    /// 外部控制指令（例如从 JSONL 管道发来的校准/冻结命令）。
    Command(TrackerCommand),
}

/// 统一可插拔头追输入后端 trait。
pub trait HeadTrackerBackend: Send {
    fn name(&self) -> &str;
    /// 阻塞至多 `timeout` 拉取下一批事件；返回 `Ok(false)` 表示流已自然结束（如离线文件读完）。
    fn poll(&mut self, timeout: Duration, out: &mut Vec<TrackerEvent>) -> Result<bool, String>;
}

/// GUI / CLI 可在运行期动态下发的控制命令（不阻塞音频线程）。
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum TrackerCommand {
    /// 将当前朝向平滑归零为正前方（0° yaw）。
    Recenter,
    /// 启动静止零偏校准（可选同时用重力校准安装倾角）。
    StartBiasCalibration {
        #[serde(default = "default_cal_duration")]
        duration_s: f64,
        #[serde(default)]
        calibrate_mount_tilt: bool,
    },
    /// 直接设置安装旋转外参 `[yaw, pitch, roll]`（度）。
    SetMountYpr { ypr_deg: [f64; 3] },
    /// 直接设置三轴陀螺零偏（dps）。
    SetGyroBias { bias_dps: [f64; 3] },
    /// 显式冻结/解冻跟踪（头锁定模式）。
    SetExplicitFreeze { frozen: bool },
    /// 开关自动静止回中。
    SetAutoRecenter { enabled: bool },
    /// 将当前标定档案保存到磁盘 JSON。
    SaveCalibration { path: PathBuf },
    /// 启动两步标定之步骤 2：采集“先向前低头约 30° 再抬头”拟合完整三维安装外参。
    StartPitchAxisCalibration,
    /// 结束点头轴系采集并求解写回 `CalibrationProfile`（同步重置融合零位）。
    FinishPitchAxisCalibration,
    /// 取消进行中的点头轴系采集。
    CancelPitchAxisCalibration,
    /// 运行期更新世界系参考偏航角（度，例如玩家按 F 坐到朝向不同方向的新座位时）。
    SetReferenceYawDeg { yaw_deg: f64 },
}

fn default_cal_duration() -> f64 {
    2.5
}

fn default_quat_wxyz() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

/// 面向未来 GUI 实时展示的头追状态快照（可序列化 JSON）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackerSnapshot {
    pub mode: String,
    pub degrade_reason: Option<String>,
    pub ypr_deg: [f64; 3],
    /// 当前输出单位四元数 `[w, x, y, z]`（RART 右手 Z-up 世界系），供 3D 相机/头模直用无万向锁。
    #[serde(default = "default_quat_wxyz")]
    pub quat_wxyz: [f64; 4],
    /// 最近一帧未扣偏传感器加速度（g，供 GUI 标定向导与遥测绘图）。
    #[serde(default)]
    pub raw_accel_g: [f64; 3],
    /// 最近一帧未扣偏传感器角速度（dps，供 GUI 标定向导与遥测绘图）。
    #[serde(default)]
    pub raw_gyro_dps: [f64; 3],
    pub quality_flags: u8,
    pub poses_emitted: u64,
    pub recenter_count: u64,
    pub degrade_count: u32,
    pub recover_count: u32,
    pub calibration: CalibrationProfile,
    pub calibration_status: CalibrationStatus,
    #[serde(default)]
    pub pitch_axis_status: PitchAxisCalibrationStatus,
    #[serde(default)]
    pub reference_yaw_deg: f64,
    pub telemetry: BackendTelemetry,
    pub last_error: Option<String>,
}

impl Default for TrackerSnapshot {
    fn default() -> Self {
        Self {
            mode: "STATIC".into(),
            degrade_reason: Some("no pose yet".into()),
            ypr_deg: [0.0; 3],
            quat_wxyz: default_quat_wxyz(),
            raw_accel_g: [0.0; 3],
            raw_gyro_dps: [0.0; 3],
            quality_flags: 0,
            poses_emitted: 0,
            recenter_count: 0,
            degrade_count: 0,
            recover_count: 0,
            calibration: CalibrationProfile::default(),
            calibration_status: CalibrationStatus::Idle,
            pitch_axis_status: PitchAxisCalibrationStatus::Idle,
            reference_yaw_deg: 0.0,
            telemetry: BackendTelemetry::default(),
            last_error: None,
        }
    }
}

/// 线程安全控制与观测句柄（供 GUI / CLI 主线程与头追线程通信；音频回调线程不接触）。
#[derive(Clone)]
pub struct TrackerHandle {
    cmd_tx: Sender<TrackerCommand>,
    snapshot: Arc<Mutex<TrackerSnapshot>>,
    atomic_pose: Arc<AtomicPose>,
}

impl TrackerHandle {
    pub fn send(&self, cmd: TrackerCommand) -> Result<(), String> {
        self.cmd_tx
            .send(cmd)
            .map_err(|_| "头追控制通道已关闭".to_string())
    }

    pub fn recenter(&self) -> Result<(), String> {
        self.send(TrackerCommand::Recenter)
    }

    pub fn start_bias_calibration(
        &self,
        duration_s: f64,
        calibrate_mount_tilt: bool,
    ) -> Result<(), String> {
        self.send(TrackerCommand::StartBiasCalibration {
            duration_s,
            calibrate_mount_tilt,
        })
    }

    pub fn start_pitch_axis_calibration(&self) -> Result<(), String> {
        self.send(TrackerCommand::StartPitchAxisCalibration)
    }

    pub fn finish_pitch_axis_calibration(&self) -> Result<(), String> {
        self.send(TrackerCommand::FinishPitchAxisCalibration)
    }

    pub fn cancel_pitch_axis_calibration(&self) -> Result<(), String> {
        self.send(TrackerCommand::CancelPitchAxisCalibration)
    }

    pub fn set_reference_yaw_deg(&self, yaw_deg: f64) -> Result<(), String> {
        self.send(TrackerCommand::SetReferenceYawDeg { yaw_deg })
    }

    pub fn set_mount_ypr(&self, ypr_deg: [f64; 3]) -> Result<(), String> {
        self.send(TrackerCommand::SetMountYpr { ypr_deg })
    }

    pub fn set_explicit_freeze(&self, frozen: bool) -> Result<(), String> {
        self.send(TrackerCommand::SetExplicitFreeze { frozen })
    }

    /// 零锁读取最新发布的头追位姿四元数（供 Bevy 3D 相机每帧读取）。
    #[inline]
    pub fn latest_pose(&self) -> PoseStamp {
        self.atomic_pose.load()
    }

    /// 获取底层原子位姿槽句柄（方便注入 Bevy Resource 零开销共享）。
    pub fn atomic_pose(&self) -> Arc<AtomicPose> {
        Arc::clone(&self.atomic_pose)
    }

    pub fn snapshot(&self) -> TrackerSnapshot {
        self.snapshot
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

/// 统一头追处理器（将 `TrackerEvent` 编排为标定后、降级保护的 `PoseStamp` 输出）。
pub struct TrackerProcessor {
    cfg: TrackerConfig,
    calibration: CalibrationProfile,
    calibrator: StationaryCalibrator,
    pitch_cal: Option<PitchAxisCalibrator>,
    pitch_axis_status: PitchAxisCalibrationStatus,
    live_bias: LiveBiasTracker,
    fusion: Fusion,
    anchor: YawAnchor,
    mode: ModeSelector,
    pos: LeakyPosition,
    cmd_rx: Receiver<TrackerCommand>,
    snapshot: Arc<Mutex<TrackerSnapshot>>,
    atomic_pose: Arc<AtomicPose>,
    start_t_s: Option<f64>,
    last_emit_us: Option<u64>,
    min_emit_interval_us: u64,
    last_fused_raw_q: Option<Quat>,
    last_raw_accel_g: [f64; 3],
    last_raw_gyro_dps: [f64; 3],
    last_temp_c: Option<f64>,
    last_t_s: f64,
    poses_emitted: u64,
    recenter_count: u64,
    telemetry: BackendTelemetry,
    last_mode_out: Option<ModeOut>,
    last_quality: u8,
    last_error: Option<String>,
    start_recentered: bool,
    level_hold_s: f64,
}

impl TrackerProcessor {
    pub fn new(cfg: TrackerConfig) -> (Self, TrackerHandle) {
        let q_init = Quat::from_ypr_deg(cfg.reference_yaw_deg, 0.0, 0.0);
        let atomic_pose = Arc::new(AtomicPose::new(PoseStamp { t_us: 0, q: q_init }));
        Self::new_with_atomic_pose(cfg, atomic_pose)
    }

    /// 复用既有共享 [`AtomicPose`] 槽构造处理器（供 `SpatialSession::switch_pose_driver`
    /// 在热切换头追驱动时保持 GUI/后台重建线程所持 `Arc<AtomicPose>` 连续有效）。
    pub fn new_with_atomic_pose(
        cfg: TrackerConfig,
        atomic_pose: Arc<AtomicPose>,
    ) -> (Self, TrackerHandle) {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let mut init_snap = TrackerSnapshot::default();
        init_snap.calibration = cfg.calibration.clone();
        init_snap.reference_yaw_deg = cfg.reference_yaw_deg;
        let q_init = Quat::from_ypr_deg(cfg.reference_yaw_deg, 0.0, 0.0);
        init_snap.quat_wxyz = [q_init.w, q_init.x, q_init.y, q_init.z];
        let snapshot = Arc::new(Mutex::new(init_snap));
        atomic_pose.store(PoseStamp { t_us: 0, q: q_init });

        let fusion = Fusion::new(FusionConfig {
            accel_tilt_tau_s: cfg.accel_tilt_tau_s,
            ..Default::default()
        });
        // REV-P1-1：启用体坐标系三轴零偏跟踪时关闭 YawAnchor 的 Z 轴重复一阶估偏，
        // 避免双级联 τ=2 s 低通在 t=4 s 产生 +13.5% 过冲。
        let mut anchor_cfg = AnchorConfig::default();
        if cfg.live_3axis_bias_tracking {
            anchor_cfg.bias_tau_s = 0.0;
        }
        let mut anchor = YawAnchor::new(anchor_cfg);
        anchor.auto_enabled = cfg.auto_recenter;

        let mode = ModeSelector::new(ModeSelectorConfig {
            freshness_timeout_ms: cfg.freshness_timeout_ms,
            ..Default::default()
        });
        let live_bias = LiveBiasTracker {
            enabled: cfg.live_3axis_bias_tracking,
            ..Default::default()
        };
        let min_emit_interval_us = if cfg.output_hz > 1.0 {
            (1_000_000.0 / cfg.output_hz).round() as u64
        } else {
            0
        };
        let calibration = cfg.calibration.clone();
        let mut calibrator = StationaryCalibrator::new();
        if let Some(dur) = cfg.startup_bias_cal_s {
            if dur.is_finite() && dur > 0.0 {
                calibrator.start(dur, cfg.startup_calibrate_mount_tilt, calibration.mount_ypr_deg[0]);
            }
        }

        let proc = Self {
            cfg,
            calibration,
            calibrator,
            pitch_cal: None,
            pitch_axis_status: PitchAxisCalibrationStatus::Idle,
            live_bias,
            fusion,
            anchor,
            mode,
            pos: LeakyPosition::new(TranslateConfig::default()),
            cmd_rx,
            snapshot: Arc::clone(&snapshot),
            atomic_pose: Arc::clone(&atomic_pose),
            start_t_s: None,
            last_emit_us: None,
            min_emit_interval_us,
            last_fused_raw_q: None,
            last_raw_accel_g: [0.0; 3],
            last_raw_gyro_dps: [0.0; 3],
            last_temp_c: None,
            last_t_s: 0.0,
            poses_emitted: 0,
            recenter_count: 0,
            telemetry: BackendTelemetry::default(),
            last_mode_out: None,
            last_quality: 0,
            last_error: None,
            start_recentered: false,
            level_hold_s: 0.0,
        };
        let handle = TrackerHandle {
            cmd_tx,
            snapshot,
            atomic_pose,
        };
        (proc, handle)
    }

    pub fn calibration(&self) -> &CalibrationProfile {
        &self.calibration
    }

    pub fn telemetry(&self) -> &BackendTelemetry {
        &self.telemetry
    }

    pub fn last_mode(&self) -> Option<ModeOut> {
        self.last_mode_out
    }

    /// 消费挂起的 GUI/CLI 控制命令。
    pub fn drain_commands(&mut self) {
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            self.apply_command(cmd);
        }
    }

    pub fn apply_command(&mut self, cmd: TrackerCommand) {
        match cmd {
            TrackerCommand::Recenter => self.trigger_recenter(),
            TrackerCommand::StartBiasCalibration {
                duration_s,
                calibrate_mount_tilt,
            } => {
                self.calibrator.start(
                    duration_s,
                    calibrate_mount_tilt,
                    self.calibration.mount_ypr_deg[0],
                );
            }
            TrackerCommand::SetMountYpr { ypr_deg } => {
                self.calibration.mount_ypr_deg = ypr_deg;
                self.anchor.yaw_bias_dps = 0.0;
            }
            TrackerCommand::SetGyroBias { bias_dps } => {
                self.calibration.gyro_bias_dps = bias_dps;
                self.anchor.yaw_bias_dps = 0.0;
            }
            TrackerCommand::SetExplicitFreeze { frozen } => {
                self.mode.set_explicit_freeze(frozen);
            }
            TrackerCommand::SetAutoRecenter { enabled } => {
                self.anchor.auto_enabled = enabled;
                self.cfg.auto_yaw_recenter.enabled = enabled;
            }
            TrackerCommand::SaveCalibration { path } => {
                if let Err(e) = self.calibration.to_json_file(&path) {
                    self.last_error = Some(e);
                } else {
                    self.last_error = None;
                }
            }
            TrackerCommand::StartPitchAxisCalibration => {
                let z_ref = self
                    .calibrator
                    .mean_accel_g()
                    .filter(|g| norm(*g) >= 0.5)
                    .or_else(|| {
                        if norm(self.last_raw_accel_g) >= 0.5 {
                            Some(self.last_raw_accel_g)
                        } else {
                            None
                        }
                    });
                match z_ref.ok_or_else(|| "请先完成静止零偏标定（或等待传感器首帧重力数据）".to_string())
                    .and_then(|z| PitchAxisCalibrator::new(z, self.calibration.gyro_bias_dps))
                {
                    Ok(pc) => {
                        self.pitch_cal = Some(pc);
                        self.pitch_axis_status = PitchAxisCalibrationStatus::Collecting {
                            progress_deg: 0.0,
                            samples: 0,
                        };
                        self.last_error = None;
                    }
                    Err(reason) => {
                        self.pitch_cal = None;
                        self.last_error = Some(reason.clone());
                        self.pitch_axis_status = PitchAxisCalibrationStatus::Rejected { reason };
                    }
                }
            }
            TrackerCommand::FinishPitchAxisCalibration => {
                if let Some(pc) = self.pitch_cal.take() {
                    match pc.finish(&mut self.calibration) {
                        Ok(res) => {
                            self.anchor.yaw_bias_dps = 0.0;
                            self.fusion.q = Quat::IDENTITY;
                            self.fusion.yaw_offset_deg = 0.0;
                            self.start_recentered = true;
                            self.pitch_axis_status = PitchAxisCalibrationStatus::Completed(res);
                            self.last_error = None;
                        }
                        Err(reason) => {
                            self.last_error = Some(reason.clone());
                            self.pitch_axis_status = PitchAxisCalibrationStatus::Rejected { reason };
                        }
                    }
                } else {
                    let reason = "未处于点头轴系标定采集状态".to_string();
                    self.last_error = Some(reason.clone());
                    self.pitch_axis_status = PitchAxisCalibrationStatus::Rejected { reason };
                }
            }
            TrackerCommand::CancelPitchAxisCalibration => {
                self.pitch_cal = None;
                self.pitch_axis_status = PitchAxisCalibrationStatus::Idle;
            }
            TrackerCommand::SetReferenceYawDeg { yaw_deg } => {
                if yaw_deg.is_finite() {
                    self.cfg.reference_yaw_deg = yaw_deg;
                }
            }
        }
        self.publish_snapshot();
    }

    fn trigger_recenter(&mut self) {
        self.recenter_count += 1;
        if let Some(q_dev) = self.last_fused_raw_q {
            // 外部预融合源（如 AirPods Pro）：直接将当前头朝向归零到 0° yaw
            let q_head = q_dev.mul(self.calibration.mount_quat().conj()).normalize();
            let (yaw, _, _) = q_head.to_ypr_deg();
            self.calibration.yaw_tare_deg = -yaw;
        } else {
            let cur_yaw = self.fusion.pose().to_ypr_deg().0;
            self.anchor
                .request_recentre(cur_yaw, 0.0, self.last_t_s, self.last_temp_c);
        }
    }

    /// 处理一条后端事件；若达到下发节流间隔则返回待写入 SPSC 的 `PoseStamp`。
    pub fn process_event(&mut self, ev: TrackerEvent) -> Option<PoseStamp> {
        self.drain_commands();
        match ev {
            TrackerEvent::Command(cmd) => {
                self.apply_command(cmd);
                None
            }
            TrackerEvent::RecenterRequested => {
                self.trigger_recenter();
                self.publish_snapshot();
                None
            }
            TrackerEvent::DeviceReset => {
                self.last_emit_us = None;
                self.pos.reset();
                None
            }
            TrackerEvent::Telemetry(t) => {
                self.telemetry = t;
                self.publish_snapshot();
                None
            }
            TrackerEvent::RawImu {
                head_us,
                dt_us,
                accel_g,
                gyro_dps,
                temp_c,
                host_ns: _,
            } => {
                self.last_fused_raw_q = None;
                self.last_raw_accel_g = accel_g;
                self.last_raw_gyro_dps = gyro_dps;
                let t_s = head_us as f64 * 1e-6;
                let t0 = *self.start_t_s.get_or_insert(t_s);
                self.last_t_s = t_s;
                self.last_temp_c = temp_c;
                let dt_s = if dt_us > 0 {
                    (dt_us as f64 * 1e-6).clamp(1e-4, 0.05)
                } else {
                    1.0 / 1615.0
                };

                // 0) 若交互点头轴系标定正在进行，喂入未扣偏原始样本并同步进度
                if let Some(pc) = self.pitch_cal.as_mut() {
                    pc.feed(t_s, accel_g, gyro_dps);
                    self.pitch_axis_status = PitchAxisCalibrationStatus::Collecting {
                        progress_deg: pc.progress_deg(),
                        samples: pc.total_samples(),
                    };
                }

                // 1) 若交互静止校准正在进行，先喂未扣偏原始传感器数据
                if self.calibrator.is_active() {
                    if let Some(ok) =
                        self.calibrator
                            .feed(t_s, accel_g, gyro_dps, temp_c, &mut self.calibration)
                    {
                        if ok {
                            // 校准完成后清除 anchor 内旧残余 Z 偏置，并将当前姿态归零为“正对参考方向（声源）”
                            self.anchor.yaw_bias_dps = 0.0;
                            if self.cfg.recenter_on_start {
                                self.fusion.q = Quat::IDENTITY;
                                self.fusion.yaw_offset_deg = 0.0;
                                self.start_recentered = true;
                            }
                        }
                        self.publish_snapshot();
                    }
                    // 若处于开机校准期且要求对齐参考朝向，期间稳稳保持朝向声源，校准结束瞬间无缝切入实时跟踪
                    if self.calibrator.is_active() && self.cfg.recenter_on_start {
                        let q_ref = Quat::from_ypr_deg(self.cfg.reference_yaw_deg, 0.0, 0.0);
                        let mo = self.mode.update(t_s * 1000.0, q_ref, [0.0; 3], 0);
                        self.last_mode_out = Some(mo);
                        return self.maybe_emit(head_us, q_ref);
                    }
                }

                // 2) 应用空间侧系统标定（三轴零偏 + 安装旋转外参 → 头体系 X前/Y左/Z上）
                let (a_head, g_head) = self.calibration.apply_raw_imu(accel_g, gyro_dps);
                let pose_yaw = self.fusion.pose().to_ypr_deg().0;

                // 3) 静止检测 + yaw 重锚
                let a_out = self.anchor.update(
                    t_s,
                    g_head,
                    a_head,
                    self.fusion.q,
                    [0.0; 3],
                    dt_s,
                    temp_c,
                    pose_yaw,
                );
                // 运行期静止窗口内慢速跟踪三轴零偏（含 X/Y 轴，抑制稳态倾斜误差）
                let is_still = (a_out.quality & quality::STILL) != 0;
                if is_still && !self.calibrator.is_active() {
                    self.live_bias
                        .update_if_still(true, gyro_dps, dt_s, &mut self.calibration);
                }

                // REV-P0-3 + Open-1：单通道施加 YawAnchor 限速回中步进（绝不与 lock_yaw_ref_deg 双通道冲突）
                if a_out.offset_step_deg != 0.0 {
                    self.fusion.yaw_offset_deg =
                        wrap180(self.fusion.yaw_offset_deg + a_out.offset_step_deg);
                }
                let g_for_fusion = [g_head[0], g_head[1], g_head[2] - a_out.yaw_bias_dps];
                self.fusion.step(g_for_fusion, a_head, Some(head_us));
                if self.cfg.recenter_on_start && !self.start_recentered {
                    self.fusion.set_yaw_to(0.0);
                    self.start_recentered = true;
                }

                // Open-3：可选平视慢速水平零位自校准（与 YawAnchor 解耦，误差经 wrap180 包裹）
                let ayr = &self.cfg.auto_yaw_recenter;
                if ayr.enabled && !self.calibrator.is_active() && !self.anchor.recentring() {
                    let (rel_yaw, pitch, _) = self.fusion.pose().to_ypr_deg();
                    if pitch.abs() <= ayr.max_pitch_deg && norm(g_head) <= ayr.max_gyro_dps {
                        self.level_hold_s += dt_s;
                        if self.level_hold_s >= ayr.hold_s && rel_yaw.abs() > ayr.deadband_deg {
                            let err = wrap180(-rel_yaw);
                            let step = (ayr.rate_dps * dt_s).min(err.abs()).copysign(err);
                            self.fusion.yaw_offset_deg =
                                wrap180(self.fusion.yaw_offset_deg + step);
                        }
                    } else {
                        self.level_hold_s = 0.0;
                    }
                } else {
                    self.level_hold_s = 0.0;
                }

                // 4) 可选 6DoF 平移（严格遵守 PLAN19 R12：启动 40 s 内不输出平移）
                let p_vec = if self.cfg.enable_translation
                    && (t_s - t0) >= self.cfg.translation_warmup_s
                {
                    self.pos.process(a_head, self.fusion.q, dt_s)
                } else {
                    [0.0; 3]
                };

                // 5) 模式选择器（Tracking / Frozen / Static），输出叠加房间世界参考朝向 `reference_yaw_deg`
                let q_world = self.fusion.pose().yaw_offset(self.cfg.reference_yaw_deg);
                let mo = self
                    .mode
                    .update(t_s * 1000.0, q_world, p_vec, a_out.quality);
                self.last_mode_out = Some(mo);
                self.last_quality = a_out.quality;

                // 首帧 Static 保持在 reference_yaw_deg，防止 --face-source 开机瞬间从 0° 猛甩至声源方向
                let q_emit = if mo.mode == TrackMode::Static {
                    Quat::from_ypr_deg(self.cfg.reference_yaw_deg, 0.0, 0.0)
                } else {
                    mo.q
                };
                self.maybe_emit(head_us, q_emit)
            }
            TrackerEvent::FusedPose {
                t_us,
                q,
                p,
                quality: q_flags,
                host_ns: _,
            } => {
                self.last_fused_raw_q = Some(q);
                let t_s = t_us as f64 * 1e-6;
                self.last_t_s = t_s;
                if self.cfg.recenter_on_start && !self.start_recentered {
                    let q_head = q.mul(self.calibration.mount_quat().conj()).normalize();
                    let (yaw, _, _) = q_head.to_ypr_deg();
                    self.calibration.yaw_tare_deg = -yaw;
                    self.start_recentered = true;
                }
                let q_cal = self
                    .calibration
                    .apply_fused_pose(q)
                    .yaw_offset(self.cfg.reference_yaw_deg);
                let mo = self.mode.update(t_s * 1000.0, q_cal, p, q_flags);
                self.last_mode_out = Some(mo);
                self.last_quality = q_flags;

                let q_emit = if mo.mode == TrackMode::Static {
                    Quat::from_ypr_deg(self.cfg.reference_yaw_deg, 0.0, 0.0)
                } else {
                    mo.q
                };
                self.maybe_emit(t_us, q_emit)
            }
        }
    }

    /// 无新样本到达时的超时检查（`PLAN24 §11.2 P1-2`）；若切入冻结态则返回冻结姿态。
    pub fn tick(&mut self, now_ms: f64) -> Option<ModeOut> {
        self.drain_commands();
        let prev = self.mode.mode();
        let mo = self.mode.tick(now_ms);
        self.last_mode_out = Some(mo);
        if mo.mode != prev {
            self.publish_snapshot();
            return Some(mo);
        }
        None
    }

    /// 按“距上一帧到达的静默时长（ms）”执行超时检查，彻底规避设备硬件开机时基与主机 `Instant` 起点不一致的问题。
    pub fn tick_silence(&mut self, silence_ms: f64) -> Option<ModeOut> {
        self.tick(self.last_t_s * 1000.0 + silence_ms.max(0.0))
    }

    fn maybe_emit(&mut self, t_us: u64, q: Quat) -> Option<PoseStamp> {
        let should_emit = match self.last_emit_us {
            None => true,
            Some(prev) => {
                self.min_emit_interval_us == 0
                    || t_us.saturating_sub(prev) >= self.min_emit_interval_us
            }
        };
        if !should_emit {
            return None;
        }
        self.last_emit_us = Some(t_us);
        self.poses_emitted += 1;
        let stamp = PoseStamp { t_us, q };
        self.atomic_pose.store(stamp);
        // 每 ~20 帧（~50 ms @400 Hz）更新一次 GUI 快照，避免频繁加锁
        if self.poses_emitted % 20 == 0 || self.poses_emitted <= 2 {
            self.publish_snapshot();
        }
        Some(stamp)
    }

    pub fn publish_snapshot(&self) {
        if let Ok(mut g) = self.snapshot.lock() {
            if let Some(mo) = self.last_mode_out {
                g.mode = mo.mode.as_str().to_string();
                g.degrade_reason = mo.reason.map(|r| r.as_str().to_string());
                let (y, p, r) = mo.q.to_ypr_deg();
                g.ypr_deg = [y, p, r];
                g.quat_wxyz = [mo.q.w, mo.q.x, mo.q.y, mo.q.z];
                g.degrade_count = mo.degrade_count;
                g.recover_count = mo.recover_count;
            }
            g.raw_accel_g = self.last_raw_accel_g;
            g.raw_gyro_dps = self.last_raw_gyro_dps;
            g.quality_flags = self.last_quality;
            g.poses_emitted = self.poses_emitted;
            g.recenter_count = self.recenter_count;
            g.calibration = self.calibration.clone();
            g.calibration_status = self.calibrator.status().clone();
            g.pitch_axis_status = self.pitch_axis_status.clone();
            g.reference_yaw_deg = self.cfg.reference_yaw_deg;
            g.telemetry = self.telemetry.clone();
            g.last_error = self.last_error.clone();
        }
    }
}

/// 解析一行开放 JSONL 输入（兼容旧版 `{"t_us":..,"q":[..]}`、原始 6 轴 IMU 与控制命令）。
pub fn parse_tracker_jsonl_line(
    line: &str,
    fallback_t_us: u64,
    host_ns: u64,
) -> Result<TrackerEvent, String> {
    let v: serde_json::Value =
        serde_json::from_str(line).map_err(|e| format!("JSONL 解析失败: {e}"))?;

    // 1) 控制命令行：`{"cmd": "recenter" | ...}`
    if v.get("cmd").is_some() {
        let cmd: TrackerCommand = serde_json::from_value(v)
            .map_err(|e| format!("JSONL 控制命令解析失败: {e}"))?;
        return Ok(TrackerEvent::Command(cmd));
    }

    let t_us = v
        .get("t_us")
        .and_then(|x| x.as_u64())
        .filter(|&t| t > 0)
        .unwrap_or(fallback_t_us);

    // 2) 原始 6 轴 IMU 行：`{"t_us":..,"accel_g":[..],"gyro_dps":[..]}`
    if let (Some(a), Some(g)) = (
        v.get("accel_g").and_then(|x| x.as_array()),
        v.get("gyro_dps").and_then(|x| x.as_array()),
    ) {
        if a.len() != 3 || g.len() != 3 {
            return Err("accel_g 与 gyro_dps 必须各含 3 个数值".into());
        }
        let f3 = |arr: &[serde_json::Value]| {
            [
                arr[0].as_f64().unwrap_or(0.0),
                arr[1].as_f64().unwrap_or(0.0),
                arr[2].as_f64().unwrap_or(0.0),
            ]
        };
        let dt_us = v.get("dt_us").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
        let temp_c = v.get("temp_c").and_then(|x| x.as_f64());
        return Ok(TrackerEvent::RawImu {
            head_us: t_us,
            dt_us,
            accel_g: f3(a),
            gyro_dps: f3(g),
            temp_c,
            host_ns,
        });
    }

    // 3) 已融合四元数行：`{"t_us":..,"q":[w,x,y,z]}`（兼容 AirPods / mousepods / 原 `--pose-stdin`）
    let q = v
        .get("q")
        .and_then(|x| x.as_array())
        .ok_or_else(|| "JSONL 缺少 q / accel_g+gyro_dps / cmd 字段".to_string())?;
    if q.len() != 4 {
        return Err("q 必须是 4 个分量 [w,x,y,z]".into());
    }
    let q_val = Quat::new(
        q[0].as_f64().unwrap_or(1.0),
        q[1].as_f64().unwrap_or(0.0),
        q[2].as_f64().unwrap_or(0.0),
        q[3].as_f64().unwrap_or(0.0),
    )
    .normalize();
    let p = v
        .get("p")
        .and_then(|x| x.as_array())
        .filter(|arr| arr.len() == 3)
        .map(|arr| {
            [
                arr[0].as_f64().unwrap_or(0.0),
                arr[1].as_f64().unwrap_or(0.0),
                arr[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0; 3]);
    let quality_flags = v.get("quality").and_then(|x| x.as_u64()).unwrap_or(0) as u8;
    Ok(TrackerEvent::FusedPose {
        t_us,
        q: q_val,
        p,
        quality: quality_flags,
        host_ns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_config_json_roundtrip_for_multiple_backends() {
        let cfgs = vec![
            TrackerConfig {
                backend: BackendConfig::Rp2040Serial { port: "auto".into() },
                ..Default::default()
            },
            TrackerConfig {
                backend: BackendConfig::JsonlStdin,
                calibration: CalibrationProfile {
                    device_id: "airpods-pro-mousepods".into(),
                    mount_ypr_deg: [0.0, 5.0, 0.0],
                    yaw_tare_deg: -12.5,
                    ..Default::default()
                },
                ..Default::default()
            },
        ];
        for c in cfgs {
            let s = serde_json::to_string_pretty(&c).unwrap();
            let c2: TrackerConfig = serde_json::from_str(&s).unwrap();
            assert_eq!(c2.calibration, c.calibration);
            assert!((c2.output_hz - c.output_hz).abs() < 1e-9);
        }
    }

    #[test]
    fn jsonl_parser_handles_fused_raw_and_commands() {
        let e1 = parse_tracker_jsonl_line(r#"{"t_us":1000,"q":[1,0,0,0]}"#, 0, 0).unwrap();
        assert!(matches!(e1, TrackerEvent::FusedPose { t_us: 1000, .. }));

        let e2 = parse_tracker_jsonl_line(
            r#"{"t_us":2000,"accel_g":[0,0,1],"gyro_dps":[0.1,-0.2,0.3],"temp_c":24.5}"#,
            0,
            0,
        )
        .unwrap();
        assert!(matches!(e2, TrackerEvent::RawImu { head_us: 2000, .. }));

        let e3 = parse_tracker_jsonl_line(r#"{"cmd":"recenter"}"#, 0, 0).unwrap();
        assert!(matches!(e3, TrackerEvent::Command(TrackerCommand::Recenter)));
    }

    #[test]
    fn processor_handles_fused_airpods_recenter_and_stale_tick() {
        let cfg = TrackerConfig {
            output_hz: 500.0,
            freshness_timeout_ms: 50.0,
            ..Default::default()
        };
        let (mut proc, handle) = TrackerProcessor::new(cfg);

        // 模拟 AirPods Pro 报告朝向左 35°
        let q35 = Quat::from_ypr_deg(35.0, 0.0, 0.0);
        let _ = proc.process_event(TrackerEvent::FusedPose {
            t_us: 10_000,
            q: q35,
            p: [0.0; 3],
            quality: 0,
            host_ns: 10_000_000,
        });
        let s2 = proc
            .process_event(TrackerEvent::FusedPose {
                t_us: 14_000,
                q: q35,
                p: [0.0; 3],
                quality: 0,
                host_ns: 14_000_000,
            })
            .expect("应下发一帧");
        assert!((s2.q.to_ypr_deg().0 - 35.0).abs() < 1e-4);

        // GUI 下发 Recenter 命令 ⇒ 下一帧 yaw 归零为 0°
        handle.recenter().unwrap();
        let s3 = proc
            .process_event(TrackerEvent::FusedPose {
                t_us: 18_000,
                q: q35,
                p: [0.0; 3],
                quality: 0,
                host_ns: 18_000_000,
            })
            .expect("应下发归零帧");
        assert!(s3.q.to_ypr_deg().0.abs() < 1e-4, "Recenter 后应归零，实得 {:?}", s3.q.to_ypr_deg());

        // 超过 50 ms 无新帧 ⇒ tick 触发 Frozen(Stale)
        let frozen = proc.tick(100.0).expect("超时应触发降级");
        assert_eq!(frozen.mode, TrackMode::Frozen);
        assert_eq!(frozen.reason, Some(DegradeReason::Stale));
    }

    #[test]
    fn face_source_startup_calibration_aligns_tilted_imu_to_source_yaw() {
        let cfg = TrackerConfig {
            output_hz: 400.0,
            startup_bias_cal_s: Some(0.5),
            startup_calibrate_mount_tilt: true,
            reference_yaw_deg: 180.0,
            recenter_on_start: true,
            ..Default::default()
        };
        let (mut proc, _handle) = TrackerProcessor::new(cfg);

        // 模拟头戴板倾斜 12° pitch / -8° roll 佩戴，且存在三轴陀螺零偏
        let true_mount = Quat::from_ypr_deg(0.0, 12.0, -8.0);
        let a_sensor = true_mount.rotate_inv([0.0, 0.0, 1.0]);
        let g_bias = [0.6, -0.4, 0.9];

        let mut last = None;
        for i in 0..700u64 {
            let head_us = i * 1000; // 1 kHz, 0.7 s (> 0.5 s 校准窗)
            if let Some(st) = proc.process_event(TrackerEvent::RawImu {
                head_us,
                dt_us: 1000,
                accel_g: a_sensor,
                gyro_dps: g_bias,
                temp_c: Some(26.0),
                host_ns: head_us * 1000,
            }) {
                last = Some(st);
            }
        }
        let st = last.expect("应产出校准后的追踪姿态");
        let (y, p, r) = st.q.to_ypr_deg();
        let yaw_err = (y.abs() - 180.0).abs();
        assert!(yaw_err < 0.5, "校准后应正对 180° 声源，实得 yaw={y:.2}°");
        assert!(p.abs() < 0.5 && r.abs() < 0.5, "倾角应水平归零，实得 pitch={p:.2}°, roll={r:.2}°");
    }

    #[test]
    fn sw1_recenter_actually_moves_yaw_and_never_reverts_and_bias_does_not_overshoot() {
        let cfg = TrackerConfig {
            output_hz: 200.0,
            live_3axis_bias_tracking: true,
            auto_recenter: true,
            reference_yaw_deg: 180.0,
            recenter_on_start: true,
            ..Default::default()
        };
        let (mut proc, _handle) = TrackerProcessor::new(cfg);

        // 1) REV-P1-1：施加 0.6 dps 纯 Z 零偏并静止 15 s，单真源零偏跟踪不得出现 +13.5% 过冲
        let true_bz = 0.6f64;
        let dt_us = 2_000u64; // 500 Hz
        let mut head_us = 0u64;
        let mut max_est_bz = 0.0f64;
        for _ in 0..7500 {
            head_us += dt_us;
            let _ = proc.process_event(TrackerEvent::RawImu {
                head_us,
                dt_us: dt_us as u32,
                accel_g: [0.0, 0.0, 1.0],
                gyro_dps: [0.0, 0.0, true_bz],
                temp_c: Some(25.0),
                host_ns: head_us * 1000,
            });
            max_est_bz = max_est_bz.max(proc.calibration().gyro_bias_dps[2]);
        }
        assert!(
            max_est_bz <= true_bz + 0.02,
            "静止零偏估计不应出现级联过冲（真值 {true_bz}，最大估计 {max_est_bz:.4}）"
        );

        // 2) 转头 +45°（1 s × 45 dps），然后按 SW1 触发 RecenterRequested，再静止 20 s
        for _ in 0..500 {
            head_us += dt_us;
            let _ = proc.process_event(TrackerEvent::RawImu {
                head_us,
                dt_us: dt_us as u32,
                accel_g: [0.0, 0.0, 1.0],
                gyro_dps: [0.0, 0.0, 45.0 + true_bz],
                temp_c: Some(25.0),
                host_ns: head_us * 1000,
            });
        }
        let _ = proc.process_event(TrackerEvent::RecenterRequested);

        let mut last_st = None;
        for _ in 0..10_000 {
            // 20 s 静止
            head_us += dt_us;
            if let Some(st) = proc.process_event(TrackerEvent::RawImu {
                head_us,
                dt_us: dt_us as u32,
                accel_g: [0.0, 0.0, 1.0],
                gyro_dps: [0.0, 0.0, true_bz],
                temp_c: Some(25.0),
                host_ns: head_us * 1000,
            }) {
                last_st = Some(st);
            }
        }
        let st = last_st.expect("应产出回中后姿态");
        let yaw_err = wrap180(st.q.to_ypr_deg().0 - 180.0).abs();
        assert!(
            yaw_err < 1.5,
            "SW1 回中并静止 20 s 后应稳定正对 180° 声源且不撤销，实测误差 {yaw_err:.2}°"
        );
    }

    #[test]
    fn open3_auto_yaw_recenter_holds_when_pitched_down_and_recenters_when_level() {
        let mut cfg = TrackerConfig {
            output_hz: 100.0,
            live_3axis_bias_tracking: false,
            reference_yaw_deg: 0.0,
            ..Default::default()
        };
        cfg.auto_yaw_recenter = AutoYawRecenterConfig {
            enabled: true,
            hold_s: 2.0,
            max_pitch_deg: 20.0,
            max_gyro_dps: 6.0,
            rate_dps: 10.0,
            deadband_deg: 1.0,
        };
        let (mut proc, _handle) = TrackerProcessor::new(cfg);
        let dt_us = 2_000u64;
        let mut head_us = 0u64;

        // 模拟偏航 20° + 低头 35°（打字姿势）保持 4 s ⇒ 绝不触发水平回中
        let q_down = Quat::from_ypr_deg(20.0, 35.0, 0.0);
        proc.fusion.q = q_down;
        let a_down = q_down.rotate_inv([0.0, 0.0, 1.0]);
        let mut last_y = 0.0;
        for _ in 0..2000 {
            head_us += dt_us;
            if let Some(st) = proc.process_event(TrackerEvent::RawImu {
                head_us,
                dt_us: dt_us as u32,
                accel_g: a_down,
                gyro_dps: [0.0; 3],
                temp_c: None,
                host_ns: head_us * 1000,
            }) {
                last_y = st.q.to_ypr_deg().0;
            }
        }
        assert!(
            (last_y - 20.0).abs() < 1.0,
            "低头 35° 打字期间不应触发平视自动回中，实得 yaw={last_y:.2}°"
        );

        // 抬头平视（pitch=0°, 仍偏 20°）保持 5 s ⇒ 超过 hold_s(2 s) 后平滑回中到 deadband 内
        proc.fusion.q = Quat::from_ypr_deg(20.0, 0.0, 0.0);
        for _ in 0..2500 {
            head_us += dt_us;
            if let Some(st) = proc.process_event(TrackerEvent::RawImu {
                head_us,
                dt_us: dt_us as u32,
                accel_g: [0.0, 0.0, 1.0],
                gyro_dps: [0.0; 3],
                temp_c: None,
                host_ns: head_us * 1000,
            }) {
                last_y = st.q.to_ypr_deg().0;
            }
        }
        assert!(
            last_y.abs() <= 1.5,
            "抬头平视稳定后应平滑回中至死区内，实得 yaw={last_y:.2}°"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn opentrack_udp_packet_decodes_pose_and_respects_stop() {
        use std::net::UdpSocket;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;

        use crate::imu_serial::OpenTrackUdpBackend;

        let mut backend =
            OpenTrackUdpBackend::bind("127.0.0.1:0").expect("bind ephemeral OpenTrack UDP port");
        let target_addr = backend.local_addr();

        let cfg = TrackerConfig {
            backend: BackendConfig::OpenTrackUdp {
                bind_addr: target_addr.to_string(),
            },
            output_hz: 1000.0,
            freshness_timeout_ms: 200.0,
            ..Default::default()
        };
        let (mut proc, handle) = TrackerProcessor::new(cfg);

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let join = std::thread::spawn(move || {
            let mut events = Vec::with_capacity(16);
            while !stop_bg.load(Ordering::Acquire) {
                events.clear();
                let keep = backend
                    .poll(Duration::from_millis(20), &mut events)
                    .expect("OpenTrack UDP poll");
                if !keep {
                    break;
                }
                for ev in events.drain(..) {
                    let _ = proc.process_event(ev);
                }
            }
            proc.publish_snapshot();
        });

        // 构造标准 OpenTrack 48 字节小端 6×f64 包：
        // OpenTrack: yaw=-30°(左转), pitch=-15°(低头), roll=+8°(右歪)
        // ⇒ RART Z-up: yaw=+30°, pitch=+15°, roll=+8°
        let pkt_vals = [10.0f64, 5.0, -20.0, -30.0, -15.0, 8.0];
        let mut pkt = [0u8; 48];
        for (i, v) in pkt_vals.iter().enumerate() {
            pkt[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        let sender = UdpSocket::bind("127.0.0.1:0").expect("bind UDP sender");

        // 发多帧（首帧建基准 STATIC，后续帧进入 TRACKING）
        for _ in 0..6 {
            sender.send_to(&pkt, target_addr).expect("send OpenTrack pkt");
            std::thread::sleep(Duration::from_millis(5));
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut matched = false;
        while Instant::now() < deadline {
            let q = handle.latest_pose().q;
            let (y, p, r) = q.to_ypr_deg();
            if (y - 30.0).abs() < 0.05 && (p - 15.0).abs() < 0.05 && (r - 8.0).abs() < 0.05 {
                matched = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let got = handle.latest_pose().q.to_ypr_deg();
        assert!(
            matched,
            "OpenTrack UDP 应解码为 RART (+30°, +15°, +8°)，实得 {:?}",
            got
        );

        let snap = handle.snapshot();
        assert!(
            snap.telemetry.connected && snap.telemetry.samples >= 1,
            "OpenTrack UDP 遥测应已连接并计数: {:?}",
            snap.telemetry
        );

        // 验证停机标志能在读超时（≤20 ms）内快速优雅退出，不阻塞死等
        let t_stop = Instant::now();
        stop.store(true, Ordering::Release);
        join.join().expect("OpenTrack thread should exit cleanly");
        assert!(
            t_stop.elapsed() < Duration::from_millis(500),
            "OpenTrack UDP 线程停机过慢: {:?}",
            t_stop.elapsed()
        );
    }
}
