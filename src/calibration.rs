//! 头追系统级标定与校准模块（运行在 `rart-spatial` 侧，面向 CLI 与未来 GUI UX）。
//!
//! 职责边界（`PLAN24 §11.2 P1-1` 与架构分工）：
//! - **安装旋转外参（`mount_ypr_deg` / `mount_quat`）**：将传感器芯片坐标系或耳机固件坐标系映射至
//!   统一头体系（右手 `X前 / Y左 / Z上`），同时兼容 RP2040 原始 IMU 与 AirPods Pro（`mousepods` 等）
//!   预融合四元数输入。
//! - **三轴陀螺零偏校准（`StationaryCalibrator` + `LiveBiasTracker`）**：
//!   - 显式静止校准（面向 GUI “放置静止 2–3 秒校准零偏/水平佩戴” 按钮）：检测头部是否晃动，
//!     通过后输出精确三轴 `[bx, by, bz]` 及可选的重力水平对齐旋转；
//!   - 运行期静止跟踪：在 AOSP+VQF 静止窗口内慢速跟踪三轴温漂，消除未补偿 X/Y 零偏引起的 `0.4°` 稳态倾斜误差。
//! - **JSON 持久化**：支持加载/保存标定档案，便于不同耳机（HE400SE / AirPods Pro）各自维护独立配置。

use std::path::Path;

use rart_core::pose::math::{cross, dot, norm, scale, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// 持久化标定档案（JSON 可序列化，面向配置文件与未来 GUI 状态保存）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CalibrationProfile {
    pub version: u32,
    /// 设备标识（如 `"rp2040-icm45686"`、`"airpods-pro-mousepods"`）。
    pub device_id: String,
    /// 传感器/设备系 → 头体系（X前/Y左/Z上）的安装欧拉角 `[yaw, pitch, roll]`（度，Z-Y-X）。
    pub mount_ypr_deg: [f64; 3],
    /// 三轴陀螺静态零偏 `[bx, by, bz]`（dps，传感器体坐标系下）。
    pub gyro_bias_dps: [f64; 3],
    /// 可选三轴加速度静态偏置（g，默认 `[0, 0, 0]`）。
    pub accel_bias_g: [f64; 3],
    /// 用户正前方偏航归零偏移（度，绕世界 `+Z`；适用于所有已融合姿态输入源如 AirPods Pro）。
    pub yaw_tare_deg: f64,
    /// 标定时的传感器温度（°C，供后续温漂回归参考）。
    pub calibrated_temp_c: Option<f64>,
}

impl Default for CalibrationProfile {
    fn default() -> Self {
        Self {
            version: 1,
            device_id: "generic".into(),
            mount_ypr_deg: [0.0, 0.0, 0.0],
            gyro_bias_dps: [0.0, 0.0, 0.0],
            accel_bias_g: [0.0, 0.0, 0.0],
            yaw_tare_deg: 0.0,
            calibrated_temp_c: None,
        }
    }
}

impl CalibrationProfile {
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let txt = std::fs::read_to_string(p)
            .map_err(|e| format!("读取标定文件 {} 失败: {e}", p.display()))?;
        serde_json::from_str(&txt)
            .map_err(|e| format!("解析标定文件 {} 失败: {e}", p.display()))
    }

    pub fn to_json_file(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("创建目录 {} 失败: {e}", parent.display()))?;
            }
        }
        let txt = serde_json::to_string_pretty(self)
            .map_err(|e| format!("序列化标定档案失败: {e}"))?;
        std::fs::write(p, txt).map_err(|e| format!("写入标定文件 {} 失败: {e}", p.display()))
    }

    /// 安装旋转四元数 `q_mount`（将传感器系向量旋至头体系：`v_head = q_mount * v_sensor * q_mount⁻¹`）。
    #[inline]
    pub fn mount_quat(&self) -> Quat {
        Quat::from_ypr_deg(
            self.mount_ypr_deg[0],
            self.mount_ypr_deg[1],
            self.mount_ypr_deg[2],
        )
    }

    /// 设置安装旋转四元数（同步回写 `mount_ypr_deg` 供 GUI 展示与持久化）。
    pub fn set_mount_quat(&mut self, q: Quat) {
        let (y, p, r) = q.to_ypr_deg();
        self.mount_ypr_deg = [y, p, r];
    }

    /// 对原始 6 轴 IMU 样本执行零偏扣除与安装外参旋转（输出头体系 `accel_g, gyro_dps`）。
    #[inline]
    pub fn apply_raw_imu(&self, accel_g: Vec3, gyro_dps: Vec3) -> (Vec3, Vec3) {
        let a_corr = [
            accel_g[0] - self.accel_bias_g[0],
            accel_g[1] - self.accel_bias_g[1],
            accel_g[2] - self.accel_bias_g[2],
        ];
        let g_corr = [
            gyro_dps[0] - self.gyro_bias_dps[0],
            gyro_dps[1] - self.gyro_bias_dps[1],
            gyro_dps[2] - self.gyro_bias_dps[2],
        ];
        let qm = self.mount_quat();
        (qm.rotate(a_corr), qm.rotate(g_corr))
    }

    /// 对外部预融合四元数（如 AirPods Pro / CoreMotion / `mousepods`）应用安装外参与偏航归零。
    ///
    /// 约定：`q_device` 表示 `sensor→world`，`q_mount` 表示 `sensor→head`，
    /// 则 `q_head_to_world = Rz(yaw_tare) * q_device * q_mount⁻¹`。
    #[inline]
    pub fn apply_fused_pose(&self, q_device: Quat) -> Quat {
        let q_head = q_device.mul(self.mount_quat().conj()).normalize();
        q_head.yaw_offset(self.yaw_tare_deg)
    }
}

/// 由静止水平佩戴时测得的传感器比力向量 `g_sensor`（朝向头顶的 +1 g 方向）构造倾斜对齐四元数，
/// 并叠加已知的水平安装方位角 `mount_yaw_deg`（度），使水平静止时头体系比力精确对齐 `[0, 0, +1]`。
pub fn mount_quat_from_gravity(g_sensor: Vec3, mount_yaw_deg: f64) -> Option<Quat> {
    let n = norm(g_sensor);
    if n < 0.5 || n > 1.5 {
        return None;
    }
    let u = scale(g_sensor, 1.0 / n);
    let target = [0.0, 0.0, 1.0];
    let c = dot(u, target).clamp(-1.0, 1.0);
    let q_tilt = if c > 1.0 - 1e-12 {
        Quat::IDENTITY
    } else if c < -1.0 + 1e-12 {
        // 芯片倒贴 180°：绕 X 轴翻转 180°
        Quat::from_axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI)
    } else {
        let axis = cross(u, target);
        let angle = norm(axis).atan2(c);
        Quat::from_axis_angle(axis, angle)
    };
    let q_yaw = Quat::from_axis_angle([0.0, 0.0, 1.0], mount_yaw_deg.to_radians());
    Some(q_yaw.mul(q_tilt).normalize())
}

/// 交互式静止标定状态（可直接序列化暴露给未来 GUI 进度条与提示）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CalibrationStatus {
    Idle,
    Collecting {
        progress: f32,
        samples: usize,
    },
    Completed {
        gyro_bias_dps: [f64; 3],
        mount_ypr_deg: [f64; 3],
        gyro_rms_dps: f64,
        accel_norm_g: f64,
    },
    Rejected {
        reason: String,
    },
}

/// 交互式静止标定器：采集 2–3 s 静止原始 IMU 样本，核验静止度并更新三轴零偏与可选水平外参。
#[derive(Debug, Clone)]
pub struct StationaryCalibrator {
    active: bool,
    start_s: Option<f64>,
    duration_s: f64,
    calibrate_mount_tilt: bool,
    mount_yaw_deg: f64,
    max_gyro_rms_dps: f64,
    max_accel_std_g: f64,
    n: usize,
    sum_g: [f64; 3],
    sum_g2: [f64; 3],
    sum_a: [f64; 3],
    sum_an2: f64,
    sum_an: f64,
    temp_sum: f64,
    temp_n: usize,
    status: CalibrationStatus,
}

impl Default for StationaryCalibrator {
    fn default() -> Self {
        Self::new()
    }
}

impl StationaryCalibrator {
    pub fn new() -> Self {
        Self {
            active: false,
            start_s: None,
            duration_s: 2.5,
            calibrate_mount_tilt: false,
            mount_yaw_deg: 0.0,
            max_gyro_rms_dps: 2.5,
            max_accel_std_g: 0.05,
            n: 0,
            sum_g: [0.0; 3],
            sum_g2: [0.0; 3],
            sum_a: [0.0; 3],
            sum_an2: 0.0,
            sum_an: 0.0,
            temp_sum: 0.0,
            temp_n: 0,
            status: CalibrationStatus::Idle,
        }
    }

    /// 启动一次交互静止校准（`duration_s` 默认建议 2.0–3.0 s）。
    pub fn start(&mut self, duration_s: f64, calibrate_mount_tilt: bool, mount_yaw_deg: f64) {
        self.active = true;
        self.start_s = None;
        self.duration_s = duration_s.clamp(0.5, 30.0);
        self.calibrate_mount_tilt = calibrate_mount_tilt;
        self.mount_yaw_deg = mount_yaw_deg;
        self.n = 0;
        self.sum_g = [0.0; 3];
        self.sum_g2 = [0.0; 3];
        self.sum_a = [0.0; 3];
        self.sum_an2 = 0.0;
        self.sum_an = 0.0;
        self.temp_sum = 0.0;
        self.temp_n = 0;
        self.status = CalibrationStatus::Collecting { progress: 0.0, samples: 0 };
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn status(&self) -> &CalibrationStatus {
        &self.status
    }

    /// 喂入一帧未扣偏、未旋转的原始传感器样本；校准结束时返回 `Some(true)` 并自动回写 `profile`。
    pub fn feed(
        &mut self,
        t_s: f64,
        raw_accel_g: Vec3,
        raw_gyro_dps: Vec3,
        temp_c: Option<f64>,
        profile: &mut CalibrationProfile,
    ) -> Option<bool> {
        if !self.active {
            return None;
        }
        let t0 = *self.start_s.get_or_insert(t_s);
        let elapsed = (t_s - t0).max(0.0);
        self.n += 1;
        for i in 0..3 {
            self.sum_g[i] += raw_gyro_dps[i];
            self.sum_g2[i] += raw_gyro_dps[i] * raw_gyro_dps[i];
            self.sum_a[i] += raw_accel_g[i];
        }
        let an = norm(raw_accel_g);
        self.sum_an += an;
        self.sum_an2 += an * an;
        if let Some(tc) = temp_c {
            self.temp_sum += tc;
            self.temp_n += 1;
        }

        if elapsed < self.duration_s {
            self.status = CalibrationStatus::Collecting {
                progress: (elapsed / self.duration_s).clamp(0.0, 0.99) as f32,
                samples: self.n,
            };
            return None;
        }

        self.active = false;
        if self.n < 32 {
            self.status = CalibrationStatus::Rejected {
                reason: format!("静止校准样本不足（仅 {} 帧）", self.n),
            };
            return Some(false);
        }
        let nf = self.n as f64;
        let mean_g = [self.sum_g[0] / nf, self.sum_g[1] / nf, self.sum_g[2] / nf];
        let mean_a = [self.sum_a[0] / nf, self.sum_a[1] / nf, self.sum_a[2] / nf];
        let mut g_var_sum = 0.0;
        for i in 0..3 {
            let v = (self.sum_g2[i] / nf - mean_g[i] * mean_g[i]).max(0.0);
            g_var_sum += v;
        }
        let gyro_rms = g_var_sum.sqrt();
        let mean_an = self.sum_an / nf;
        let accel_std = (self.sum_an2 / nf - mean_an * mean_an).max(0.0).sqrt();

        if gyro_rms > self.max_gyro_rms_dps {
            self.status = CalibrationStatus::Rejected {
                reason: format!(
                    "校准期间检测到旋转晃动（陀螺 RMS {:.2} > {:.2} dps），请保持静止重试",
                    gyro_rms, self.max_gyro_rms_dps
                ),
            };
            return Some(false);
        }
        if accel_std > self.max_accel_std_g || (mean_an - 1.0).abs() > 0.15 {
            self.status = CalibrationStatus::Rejected {
                reason: format!(
                    "校准期间加速度不稳定（|a|={:.3} g, std={:.3} g），请保持静止重试",
                    mean_an, accel_std
                ),
            };
            return Some(false);
        }

        profile.gyro_bias_dps = mean_g;
        if self.temp_n > 0 {
            profile.calibrated_temp_c = Some(self.temp_sum / self.temp_n as f64);
        }
        if self.calibrate_mount_tilt {
            if let Some(qm) = mount_quat_from_gravity(mean_a, self.mount_yaw_deg) {
                profile.set_mount_quat(qm);
            }
        }
        self.status = CalibrationStatus::Completed {
            gyro_bias_dps: profile.gyro_bias_dps,
            mount_ypr_deg: profile.mount_ypr_deg,
            gyro_rms_dps: gyro_rms,
            accel_norm_g: mean_an,
        };
        Some(true)
    }
}

/// 运行期三轴陀螺零偏慢速跟踪器（仅在静止窗口内更新，消除 X/Y 轴未补偿零偏引起的倾斜与偏航耦合）。
#[derive(Debug, Clone, Copy)]
pub struct LiveBiasTracker {
    pub enabled: bool,
    /// 一阶低通时间常数（秒，默认 2.0 s）。
    pub tau_s: f64,
    /// 最大变化率（dps/s，默认 0.5 dps/s）。
    pub max_rate_dps_per_s: f64,
    /// 零偏硬限幅（dps，默认 3.0 dps，防误判把真实旋转学成零偏）。
    pub clip_dps: f64,
}

impl Default for LiveBiasTracker {
    fn default() -> Self {
        Self {
            enabled: true,
            tau_s: 2.0,
            max_rate_dps_per_s: 0.5,
            clip_dps: 3.0,
        }
    }
}

impl LiveBiasTracker {
    /// 当上层判定处于静止态（`is_still == true`）时，用原始传感器角速度缓慢更新三轴 `profile.gyro_bias_dps`。
    pub fn update_if_still(
        &self,
        is_still: bool,
        raw_gyro_dps: Vec3,
        dt_s: f64,
        profile: &mut CalibrationProfile,
    ) {
        if !self.enabled || !is_still || dt_s <= 0.0 || dt_s > 0.1 {
            return;
        }
        let alpha = (dt_s / self.tau_s.max(1e-3)).min(1.0);
        let max_step = self.max_rate_dps_per_s * dt_s;
        for i in 0..3 {
            let err = raw_gyro_dps[i] - profile.gyro_bias_dps[i];
            let step = (err * alpha).clamp(-max_step, max_step);
            profile.gyro_bias_dps[i] =
                (profile.gyro_bias_dps[i] + step).clamp(-self.clip_dps, self.clip_dps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mount_from_gravity_aligns_tilted_pcb_to_head_up() {
        // 模拟传感器歪贴：先绕 Y 倾 25°、绕 X 倾 -15°
        let true_tilt = Quat::from_ypr_deg(0.0, 25.0, -15.0);
        let g_in_sensor = true_tilt.rotate_inv([0.0, 0.0, 1.0]);
        let qm = mount_quat_from_gravity(g_in_sensor, 0.0).expect("有效重力");
        let aligned = qm.rotate(g_in_sensor);
        assert!(
            (aligned[0]).abs() < 1e-6
                && (aligned[1]).abs() < 1e-6
                && (aligned[2] - 1.0).abs() < 1e-6,
            "对齐后应为 [0,0,1]，实得 {aligned:?}"
        );
    }

    #[test]
    fn stationary_calibrator_recovers_3axis_bias_and_rejects_motion() {
        let mut cal = StationaryCalibrator::new();
        let mut prof = CalibrationProfile::default();
        cal.start(1.0, true, 0.0);
        let true_bias = [0.65, -0.42, 0.81];
        let g_tilted = Quat::from_ypr_deg(0.0, 12.0, -8.0).rotate_inv([0.0, 0.0, 1.0]);

        let mut done = None;
        for i in 0..1700 {
            let t = i as f64 / 1600.0;
            done = cal.feed(t, g_tilted, true_bias, Some(26.5), &mut prof);
            if done.is_some() {
                break;
            }
        }
        assert_eq!(done, Some(true));
        for k in 0..3 {
            assert!((prof.gyro_bias_dps[k] - true_bias[k]).abs() < 1e-6);
        }
        let (a_head, g_head) = prof.apply_raw_imu(g_tilted, true_bias);
        assert!((a_head[2] - 1.0).abs() < 1e-5, "外参应把倾斜重力对齐至 +Z: {a_head:?}");
        assert!(norm(g_head) < 1e-6, "扣偏后静止角速度应为 0: {g_head:?}");

        // 运动状态应被拒绝，不污染现有标定档案
        let saved = prof.clone();
        cal.start(0.6, false, 0.0);
        let mut rejected = None;
        for i in 0..1200 {
            let t = i as f64 / 1600.0;
            let omega = [20.0 * (t * 10.0).sin(), 0.0, 0.0];
            rejected = cal.feed(t, [0.0, 0.0, 1.0], omega, None, &mut prof);
            if rejected.is_some() {
                break;
            }
        }
        assert_eq!(rejected, Some(false));
        assert_eq!(prof, saved, "校准被拒时不应覆盖已有标定档案");
    }

    #[test]
    fn fused_pose_calibration_applies_mount_and_yaw_tare() {
        let prof = CalibrationProfile {
            mount_ypr_deg: [90.0, 0.0, 0.0],
            yaw_tare_deg: -15.0,
            ..Default::default()
        };
        // 假设外部设备（如 AirPods Pro）报告 sensor→world = yaw +105°
        // 扣掉 +90° 安装角 ⇒ head→world = +15°，再加 yaw_tare -15° ⇒ 0°
        let q_dev = Quat::from_ypr_deg(105.0, 0.0, 0.0);
        let q_out = prof.apply_fused_pose(q_dev);
        assert!(q_out.angle_to(Quat::IDENTITY) < 1e-6);
    }
}
