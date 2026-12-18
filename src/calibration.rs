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

/// 由 3×3 右手正交旋转矩阵 `m`（满足 `v_head = m * v_sensor`）构造单位四元数（Shepperd 法）。
pub fn quat_from_rotation_matrix(m: [[f64; 3]; 3]) -> Quat {
    let trace = m[0][0] + m[1][1] + m[2][2];
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat::new(
            0.25 * s,
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
        )
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).max(1e-12).sqrt() * 2.0;
        Quat::new(
            (m[2][1] - m[1][2]) / s,
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
        )
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).max(1e-12).sqrt() * 2.0;
        Quat::new(
            (m[0][2] - m[2][0]) / s,
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
        )
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).max(1e-12).sqrt() * 2.0;
        Quat::new(
            (m[1][0] - m[0][1]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
        )
    };
    q.normalize()
}

/// 由“静止重力上方向 `z_sensor`（`+Z_head`）”与“低头点头角速度轴 `y_sensor_hint`（`+Y_head` 左耳方向）”
/// 唯一构造完整 3D 安装旋转四元数 `q_mount`（`sensor → head`，右手 `X前 / Y左 / Z上`）。
pub fn mount_quat_from_up_and_pitch_axis(z_sensor: Vec3, y_sensor_hint: Vec3) -> Option<Quat> {
    let zn = norm(z_sensor);
    if zn < 1e-6 {
        return None;
    }
    let z_s = scale(z_sensor, 1.0 / zn);
    let y_proj = [
        y_sensor_hint[0] - dot(y_sensor_hint, z_s) * z_s[0],
        y_sensor_hint[1] - dot(y_sensor_hint, z_s) * z_s[1],
        y_sensor_hint[2] - dot(y_sensor_hint, z_s) * z_s[2],
    ];
    let yn = norm(y_proj);
    if yn < 1e-6 {
        return None;
    }
    let y_s = scale(y_proj, 1.0 / yn);
    let x_s = cross(y_s, z_s);
    let xn = norm(x_s);
    if xn < 1e-6 {
        return None;
    }
    let x_s = scale(x_s, 1.0 / xn);
    // R = [x_s^T; y_s^T; z_s^T]，保证 R * x_s = [1,0,0], R * y_s = [0,1,0], R * z_s = [0,0,1]
    Some(quat_from_rotation_matrix([x_s, y_s, z_s]))
}

/// 点头动态轴系标定结果（完整 3D 安装旋转 + 诊断质量指标）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PitchAxisResult {
    pub mount_ypr_deg: [f64; 3],
    /// 检测到的点头总累积/峰谷角度幅度（度）。
    pub excursion_deg: f64,
    /// 水平面角速度主轴能量占比（`λ1/(λ1+λ2)`，越接近 1 说明点头轴向越纯）。
    pub planarity: f64,
    /// 首拍陀螺方向与低头峰值重力方向是否一致（交叉校验）。
    pub accel_sign_agreed: bool,
}

/// 交互式动态点头轴系标定状态（供 GUI 标定向导与快照序列化展示）。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum PitchAxisCalibrationStatus {
    #[default]
    Idle,
    Collecting {
        progress_deg: f64,
        samples: usize,
    },
    Completed(PitchAxisResult),
    Rejected {
        reason: String,
    },
}

/// 交互式“先低头再抬头”点头轴系标定器（配合 [`StationaryCalibrator`] 的 `+Z` 重力轴，
/// 唯一解出任意贴装姿态 PCB 的完整三维安装外参 `mount_q`）。
#[derive(Debug, Clone)]
pub struct PitchAxisCalibrator {
    z_s: Vec3,
    u1: Vec3,
    u2: Vec3,
    gyro_bias_dps: Vec3,
    m11: f64,
    m12: f64,
    m22: f64,
    active_samples: usize,
    total_samples: usize,
    last_t_s: Option<f64>,
    /// 实时累积的水平面角速度分量积分（用于首拍定号与当前点头进度展示）。
    stroke_started: bool,
    stroke_done: bool,
    first_stroke_vec: Vec3,
    first_stroke_peak_a: Vec3,
    first_stroke_peak_tilt: f64,
    sum_a_perp_dt: Vec3,
    first_stroke_angle_deg: f64,
    total_path_deg: f64,
}

impl PitchAxisCalibrator {
    /// 用步骤 1 测得的静止重力向量 `z_sensor` 与三轴零偏初始化。
    pub fn new(z_sensor: Vec3, gyro_bias_dps: Vec3) -> Result<Self, String> {
        let zn = norm(z_sensor);
        if zn < 0.5 {
            return Err("静止重力向量模长异常，无法初始化轴系标定器".into());
        }
        let z_s = scale(z_sensor, 1.0 / zn);
        // 构造垂直于 z_s 的任意正交基 (u1, u2)
        let helper = if z_s[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let u1_raw = cross(z_s, helper);
        let u1 = scale(u1_raw, 1.0 / norm(u1_raw));
        let u2 = cross(z_s, u1);
        Ok(Self {
            z_s,
            u1,
            u2,
            gyro_bias_dps,
            m11: 0.0,
            m12: 0.0,
            m22: 0.0,
            active_samples: 0,
            total_samples: 0,
            last_t_s: None,
            stroke_started: false,
            stroke_done: false,
            first_stroke_vec: [0.0; 3],
            first_stroke_peak_a: z_s,
            first_stroke_peak_tilt: 0.0,
            sum_a_perp_dt: [0.0; 3],
            first_stroke_angle_deg: 0.0,
            total_path_deg: 0.0,
        })
    }

    /// 喂入一帧未扣偏、未旋转的原始传感器样本。
    pub fn feed(&mut self, t_s: f64, raw_accel_g: Vec3, raw_gyro_dps: Vec3) {
        self.total_samples += 1;
        let dt_s = match self.last_t_s {
            Some(prev) => (t_s - prev).clamp(1e-4, 0.05),
            None => 1.0 / 1615.0,
        };
        self.last_t_s = Some(t_s);

        let g = [
            raw_gyro_dps[0] - self.gyro_bias_dps[0],
            raw_gyro_dps[1] - self.gyro_bias_dps[1],
            raw_gyro_dps[2] - self.gyro_bias_dps[2],
        ];
        // 投影到垂直于重力轴 z_s 的水平面（剔除偶然的左右摇头分量）
        let gz = dot(g, self.z_s);
        let w = [
            g[0] - gz * self.z_s[0],
            g[1] - gz * self.z_s[1],
            g[2] - gz * self.z_s[2],
        ];
        let wn = norm(w);

        if wn > 8.0 {
            let c1 = dot(w, self.u1);
            let c2 = dot(w, self.u2);
            self.m11 += c1 * c1;
            self.m12 += c1 * c2;
            self.m22 += c2 * c2;
            self.active_samples += 1;
            self.total_path_deg += wn * dt_s;
        }

        // 跟踪第一拍“低头”动作的角速度积分与最大倾斜时的加速度方向，用于无歧义定号
        if !self.stroke_done {
            if !self.stroke_started {
                if wn > 15.0 {
                    self.stroke_started = true;
                }
            }
            if self.stroke_started {
                let dtheta = scale(w, dt_s);
                let proj = if norm(self.first_stroke_vec) > 2.0 {
                    dot(w, scale(self.first_stroke_vec, 1.0 / norm(self.first_stroke_vec)))
                } else {
                    wn
                };
                // 一旦主方向角速度明显反向：
                // - 若已低头 ≥8°，标记第一拍低头结束；
                // - 若尚未达 8°（按键后的微小反向抽动），立即重置首拍状态，防止锁死后续真实低头（REV-P1-2）。
                if self.first_stroke_angle_deg >= 8.0 && proj < -8.0 {
                    self.stroke_done = true;
                } else if self.first_stroke_angle_deg < 8.0 && proj < -8.0 {
                    self.stroke_started = false;
                    self.first_stroke_vec = [0.0; 3];
                    self.first_stroke_angle_deg = 0.0;
                    self.first_stroke_peak_tilt = 0.0;
                    self.first_stroke_peak_a = self.z_s;
                    self.sum_a_perp_dt = [0.0; 3];
                } else if proj > 0.0 {
                    for i in 0..3 {
                        self.first_stroke_vec[i] += dtheta[i];
                    }
                    self.first_stroke_angle_deg = norm(self.first_stroke_vec);
                    let an = norm(raw_accel_g);
                    if an > 0.5 && an < 1.5 {
                        let a_unit = scale(raw_accel_g, 1.0 / an);
                        let az = dot(a_unit, self.z_s);
                        let a_perp = [
                            a_unit[0] - az * self.z_s[0],
                            a_unit[1] - az * self.z_s[1],
                            a_unit[2] - az * self.z_s[2],
                        ];
                        for i in 0..3 {
                            self.sum_a_perp_dt[i] += a_perp[i] * dt_s;
                        }
                        let tilt = norm(a_perp);
                        if tilt > self.first_stroke_peak_tilt {
                            self.first_stroke_peak_tilt = tilt;
                            self.first_stroke_peak_a = a_perp;
                        }
                    }
                }
            }
        }
    }

    /// 当前已检测到的点头角位移进度（度，供终端/GUI 实时反馈）。
    pub fn progress_deg(&self) -> f64 {
        self.first_stroke_angle_deg.max(self.total_path_deg * 0.5)
    }

    /// 已喂入点头轴系标定器的总样本帧数。
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    /// 结束采集并求解完整 3D 安装外参 `mount_q`，写入 `profile`。
    pub fn finish(&self, profile: &mut CalibrationProfile) -> Result<PitchAxisResult, String> {
        if self.active_samples < 30 || self.progress_deg() < 10.0 {
            return Err(format!(
                "未检测到足够幅度的点头动作（当前 {:.1}°，有效样本 {} 帧），请先向前低头约 30° 再抬回正前方",
                self.progress_deg(),
                self.active_samples
            ));
        }

        // 2×2 对称矩阵闭式主特征值/特征向量
        let trace = self.m11 + self.m22;
        if trace <= 1e-6 {
            return Err("水平面角速度能量为零，请做明显的前后点头动作".into());
        }
        let diff = self.m11 - self.m22;
        let disc = (diff * diff + 4.0 * self.m12 * self.m12).sqrt();
        let lam1 = 0.5 * (trace + disc);
        let planarity = (lam1 / trace).clamp(0.0, 1.0);
        if planarity < 0.70 {
            return Err(format!(
                "点头轴向不够单一（平面度 {:.0}% < 70%），请避免歪头、仅做正前方低头/抬头",
                planarity * 100.0
            ));
        }

        let phi = 0.5 * (2.0 * self.m12).atan2(diff);
        let (sp, cp) = phi.sin_cos();
        let mut y_s = [
            cp * self.u1[0] + sp * self.u2[0],
            cp * self.u1[1] + sp * self.u2[1],
            cp * self.u1[2] + sp * self.u2[2],
        ];
        y_s = scale(y_s, 1.0 / norm(y_s));

        // 极性定号：向前低头时角速度沿 +Y_head（左耳），同时加速度水平投影指向 -X_head，
        // 故 cross(∫ a_perp dt, z_s) 亦指向 +Y_head；两者必须一致，否则拒收防 180° 翻转（REV-P1-2）。
        let gyro_sign = dot(self.first_stroke_vec, y_s);
        let a_ref = if norm(self.sum_a_perp_dt) > 1e-4 {
            self.sum_a_perp_dt
        } else {
            self.first_stroke_peak_a
        };
        let y_from_accel = cross(a_ref, self.z_s);
        let accel_sign = dot(y_from_accel, y_s);

        if gyro_sign < 0.0 {
            y_s = scale(y_s, -1.0);
        } else if gyro_sign.abs() < 1e-6 && accel_sign < 0.0 {
            y_s = scale(y_s, -1.0);
        }
        let accel_sign_agreed = dot(y_from_accel, y_s) > 0.0;
        if !accel_sign_agreed {
            return Err(
                "点头极性核验失败（首拍陀螺方向与重力倾角相反，可能先仰头而非先低头），请先向前低头约 30° 再抬回正前方重试".into()
            );
        }

        let q_mount = mount_quat_from_up_and_pitch_axis(self.z_s, y_s)
            .ok_or_else(|| "构造三维安装旋转四元数失败".to_string())?;
        profile.set_mount_quat(q_mount);

        Ok(PitchAxisResult {
            mount_ypr_deg: profile.mount_ypr_deg,
            excursion_deg: self.progress_deg(),
            planarity,
            accel_sign_agreed,
        })
    }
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

    /// 返回最近一次静止采样的平均加速度向量（g，传感器坐标系下，即 `+Z_head` 估计）。
    pub fn mean_accel_g(&self) -> Option<Vec3> {
        if self.n == 0 {
            return None;
        }
        let nf = self.n as f64;
        Some([self.sum_a[0] / nf, self.sum_a[1] / nf, self.sum_a[2] / nf])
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

    #[test]
    fn pitch_axis_calibrator_recovers_arbitrary_3d_pcb_mount() {
        // 测试 4 种典型/极端贴装姿态（含 90° 侧贴、倒贴 180°、耳罩侧壁大倾角）
        let cases = [
            [0.0, 0.0, 0.0],
            [90.0, 10.0, -15.0],
            [-135.0, -25.0, 175.0],
            [37.0, -62.0, 85.0],
        ];
        let true_bias = [0.45, -0.32, 0.78];

        for [my, mp, mr] in cases {
            let q_true = Quat::from_ypr_deg(my, mp, mr); // sensor → head
            // 步骤 1：静止水平佩戴时，头体系重力比力 [0,0,1] 投影到传感器系
            let z_sensor = q_true.rotate_inv([0.0, 0.0, 1.0]);

            let mut pcal = PitchAxisCalibrator::new(z_sensor, true_bias).unwrap();
            let mut prof = CalibrationProfile {
                gyro_bias_dps: true_bias,
                ..Default::default()
            };

            // 步骤 2：模拟先向前低头 +35°（0.8 s），再抬回 0°（0.8 s）
            let n = 1600;
            for i in 0..n {
                let t = i as f64 / 1000.0;
                let (pitch_deg, rate_dps) = if t < 0.8 {
                    let s = t / 0.8;
                    let ang = 35.0 * 0.5 * (1.0 - (std::f64::consts::PI * s).cos());
                    let rate = 35.0 * 0.5 * (std::f64::consts::PI / 0.8) * (std::f64::consts::PI * s).sin();
                    (ang, rate)
                } else {
                    let s = (t - 0.8) / 0.8;
                    let ang = 35.0 * 0.5 * (1.0 + (std::f64::consts::PI * s).cos());
                    let rate = -35.0 * 0.5 * (std::f64::consts::PI / 0.8) * (std::f64::consts::PI * s).sin();
                    (ang, rate)
                };
                // 头体系下：绕 +Y 低头 pitch_deg，角速度 [0, rate_dps, 0]
                let q_head = Quat::from_ypr_deg(0.0, pitch_deg, 0.0);
                let a_head = q_head.rotate_inv([0.0, 0.0, 1.0]);
                let g_head = [0.0, rate_dps, 0.0];
                // 映回传感器系 + 叠加零偏
                let a_sens = q_true.rotate_inv(a_head);
                let g_sens_clean = q_true.rotate_inv(g_head);
                let g_sens = [
                    g_sens_clean[0] + true_bias[0],
                    g_sens_clean[1] + true_bias[1],
                    g_sens_clean[2] + true_bias[2],
                ];
                pcal.feed(t, a_sens, g_sens);
            }

            let res = pcal.finish(&mut prof).expect("应标定成功");
            assert!(res.planarity > 0.99, "平面度应接近 1，实得 {}", res.planarity);
            assert!(res.accel_sign_agreed, "陀螺与重力极性应一致");
            let err = prof.mount_quat().angle_to(q_true);
            assert!(
                err < 0.5,
                "贴装 [{my},{mp},{mr}] 标定误差过大：{err:.3}°（实得 {:?}）",
                res.mount_ypr_deg
            );
        }
    }

    #[test]
    fn pitch_axis_calibrator_recovers_after_small_reverse_twitch_and_rejects_inverted_nod() {
        let q_true = Quat::from_ypr_deg(90.0, 10.0, -12.0);
        let z_sensor = q_true.rotate_inv([0.0, 0.0, 1.0]);
        let bias = [0.2, -0.3, 0.5];

        // 1) 首拍先有 4° 反向小抽动，再做真正的 30° 向前低头 ⇒ 不得锁死，仍精确还原外参
        let mut pcal = PitchAxisCalibrator::new(z_sensor, bias).unwrap();
        let mut prof = CalibrationProfile {
            gyro_bias_dps: bias,
            ..Default::default()
        };
        let mut t = 0.0;
        let dt = 0.001;
        // 0.16 s × -25 dps = -4° 小仰头抽动（< 8°）
        for i in 0..160 {
            t = i as f64 * dt;
            let ang = -25.0 * t;
            let qh = Quat::from_ypr_deg(0.0, ang, 0.0);
            let a_s = q_true.rotate_inv(qh.rotate_inv([0.0, 0.0, 1.0]));
            let g_s = q_true.rotate_inv([0.0, -25.0, 0.0]);
            pcal.feed(t, a_s, [g_s[0] + bias[0], g_s[1] + bias[1], g_s[2] + bias[2]]);
        }
        // 随后 0.8 s × +40 dps = +32° 真正向前低头
        for i in 0..800 {
            t += dt;
            let ang = -4.0 + 40.0 * (i as f64 * dt);
            let qh = Quat::from_ypr_deg(0.0, ang, 0.0);
            let a_s = q_true.rotate_inv(qh.rotate_inv([0.0, 0.0, 1.0]));
            let g_s = q_true.rotate_inv([0.0, 40.0, 0.0]);
            pcal.feed(t, a_s, [g_s[0] + bias[0], g_s[1] + bias[1], g_s[2] + bias[2]]);
        }
        let res = pcal.finish(&mut prof).expect("初始小抽动后真实低头应标定成功");
        assert!(res.accel_sign_agreed);
        assert!(
            prof.mount_quat().angle_to(q_true) < 1.0,
            "带抽动还原误差过大：{:.3}°",
            prof.mount_quat().angle_to(q_true)
        );

        // 2) 若陀螺与重力极性矛盾（如陀螺轴反号/异常晃动导致 !accel_sign_agreed）⇒ 必须拒收，绝不静默写出 180° 翻转外参
        let mut pcal_bad = PitchAxisCalibrator::new(z_sensor, bias).unwrap();
        let saved = prof.clone();
        for i in 0..800 {
            let ti = i as f64 * dt;
            let ang = 35.0 * (ti / 0.8);
            let qh = Quat::from_ypr_deg(0.0, ang, 0.0);
            let a_s = q_true.rotate_inv(qh.rotate_inv([0.0, 0.0, 1.0]));
            // 故意注入反号陀螺，使首拍陀螺方向与重力倾角方向矛盾
            let g_s_bad = q_true.rotate_inv([0.0, -35.0 / 0.8, 0.0]);
            pcal_bad.feed(ti, a_s, [g_s_bad[0] + bias[0], g_s_bad[1] + bias[1], g_s_bad[2] + bias[2]]);
        }
        assert!(
            pcal_bad.finish(&mut prof).is_err(),
            "陀螺与重力极性矛盾时应被拒收而非静默 180° 翻转"
        );
        assert_eq!(prof, saved, "拒收时不得改写已有标定档案");
    }
}
