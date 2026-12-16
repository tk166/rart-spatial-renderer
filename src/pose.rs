//! 位姿源：**用一个 trait 隔离"姿态从哪来"**。
//!
//! 真机上来自 IMU（`ICM-45686`，经有线走 S3 转 USB），开发期用：
//! - [`StaticPose`]：不动（验证 HRTF/场景是否正确）
//! - [`ReplayPose`]：从 JSONL 回放（`t_us qw qx qy qz`），**可复现地**验证转头行为
//!
//! 这样"渲染正确性"就不依赖真实硬件——这是本项目的一条老纪律：
//! **别把诊断建在不可靠的通道上**。

use rart_core::pose::math::Quat;

/// 一帧带时间戳的姿态。
#[derive(Debug, Clone, Copy)]
pub struct PoseFrame {
    pub t_us: u64,
    pub q: Quat,
}

pub trait PoseSource {
    /// 取 `t_us` 时刻的姿态（实现方可用线性/slerp 插值或直接夹端点）。
    fn at(&self, t_us: u64) -> PoseFrame;
    /// 是否已经放完（回放源用；实时源永远 `false`）。
    fn finished(&self, _t_us: u64) -> bool { false }
}

#[derive(Debug, Clone)]
pub struct StaticPose(pub Quat);

impl StaticPose {
    /// 水平偏航角（度），绕世界 `+Z` 轴旋转（与 `rart_core::pose::math` 和 `rart_core::hrtf` 的 `X前/Y左/Z上` 坐标系一致）。
    pub fn yaw_deg(deg: f64) -> Self {
        Self(Quat::from_ypr_deg(deg, 0.0, 0.0))
    }
}

impl PoseSource for StaticPose {
    fn at(&self, _t_us: u64) -> PoseFrame { PoseFrame { t_us: 0, q: self.0 } }
}

/// JSONL 回放：每行 `{"t_us":123,"q":[w,x,y,z]}`，按时间递增。
#[derive(Debug, Clone)]
pub struct ReplayPose {
    frames: Vec<PoseFrame>,
}

impl ReplayPose {
    pub fn from_jsonl(p: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = p.as_ref();
        let txt = std::fs::read_to_string(p).map_err(|e| format!("读 {} 失败: {e}", p.display()))?;
        let mut frames = Vec::new();
        for (i, line) in txt.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') { continue }
            let v: serde_json::Value = serde_json::from_str(line)
                .map_err(|e| format!("{}:{} 解析失败: {e}", p.display(), i + 1))?;
            let t_us = v.get("t_us").and_then(|x| x.as_u64())
                .ok_or_else(|| format!("{}:{} 缺 t_us", p.display(), i + 1))?;
            let q = v.get("q").and_then(|x| x.as_array())
                .ok_or_else(|| format!("{}:{} 缺 q", p.display(), i + 1))?;
            if q.len() != 4 { return Err(format!("{}:{} q 必须是 4 个分量", p.display(), i + 1)) }
            let g = |k: usize| q[k].as_f64().unwrap_or(0.0);
            frames.push(PoseFrame { t_us, q: Quat::new(g(0), g(1), g(2), g(3)).normalize() });
        }
        if frames.is_empty() { return Err("回放文件里没有帧".into()) }
        frames.sort_by_key(|f| f.t_us);
        Ok(Self { frames })
    }

    pub fn n_frames(&self) -> usize { self.frames.len() }
    pub fn duration_us(&self) -> u64 {
        match (self.frames.first(), self.frames.last()) {
            (Some(a), Some(b)) => b.t_us.saturating_sub(a.t_us),
            _ => 0,
        }
    }
}

impl PoseSource for ReplayPose {
    fn at(&self, t_us: u64) -> PoseFrame {
        let f = &self.frames;
        if t_us <= f[0].t_us { return f[0] }
        if let Some(last) = f.last() { if t_us >= last.t_us { return *last } }
        let hi = f.iter().position(|x| x.t_us >= t_us).unwrap_or(f.len() - 1);
        let (a, b) = (f[hi - 1], f[hi]);
        if b.t_us == a.t_us { return b }
        let t = (t_us - a.t_us) as f64 / (b.t_us - a.t_us) as f64;
        PoseFrame { t_us, q: a.q.slerp(b.q, t) }
    }
    fn finished(&self, t_us: u64) -> bool {
        self.frames.last().map(|f| t_us > f.t_us).unwrap_or(true)
    }
}
