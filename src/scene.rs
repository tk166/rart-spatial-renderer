//! 场景：听者 + 声源（世界坐标，米）。
//!
//! `[设计]` 这里只是**骨架**：`PLAN21 §5.1` 要求场景模型最终放在 `rart-core::scene`，
//! 让 Baker 与 Spatial Audio 共用一份（Baker 摆声源/探针，Spatial Audio 让听者漫游）。
//! 本轮的版本只够跑通渲染，**位置/朝向是唯一被消费的字段**。

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    pub name: String,
    /// 世界坐标（米）
    pub pos: [f64; 3],
    /// 增益（dB）
    #[serde(default)]
    pub gain_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scene {
    /// 听者位置（米）。朝向来自头追/位姿，不在这里。
    pub listener: [f64; 3],
    pub sources: Vec<Source>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            listener: [1.0, 0.0, 0.0],
            sources: vec![Source { name: "src0".into(), pos: [-1.0, 0.0, 0.0], gain_db: 0.0 }],
        }
    }
}

impl Scene {
    pub fn from_json_file(p: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = p.as_ref();
        let txt = std::fs::read_to_string(p).map_err(|e| format!("读 {} 失败: {e}", p.display()))?;
        serde_json::from_str(&txt).map_err(|e| format!("解析 {} 失败: {e}", p.display()))
    }
    pub fn to_json_pretty(&self) -> String { serde_json::to_string_pretty(self).unwrap_or_default() }
    pub fn source(&self, i: usize) -> Option<&Source> { self.sources.get(i) }
}
