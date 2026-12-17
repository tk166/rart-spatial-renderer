# rart-spatial

> 📄 **文档不放在本仓**：架构、验收标准、排查记录统一在
> `/Users/tkalpha/prj/261204-space-audio/doc/`（demo 工程）。
> 本仓只放干净的代码；临时产物/数据集在 `/Users/tkalpha/prj/261208-sa-temp/`。

**RART Spatial Audio** —— 实时房间声学 + HRTF 渲染、头追、3D 场景漫游。

架构见 `rart-core/doc/PLAN21_全链路架构_RART_Core_Baker_SpatialAudio.md`。

## 现状（M3 骨架）

| 能力 | 状态 |
|---|---|
| 产物 + 场景 → 双耳引擎（直达 + 一阶镜面 + 晚期尾）| ✅ `engine.rs` |
| 头追位姿源：静止 / **JSONL 回放** | ✅ `pose.rs`（真机 IMU 待接）|
| 离线渲染（WAV 进 → 双耳 WAV 出）| ✅ `wav.rs` + `render` 子命令 |
| 实时播放（系统音频设备）| ✅ `realtime.rs`（`--features realtime` 启用 `cpal` + 无锁 SPSC 位姿通道；默认构建保持零外部依赖）|
| 3D 场景渲染（贴图 / 漫游）| ❌ 未做（`PLAN21 §4.4`，M4）|
| 多声源同时渲染 | ❌ 只渲染单声源（`engine` 已按 `--src` 参数化）|

## 用法

```bash
rart-spatial info    <bundle_dir>            # 产物体检（几何/材质/极点/T60）
rart-spatial scene                           # 打印示例场景 JSON
rart-spatial render  --bundle <dir> --hrtf <x.sahrf> \
                     --in in.wav --out out.wav \
                     [--scene scene.json] [--pose poses.jsonl] [--yaw-deg 25] [--src 0]

# 实时低延迟试听（需 --features realtime）
cargo run --release --features realtime -- devices
cargo run --release --features realtime -- play \
                     --bundle <dir> --hrtf <x.sahrf> --in in.wav \
                     [--scene scene.json] [--pose poses.jsonl | --orbit-dps 45 | --pose-stdin] \
                     [--block 128] [--pose-buffer-ms 3.0] [--loop]
```

`--pose` 是 JSONL 回放，一行一帧：

```json
{"t_us": 0,     "q": [1, 0, 0, 0]}
{"t_us": 20000, "q": [0.9962, 0, 0.0872, 0]}
```

**用回放而不是真硬件来做验收**，是为了让"渲染正确性"不依赖不可靠的通道（老纪律：
别把诊断建在不可靠的通道上）。

## 两个必须知道的接缝

### ① 产物里**没有**早期反射，运行时自己算

`.sabundle` 只有几何 / 材质 / 极点 / 核。一阶反射要在**建引擎时**用
`rart_core::geom::early::first_order` 现算（镜像源 + 遮挡射线）。

- 频率：**载入/场景变更时一次**，不是每块；
- ⛔ 绝不能在音频线程里做（`PLAN21 §4.3`）；
- 后果：产物**没有**记录"当时用什么源/听点位置烘的"——所以换摆位不需要重烘，
  但**衍射边**将来要进产物（那是另一回事，见 `PLAN21 §2.2`）。

### ② `EarlyTap::direction` 与 `Tap::direction` **方向相反**

| 结构 | 语义 |
|---|---|
| `EarlyTap::direction` | **反射点 → 听点**（声波传播方向）|
| `Tap::direction` | **听点 → 镜像源**（HRTF 查询方向）|

⇒ 转换时要取反（`engine.rs::tap_from_early`）。弄反的后果是**左右声像镜像**，
听感"反了但说不出哪不对"，而且不会报错。

## 判据（`cargo test`）

| 测试 | 盯什么 |
|---|---|
| `wav_roundtrip` | 16-bit 量化误差 ≤ 1 LSB（写/读必须同用 32768 基准）|
| `scene_json_roundtrip` / `static_yaw_is_rotation_about_y` | 场景与坐标系（yaw +90° 把 +x 转到 −z）|
| `replay_pose_interpolates_and_clamps` | slerp 中点、超出范围夹端点（不能返回 None）|
| `engine_renders_binaural_from_synthetic_bundle` | 鞋盒 ⇒ **6 个平面组 / 6 条一阶反射**；非静音、无 NaN、左右能量比 ≠ 0 dB、转头改变输出 |
| `cli_renders_wav_end_to_end` | 真二进制跑 `render`：双耳、不削波、`一阶反射 6 条` |
| `bundle_roundtrip_preserves_geometry` | 产物写→读逐字段一致 |
| `engine_rejects_missing_source` | 缺声源要给可读错误 |

## 构建注意

`build.rs` 必须给本 crate 加 **rpath**：`rart-core` 的 `-Wl,-rpath` **不会传给下游**
（`rustc-link-arg` 是包内的），不写就「链接成功、一运行 `dyld: Library not loaded` → SIGABRT」。
找不到 core 源码树时用 `RART_CORE_DIR` 指定。

## 依赖关系

```
rart-spatial → rart-core（features: render, hrtf, pose, runtime；现在是 path 依赖）
```

## 许可证（License）

本项目采用 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 强传染性开源协议发布，详见 [LICENSE](LICENSE)。任何分发或基于本项目的衍生作品均须遵循 GPL-3.0 条款公开相应源代码。
