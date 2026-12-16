//! WAV 读写：直接复用 [`rart_core::audio::wav`]（`PLAN22_6 Phase 3 / S1-C` 统一入口）。

pub use rart_core::audio::wav::{encode_wav_16, read_wav, write_wav_16, Audio};
