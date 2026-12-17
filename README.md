# rart-spatial-renderer

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**RART Spatial Renderer** (`rart-spatial`) is a real-time binaural room-acoustics renderer and head-tracking host. Given a baked `.sabundle` room model from **[rart-baker](https://github.com/tk166/rart-baker)** and a `.sahrf` HRTF table, it renders physically grounded 3D headphone audio for both offline WAV export and live low-latency head-tracked playback.

Built on **[rart-core](https://github.com/tk166/rart-core)** (`render`, `hrtf`, `pose`, `runtime` features only). The default build is **100% pure Rust with zero native FFI** (links only `/usr/lib/libSystem.B.dylib` on macOS).

## What It Includes

- **Physically Grounded Binaural Rendering Engines**:
  - `BinauralEngine` (single source) & `MultiSourceEngine` (multiple sources sharing one 16-ch orthogonal FDN room tail)
  - Direct sound + 1st-order image-source early reflections with occlusion and ISO 9613-1 air absorption
  - Energy-conserving late reverberation (`conserve_first_order`) + optional low-frequency FEM pressure modes (`fem_modes.bin`) with Butterworth `f_x` crossover
  - Directional source patterns and automatic windowed-sinc HRTF resampling across 44.1 / 48 / 96 kHz
- **Hard Real-Time Audio Safety**:
  - Strictly **zero heap allocations (`allocs == 0`)** in steady-state audio callbacks, head-rotation HRIR crossfades, and `MultiSourceEngine::render_block_into`
  - Lock-free SPSC pose channel with drift-tracking `PoseClockSync`
- **Open Head-Tracking & Calibration Stack**:
  - Extensible `HeadTrackerBackend` & serializable `TrackerConfig` supporting RP2040 high-rate binary/serial IMU streams, non-blocking JSONL stdin/replay (e.g., AirPods / external trackers), static yaw, and smooth orbit
  - Interactive 3-step 3D sensor mount calibration wizard (`StationaryCalibrator` + `PitchAxisCalibrator` with twitch recovery and polarity validation)
  - `Fusion` with soft gyro-rate gating, single-channel `YawAnchor` smooth recentering, optional level-head `AutoYawRecenter`, and thread-safe `TrackerHandle` for GUI control

## How to Use

### Build & Test

```bash
# Default offline build (pure Rust, zero FFI, zero audio driver deps)
cargo build --release
cargo test

# Enable live audio playback via cpal
cargo build --release --features realtime
cargo test --features realtime
```

### Offline Binaural WAV Rendering

```bash
# Inspect a baked .sabundle room asset
rart-spatial info room.sabundle

# Print a starter scene.json template
rart-spatial scene > scene.json

# Render a mono WAV into binaural stereo WAV (static yaw or JSONL head-pose track)
rart-spatial render \
  --bundle room.sabundle \
  --hrtf hrtf.sahrf \
  --scene scene.json \
  --in input_mono.wav \
  --out output_binaural.wav \
  --yaw-deg 25
```

### Live Low-Latency Playback (`--features realtime`)

```bash
# List available audio output devices
rart-spatial devices

# Orbiting virtual head demo
rart-spatial play \
  --bundle room.sabundle \
  --hrtf hrtf.sahrf \
  --scene scene.json \
  --in input_mono.wav \
  --orbit-dps 30 --block 128 --loop

# Live RP2040 IMU head tracking with 3-step calibration wizard & face-source alignment
rart-spatial play \
  --bundle room.sabundle \
  --hrtf hrtf.sahrf \
  --scene scene.json \
  --in input_mono.wav \
  --imu-serial /dev/cu.usbmodemXXXX \
  --calibrate-wizard --face-source --block 128 --loop

# External JSONL pose stream over stdin (e.g., AirPods or custom tracker)
# Line format: {"t_us": 0, "q": [1, 0, 0, 0]}
my-pose-producer | rart-spatial play \
  --bundle room.sabundle --hrtf hrtf.sahrf --in input_mono.wav --pose-stdin --loop
```

## Ecosystem

- **[rart-core](https://github.com/tk166/rart-core)** — shared acoustics & DSP core library
- **[rart-baker](https://github.com/tk166/rart-baker)** — offline room acoustics baking & QA CLI

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE) for the full text. Any distribution or derivative work must be released under the terms of GPL-3.0.
