//! 具体头追输入后端实现：RP2040 串口、RP2040 `.bin` 抓包回放与开放 JSONL 管道。
//!
//! - 零外部依赖（默认构建保持纯系统库零 FFI），短期锁定 macOS `/dev/cu.usbmodem*`；
//! - 修复 `sa_linkdump` 的阻塞死等缺陷（`PLAN24 §11.2 P1-2`）：`stty` 显式设置 `min 0 time 1`
//!   （100 ms 读超时），遇到静默设备不会永久挂死；
//! - 同时消费 `0xA5` 传感器帧与 `0x5A` 接收板状态帧（`PLAN24 §11.2 P0-2`），自动将 `SW1` 按键
//!   （`evt::BUTTON`）转成 [`TrackerEvent::RecenterRequested`]。

use std::fs::{self, File};
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use std::process::Command;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use rart_core::pose::driver::Link;
use rart_core::pose::frame::evt;

use crate::tracker::{
    parse_tracker_jsonl_line, BackendConfig, BackendTelemetry, HeadTrackerBackend, TrackerEvent,
};

fn link_to_events(
    link: &mut Link,
    backend_name: &str,
    bytes: &[u8],
    host_ns: u64,
    prev_reboots: &mut u32,
    out: &mut Vec<TrackerEvent>,
) {
    let parsed = link.on_bytes(bytes, host_ns);
    if link.clock().reboot_count != *prev_reboots {
        *prev_reboots = link.clock().reboot_count;
        out.push(TrackerEvent::DeviceReset);
    }
    for ev in parsed.events {
        if ev.code() == evt::BUTTON {
            out.push(TrackerEvent::RecenterRequested);
        }
    }
    for s in parsed.samples {
        out.push(TrackerEvent::RawImu {
            head_us: s.head_us,
            dt_us: s.dt_us,
            accel_g: s.frame.dev.accel_g(),
            gyro_dps: s.frame.dev.gyro_dps(),
            temp_c: Some(s.frame.dev.temp_c()),
            host_ns,
        });
    }
    if !parsed.rx_stats.is_empty() {
        let mut tel = BackendTelemetry {
            backend_name: backend_name.to_string(),
            connected: true,
            sample_rate_hz: link.nominal_hz(),
            samples: link.stats.samples,
            seq_gaps: link.stats.seq_gaps,
            bad_crc: link.stats.bad_crc,
            button_presses: link.stats.button_presses,
            imu_fault: link.stats.imu_fault,
            ..Default::default()
        };
        if let Some(rx) = link.stats.last_rx_stats {
            tel.apply_rx_stats(rx);
        }
        out.push(TrackerEvent::Telemetry(tel));
    }
}

/// 离线回放 RP2040 实板 `.bin` 抓包的后端（零硬件，可供 CI 与真实听感复现）。
pub struct Rp2040BinBackend {
    name: String,
    raw: Vec<u8>,
    offset: usize,
    chunk_size: usize,
    realtime_pacing: bool,
    link: Link,
    prev_reboots: u32,
    start: Instant,
    sim_host_ns: u64,
}

impl Rp2040BinBackend {
    pub fn from_file(path: impl AsRef<Path>, realtime_pacing: bool) -> Result<Self, String> {
        let p = path.as_ref();
        let raw = fs::read(p)
            .map_err(|e| format!("读取 IMU 抓包文件 {} 失败: {e}", p.display()))?;
        if raw.is_empty() {
            return Err(format!("IMU 抓包文件 {} 为空", p.display()));
        }
        Ok(Self {
            name: format!("rp2040_bin:{}", p.display()),
            raw,
            offset: 0,
            chunk_size: 240, // ≈ 8 帧 ≈ 5 ms @1615 Hz
            realtime_pacing,
            link: Link::new(),
            prev_reboots: 0,
            start: Instant::now(),
            sim_host_ns: 0,
        })
    }
}

impl HeadTrackerBackend for Rp2040BinBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn poll(&mut self, _timeout: Duration, out: &mut Vec<TrackerEvent>) -> Result<bool, String> {
        if self.offset >= self.raw.len() {
            return Ok(false);
        }
        let end = (self.offset + self.chunk_size).min(self.raw.len());
        let host_ns = if self.realtime_pacing {
            std::thread::sleep(Duration::from_millis(5));
            self.start.elapsed().as_nanos() as u64
        } else {
            self.sim_host_ns += 5_000_000;
            self.sim_host_ns
        };
        link_to_events(
            &mut self.link,
            &self.name,
            &self.raw[self.offset..end],
            host_ns,
            &mut self.prev_reboots,
            out,
        );
        self.offset = end;
        Ok(true)
    }
}

/// 按平台枚举 USB CDC 候选串口：
/// - **macOS**（原样保持）：`/dev/cu.usbmodem*` 与 `/dev/cu.usbserial*`；
/// - **Linux**：`/dev/ttyACM*` 与 `/dev/ttyUSB*`；
/// - **Windows**：探测已存在的 `\\.\COM1..=\\.\COM32`；
/// - **WASM**：返回空列表（浏览器需通过 WebSerial JS 桥接输入）。
pub fn list_serial_candidates() -> Vec<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let mut v = Vec::new();
        if let Ok(rd) = fs::read_dir("/dev") {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("cu.usbmodem") || name.starts_with("cu.usbserial") {
                    v.push(e.path());
                }
            }
        }
        v.sort();
        v
    }
    #[cfg(target_os = "linux")]
    {
        let mut v = Vec::new();
        if let Ok(rd) = fs::read_dir("/dev") {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with("ttyACM") || name.starts_with("ttyUSB") {
                    v.push(e.path());
                }
            }
        }
        v.sort();
        v
    }
    #[cfg(target_os = "windows")]
    {
        let mut v = Vec::new();
        for idx in 1..=32u8 {
            let p = PathBuf::from(format!(r"\\.\COM{idx}"));
            if fs::metadata(&p).is_ok() {
                v.push(p);
            }
        }
        v
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

/// 将串口 tty 设为 raw + 非阻塞 100 ms 读超时（`min 0 time 1`），避免在静默端口上永久挂死。
fn configure_tty_raw_timeout(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("stty")
            .args([
                "-f",
                &path.to_string_lossy(),
                "raw",
                "-echo",
                "-ixon",
                "min",
                "0",
                "time",
                "1",
                "115200",
            ])
            .output()
            .map_err(|e| format!("执行 stty 失败: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "stty 配置 {} 失败: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        let out = Command::new("stty")
            .args([
                "-F",
                &path.to_string_lossy(),
                "raw",
                "-echo",
                "-ixon",
                "min",
                "0",
                "time",
                "1",
                "115200",
            ])
            .output()
            .map_err(|e| format!("执行 Linux stty -F 失败: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Linux stty -F 配置 {} 失败: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        // Windows 下可通过 `mode COMx BAUD=115200 PARITY=n DATA=8 STOP=1` 预配波特率（无需额外原生依赖）
        let com_arg = path
            .to_string_lossy()
            .trim_start_matches(r"\\.\")
            .to_string();
        let out = Command::new("cmd")
            .args([
                "/C",
                "mode",
                &com_arg,
                "BAUD=115200",
                "PARITY=n",
                "DATA=8",
                "STOP=1",
            ])
            .output()
            .map_err(|e| format!("执行 Windows mode 配置串口失败: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Windows mode 配置 {} 失败: {}",
                path.display(),
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = path;
        Err("当前目标平台不支持原生 USB 串口（WASM 请通过外部位姿桥接或 WebSerial 输入）".into())
    }
}

/// 自动发现正在输出合法 RP2040 v3 帧的 USB CDC 接收板（单口探测上限 350 ms，绝不阻塞死等）。
pub fn autodetect_rp2040_port() -> Result<PathBuf, String> {
    let cands = list_serial_candidates();
    if cands.is_empty() {
        return Err("未发现 /dev/cu.usbmodem* 串口设备（请检查接收板 D2 USB 连接）".into());
    }
    for p in &cands {
        // 先持有打开的 fd 再调 `stty -f`，避免 macOS USB CDC 关闭再重开时重置 termios
        let Ok(mut f) = File::open(p) else { continue };
        if configure_tty_raw_timeout(p).is_err() {
            continue;
        }
        let mut link = Link::new();
        let mut buf = [0u8; 4096];
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(350) {
            match f.read(&mut buf) {
                Ok(0) => continue, // `min 0 time 1` 100 ms 超时返回 0
                Ok(n) => {
                    let _ = link.on_bytes(&buf[..n], t0.elapsed().as_nanos() as u64);
                    if link.stats.samples >= 5 {
                        return Ok(p.clone());
                    }
                }
                Err(_) => break,
            }
        }
    }
    Err(format!(
        "扫描 {} 个候选端口（{:?}）均未解出 RP2040 v3 帧",
        cands.len(),
        cands
    ))
}

/// RP2040 接收板实机 USB CDC 后端（支持热拔插自动重连与 1 Hz `0x5A` 健康遥测）。
pub struct Rp2040SerialBackend {
    port_spec: String,
    active_path: Option<PathBuf>,
    file: Option<File>,
    name: String,
    link: Link,
    prev_reboots: u32,
    buf: Vec<u8>,
    start: Instant,
    last_telemetry_emit: Instant,
}

impl Rp2040SerialBackend {
    pub fn open(port_spec: impl Into<String>) -> Result<Self, String> {
        let port_spec = port_spec.into();
        let path = if port_spec.eq_ignore_ascii_case("auto") || port_spec.is_empty() {
            autodetect_rp2040_port()?
        } else {
            PathBuf::from(&port_spec)
        };
        let file = File::open(&path)
            .map_err(|e| format!("打开串口 {} 失败: {e}", path.display()))?;
        configure_tty_raw_timeout(&path)?;
        let name = format!("rp2040_serial:{}", path.display());
        let now = Instant::now();
        Ok(Self {
            port_spec,
            active_path: Some(path),
            file: Some(file),
            name,
            link: Link::new(),
            prev_reboots: 0,
            buf: vec![0u8; 8192],
            start: now,
            last_telemetry_emit: now,
        })
    }

    fn try_reconnect(&mut self) {
        let path = if self.port_spec.eq_ignore_ascii_case("auto") || self.port_spec.is_empty() {
            autodetect_rp2040_port().ok()
        } else {
            Some(PathBuf::from(&self.port_spec))
        };
        if let Some(p) = path {
            if let Ok(f) = File::open(&p) {
                if configure_tty_raw_timeout(&p).is_ok() {
                    self.name = format!("rp2040_serial:{}", p.display());
                    self.active_path = Some(p);
                    self.file = Some(f);
                }
            }
        }
    }
}

impl HeadTrackerBackend for Rp2040SerialBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn poll(&mut self, timeout: Duration, out: &mut Vec<TrackerEvent>) -> Result<bool, String> {
        if self.file.is_none() {
            std::thread::sleep(timeout.min(Duration::from_millis(200)));
            self.try_reconnect();
            return Ok(true);
        }
        let read_res = self.file.as_mut().unwrap().read(&mut self.buf);
        match read_res {
            Ok(0) => {
                // `min 0 time 1` 超时（100 ms 无数据）：保持在线并让上层 `tick()` 判 Stale
                if self.last_telemetry_emit.elapsed() >= Duration::from_secs(1) {
                    self.last_telemetry_emit = Instant::now();
                    out.push(TrackerEvent::Telemetry(BackendTelemetry {
                        backend_name: self.name.clone(),
                        connected: self.active_path.is_some(),
                        sample_rate_hz: self.link.nominal_hz(),
                        samples: self.link.stats.samples,
                        seq_gaps: self.link.stats.seq_gaps,
                        bad_crc: self.link.stats.bad_crc,
                        button_presses: self.link.stats.button_presses,
                        imu_fault: self.link.stats.imu_fault,
                        rx_rate_hz: self.link.stats.last_rx_stats.map(|r| r.rx_rate_hz),
                        rx_crc_bad: self.link.stats.last_rx_stats.map(|r| r.crc_bad),
                        rx_ring_ovf: self.link.stats.last_rx_stats.map(|r| r.ring_ovf),
                        rx_boot_count: self.link.stats.last_rx_stats.map(|r| r.boot_count),
                        rx_fwd_drop: self.link.stats.last_rx_stats.map(|r| r.fwd_drop),
                    }));
                }
                Ok(true)
            }
            Ok(n) => {
                let host_ns = self.start.elapsed().as_nanos() as u64;
                link_to_events(
                    &mut self.link,
                    &self.name,
                    &self.buf[..n],
                    host_ns,
                    &mut self.prev_reboots,
                    out,
                );
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => Ok(true),
            Err(_) => {
                // USB 拔出或 I/O 异常：关闭句柄、释放设备并进入自动重连（上层 tick 切 Frozen）
                self.file = None;
                out.push(TrackerEvent::Telemetry(BackendTelemetry {
                    backend_name: self.name.clone(),
                    connected: false,
                    samples: self.link.stats.samples,
                    seq_gaps: self.link.stats.seq_gaps,
                    bad_crc: self.link.stats.bad_crc,
                    button_presses: self.link.stats.button_presses,
                    imu_fault: self.link.stats.imu_fault,
                    ..Default::default()
                }));
                Ok(true)
            }
        }
    }
}

/// 开放 JSONL 标准输入后端（可无缝对接 `mousepods` / AirPods Pro CoreMotion / OSC 桥接脚本）。
///
/// 采用独立后台读行线程 + `recv_timeout`（`Open-4`），上游桥接进程静默断流时按 `timeout`
/// 及时返回空批次，驱动上层 `TrackerProcessor::tick_silence` 切入 `Frozen(Stale)`。
pub struct JsonlStdinBackend {
    start: Instant,
    rx: Receiver<Option<(String, Instant)>>,
    lines_read: u64,
    eof: bool,
}

impl Default for JsonlStdinBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonlStdinBackend {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let stdin = std::io::stdin();
            let mut lock = stdin.lock();
            let mut line = String::new();
            loop {
                line.clear();
                match lock.read_line(&mut line) {
                    Ok(0) | Err(_) => {
                        let _ = tx.send(None);
                        break;
                    }
                    Ok(_) => {
                        if tx.send(Some((line.clone(), Instant::now()))).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Self {
            start: Instant::now(),
            rx,
            lines_read: 0,
            eof: false,
        }
    }

    fn push_line(&mut self, line: &str, arrival: Instant, out: &mut Vec<TrackerEvent>) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            return;
        }
        let elapsed = arrival.saturating_duration_since(self.start);
        let host_ns = elapsed.as_nanos() as u64;
        let fallback_us = elapsed.as_micros() as u64;
        if let Ok(ev) = parse_tracker_jsonl_line(trimmed, fallback_us, host_ns) {
            self.lines_read += 1;
            out.push(ev);
        }
    }
}

impl HeadTrackerBackend for JsonlStdinBackend {
    fn name(&self) -> &str {
        "jsonl_stdin"
    }

    fn poll(&mut self, timeout: Duration, out: &mut Vec<TrackerEvent>) -> Result<bool, String> {
        if self.eof {
            return Ok(false);
        }
        match self.rx.recv_timeout(timeout) {
            Ok(Some((line, at))) => {
                self.push_line(&line, at, out);
                // 有界排空同批到达的剩余行，避免积压
                for _ in 0..63 {
                    match self.rx.try_recv() {
                        Ok(Some((l, t))) => self.push_line(&l, t, out),
                        Ok(None) => {
                            self.eof = true;
                            break;
                        }
                        Err(_) => break,
                    }
                }
                Ok(true)
            }
            Ok(None) => {
                self.eof = true;
                Ok(false)
            }
            Err(RecvTimeoutError::Timeout) => Ok(true),
            Err(RecvTimeoutError::Disconnected) => {
                self.eof = true;
                Ok(false)
            }
        }
    }
}

/// 按 [`BackendConfig`] 构造对应后端实例（单一拓展点：未来接入新耳机陀螺仪只需补一个分支）。
pub fn open_backend(cfg: &BackendConfig) -> Result<Box<dyn HeadTrackerBackend>, String> {
    match cfg {
        BackendConfig::Rp2040Serial { port } => {
            Ok(Box::new(Rp2040SerialBackend::open(port.clone())?))
        }
        BackendConfig::Rp2040Bin {
            path,
            realtime_pacing,
        } => Ok(Box::new(Rp2040BinBackend::from_file(path, *realtime_pacing)?)),
        BackendConfig::JsonlStdin => Ok(Box::new(JsonlStdinBackend::new())),
        other => Err(format!(
            "后端 {other:?} 由实时回放内建驱动直接处理，不走流式 HeadTrackerBackend"
        )),
    }
}
