//! 具体头追输入后端实现：RP2040 串口、RP2040 `.bin` 抓包回放与开放 JSONL 管道。
//!
//! - 零外部依赖（默认构建保持纯系统库零 FFI），短期锁定 macOS `/dev/cu.usbmodem*`；
//! - 修复 `sa_linkdump` 的阻塞死等缺陷（`PLAN24 §11.2 P1-2`）：`stty` 显式设置 `min 0 time 1`
//!   （100 ms 读超时），遇到静默设备不会永久挂死；
//! - 同时消费 `0xA5` 传感器帧与 `0x5A` 接收板状态帧（`PLAN24 §11.2 P0-2`），自动将 `SW1` 按键
//!   （`evt::BUTTON`）转成 [`TrackerEvent::RecenterRequested`]。

use std::fs::{self, File};
use std::io::{BufRead, Read};
#[cfg(not(target_arch = "wasm32"))]
use std::net::{SocketAddr, UdpSocket};
#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
#[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
use std::process::Command;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use rart_core::pose::driver::Link;
use rart_core::pose::frame::evt;
use rart_core::pose::math::Quat;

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
        list_serial_ports()
            .into_iter()
            .map(|p| normalize_serial_path(&p))
            .collect()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

/// 跨平台枚举可用串口名称列表（供 GUI 下拉菜单与热切换选择）：
/// - **macOS**：`/dev/cu.usbmodem*`、`/dev/cu.usbserial*`；
/// - **Linux**：`/dev/ttyACM*`、`/dev/ttyUSB*`；
/// - **Windows**：查询注册表 `HKLM\HARDWARE\DEVICEMAP\SERIALCOMM`（`CREATE_NO_WINDOW` 无闪烁枚举全部活跃 COM 口）。
pub fn list_serial_ports() -> Vec<String> {
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut ports = Vec::new();
        if let Ok(out) = Command::new("reg")
            .args(["query", r"HKLM\HARDWARE\DEVICEMAP\SERIALCOMM"])
            .creation_flags(CREATE_NO_WINDOW)
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    if let Some(tok) = line.split_whitespace().last() {
                        let up = tok.to_ascii_uppercase();
                        if up.is_ascii()
                            && up.len() > 3
                            && up.starts_with("COM")
                            && up[3..].bytes().all(|b| b.is_ascii_digit())
                            && !ports.contains(&up)
                        {
                            ports.push(up);
                        }
                    }
                }
            }
        }
        ports.sort_by_key(|s| {
            s.get(3..)
                .and_then(|n| n.parse::<u32>().ok())
                .unwrap_or(u32::MAX)
        });
        ports
    }
    #[cfg(not(target_os = "windows"))]
    {
        list_serial_candidates()
            .into_iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    }
}

#[cfg(target_os = "windows")]
mod win_serial {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct Dcb {
        dcb_length: u32,
        baud_rate: u32,
        f_flags: u32,
        w_reserved: u16,
        xon_lim: u16,
        xoff_lim: u16,
        byte_size: u8,
        parity: u8,
        stop_bits: u8,
        xon_char: i8,
        xoff_char: i8,
        error_char: i8,
        eof_char: i8,
        evt_char: i8,
        w_reserved1: u16,
    }

    #[repr(C)]
    struct CommTimeouts {
        read_interval_timeout: u32,
        read_total_timeout_multiplier: u32,
        read_total_timeout_constant: u32,
        write_total_timeout_multiplier: u32,
        write_total_timeout_constant: u32,
    }

    const _: () = assert!(std::mem::size_of::<Dcb>() == 28);
    const _: () = assert!(std::mem::size_of::<CommTimeouts>() == 20);

    const SETDTR: u32 = 5;
    const PURGE_RXCLEAR: u32 = 0x0008;
    // fBinary (bit 0) | DTR_CONTROL_ENABLE (bits 4..=5 = 1) | RTS_CONTROL_ENABLE (bits 12..=13 = 1)
    // Clears parity, CTS/DSR/XON/XOFF flow control, null stripping, and abort-on-error bits.
    const DCB_FLAGS_RAW_DTR_RTS: u32 = 0x0001 | (1 << 4) | (1 << 12);

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCommState(h_file: *mut c_void, lp_dcb: *mut Dcb) -> i32;
        fn SetCommState(h_file: *mut c_void, lp_dcb: *const Dcb) -> i32;
        fn EscapeCommFunction(h_file: *mut c_void, dw_func: u32) -> i32;
        fn SetCommTimeouts(h_file: *mut c_void, lp_comm_timeouts: *const CommTimeouts) -> i32;
        fn PurgeComm(h_file: *mut c_void, dw_flags: u32) -> i32;
        fn SetupComm(h_file: *mut c_void, dw_in_queue: u32, dw_out_queue: u32) -> i32;
    }

    pub fn configure(file: &File) -> Result<(), String> {
        let handle = file.as_raw_handle() as *mut c_void;
        let mut dcb = Dcb {
            dcb_length: std::mem::size_of::<Dcb>() as u32,
            baud_rate: 0,
            f_flags: 0,
            w_reserved: 0,
            xon_lim: 0,
            xoff_lim: 0,
            byte_size: 0,
            parity: 0,
            stop_bits: 0,
            xon_char: 0,
            xoff_char: 0,
            error_char: 0,
            eof_char: 0,
            evt_char: 0,
            w_reserved1: 0,
        };
        unsafe {
            let _ = SetupComm(handle, 65_536, 4_096);
            if GetCommState(handle, &mut dcb) == 0 {
                return Err(format!(
                    "Win32 GetCommState 失败: {}",
                    std::io::Error::last_os_error()
                ));
            }
            dcb.dcb_length = std::mem::size_of::<Dcb>() as u32;
            dcb.baud_rate = 3_000_000;
            dcb.byte_size = 8;
            dcb.parity = 0; // NOPARITY
            dcb.stop_bits = 0; // ONESTOPBIT
            dcb.f_flags = DCB_FLAGS_RAW_DTR_RTS;

            if SetCommState(handle, &dcb) == 0 {
                // 非 3M UART 桥接芯片回退至 115200 baud
                dcb.baud_rate = 115_200;
                if SetCommState(handle, &dcb) == 0 {
                    return Err(format!(
                        "Win32 SetCommState 失败: {}",
                        std::io::Error::last_os_error()
                    ));
                }
            }

            // 显式拉高 DTR（RP2040 USB CDC 流控门控：DTR=0 不输出任何帧）
            if EscapeCommFunction(handle, SETDTR) == 0 {
                return Err(format!(
                    "Win32 EscapeCommFunction(SETDTR) 失败: {}",
                    std::io::Error::last_os_error()
                ));
            }

            let timeouts = CommTimeouts {
                read_interval_timeout: 10,
                read_total_timeout_multiplier: 0,
                read_total_timeout_constant: 20,
                write_total_timeout_multiplier: 0,
                write_total_timeout_constant: 20,
            };
            if SetCommTimeouts(handle, &timeouts) == 0 {
                return Err(format!(
                    "Win32 SetCommTimeouts 失败: {}",
                    std::io::Error::last_os_error()
                ));
            }

            // 清空打开前积压的旧缓冲字节
            let _ = PurgeComm(handle, PURGE_RXCLEAR);
        }
        Ok(())
    }
}

fn open_serial_file(path: &Path) -> std::io::Result<File> {
    #[cfg(target_os = "windows")]
    {
        fs::OpenOptions::new().read(true).write(true).open(path)
    }
    #[cfg(not(target_os = "windows"))]
    {
        File::open(path)
    }
}

#[cfg(target_os = "windows")]
fn normalize_serial_path(port_spec: &str) -> PathBuf {
    let trimmed = port_spec.trim();
    if trimmed.starts_with(r"\\.\") {
        PathBuf::from(trimmed)
    } else if trimmed.is_ascii()
        && trimmed.len() >= 4
        && trimmed[..3].eq_ignore_ascii_case("COM")
        && trimmed[3..].bytes().all(|b| b.is_ascii_digit())
    {
        PathBuf::from(format!(r"\\.\{}", trimmed.to_ascii_uppercase()))
    } else {
        PathBuf::from(trimmed)
    }
}

#[cfg(not(target_os = "windows"))]
fn normalize_serial_path(port_spec: &str) -> PathBuf {
    PathBuf::from(port_spec)
}

/// 将串口 tty 设为 raw + 非阻塞读超时（避免在静默端口上永久挂死；Windows 直调 Win32 DCB/DTR/Timeouts）。
fn configure_tty_raw_timeout(path: &Path, file: &File) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let _ = file;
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
        let _ = file;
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
        let _ = path;
        win_serial::configure(file)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (path, file);
        Err("当前目标平台不支持原生 USB 串口（WASM 请通过外部位姿桥接或 WebSerial 输入）".into())
    }
}

/// 自动发现正在输出合法 RP2040 v3 帧的 USB CDC 接收板（单口探测上限 350 ms，绝不阻塞死等）。
pub fn autodetect_rp2040_port() -> Result<PathBuf, String> {
    let cands = list_serial_candidates();
    if cands.is_empty() {
        #[cfg(target_os = "windows")]
        return Err("未发现可用 COM* 串口设备（请检查接收板 D2 USB 连接）".into());
        #[cfg(target_os = "linux")]
        return Err("未发现 /dev/ttyACM* 或 /dev/ttyUSB* 串口设备（请检查接收板 D2 USB 连接）".into());
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        return Err("未发现 /dev/cu.usbmodem* 串口设备（请检查接收板 D2 USB 连接）".into());
    }
    for p in &cands {
        // 先持有打开的 fd 再配置，避免 macOS USB CDC 关闭重开重置 termios，且 Windows 可直接对 HANDLE 调 Win32 API
        let Ok(mut f) = open_serial_file(p) else { continue };
        if configure_tty_raw_timeout(p, &f).is_err() {
            continue;
        }
        let mut link = Link::new();
        let mut buf = [0u8; 4096];
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(350) {
            let t_read = Instant::now();
            match f.read(&mut buf) {
                Ok(0) => {
                    if t_read.elapsed() < Duration::from_millis(2) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    continue;
                }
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
            normalize_serial_path(&port_spec)
        };
        let file = open_serial_file(&path)
            .map_err(|e| format!("打开串口 {} 失败: {e}", path.display()))?;
        configure_tty_raw_timeout(&path, &file)?;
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
            Some(normalize_serial_path(&self.port_spec))
        };
        if let Some(p) = path {
            if let Ok(f) = open_serial_file(&p) {
                if configure_tty_raw_timeout(&p, &f).is_ok() {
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
        let t_read = Instant::now();
        let read_res = self.file.as_mut().unwrap().read(&mut self.buf);
        match read_res {
            Ok(0) => {
                // 防止部分串口驱动立即返回 0 字节导致 100% CPU 忙等
                if t_read.elapsed() < Duration::from_millis(2) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                // 超时无数据：保持在线并让上层 `tick()` 判 Stale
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

/// 解析标准 OpenTrack UDP 48 字节小端 `6 × f64` 协议包：`[x_cm, y_cm, z_cm, yaw_deg, pitch_deg, roll_deg]`。
///
/// # 坐标系与符号约定（OpenTrack → RART 右手 Z-up 头体系 `X前 / Y左 / Z上`）
/// - **OpenTrack 协议约定**：
///   - `yaw_deg`：向右转头为正（+right）；
///   - `pitch_deg`：抬头向上为正（+up）；
///   - `roll_deg`：向右歪头（右耳下倾）为正（+right tilt）；
///   - `[x, y, z]`（单位 cm）：右 +X、上 +Y、后 +Z。
/// - **RART 头体系约定（对齐 `rart_core::pose::math::Quat::from_ypr_deg`）**：
///   - `yaw_rart`（绕 `+Z` 上轴右手定则）：向左转头为正 ⇒ `yaw_rart = -yaw_ot`；
///   - `pitch_rart`（绕 `+Y` 左耳轴右手定则）：向前低头为正 ⇒ `pitch_rart = -pitch_ot`；
///   - `roll_rart`（绕 `+X` 正前鼻轴右手定则）：向右歪头为正 ⇒ `roll_rart = roll_ot`；
///   - 位置（米）：`p_rart = [-z_cm * 0.01, -x_cm * 0.01, y_cm * 0.01]`。
pub fn parse_opentrack_udp_packet(bytes: &[u8]) -> Result<(Quat, [f64; 3]), String> {
    if bytes.len() < 48 {
        return Err(format!(
            "OpenTrack UDP 包长度不足（需 ≥48 字节，实得 {} 字节）",
            bytes.len()
        ));
    }
    let mut vals = [0.0f64; 6];
    for (i, dst) in vals.iter_mut().enumerate() {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
        let v = f64::from_le_bytes(arr);
        if !v.is_finite() {
            return Err(format!("OpenTrack UDP 第 {i} 个浮点字段非有限值"));
        }
        *dst = v;
    }
    let [x_cm, y_cm, z_cm, yaw_ot, pitch_ot, roll_ot] = vals;
    let q = Quat::from_ypr_deg(-yaw_ot, -pitch_ot, roll_ot);
    let p = [-z_cm * 0.01, -x_cm * 0.01, y_cm * 0.01];
    Ok((q, p))
}

/// OpenTrack UDP 实时头追后端（默认 `127.0.0.1:4242`，使用标准库 `UdpSocket`，20 ms 读超时保证停机即时退出）。
#[cfg(not(target_arch = "wasm32"))]
pub struct OpenTrackUdpBackend {
    socket: UdpSocket,
    local_addr: SocketAddr,
    name: String,
    start: Instant,
    packets: u64,
    bad_packets: u64,
    last_telemetry_emit: Instant,
    buf: [u8; 256],
}

#[cfg(not(target_arch = "wasm32"))]
impl OpenTrackUdpBackend {
    pub fn bind(bind_addr: impl Into<String>) -> Result<Self, String> {
        let bind_addr = bind_addr.into();
        let addr_use = if bind_addr.trim().is_empty() {
            "127.0.0.1:4242".to_string()
        } else {
            bind_addr
        };
        let socket = UdpSocket::bind(&addr_use)
            .map_err(|e| format!("绑定 OpenTrack UDP {addr_use} 失败: {e}"))?;
        socket
            .set_read_timeout(Some(Duration::from_millis(20)))
            .map_err(|e| format!("设置 OpenTrack UDP 读超时失败: {e}"))?;
        let local_addr = socket
            .local_addr()
            .map_err(|e| format!("读取 OpenTrack UDP 本地绑定地址失败: {e}"))?;
        let now = Instant::now();
        Ok(Self {
            socket,
            local_addr,
            name: format!("opentrack_udp:{local_addr}"),
            start: now,
            packets: 0,
            bad_packets: 0,
            last_telemetry_emit: now,
            buf: [0u8; 256],
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    fn handle_datagram(&mut self, n: usize, out: &mut Vec<TrackerEvent>) {
        let elapsed = self.start.elapsed();
        let t_us = elapsed.as_micros() as u64;
        let host_ns = elapsed.as_nanos() as u64;
        match parse_opentrack_udp_packet(&self.buf[..n]) {
            Ok((q, p)) => {
                self.packets += 1;
                out.push(TrackerEvent::FusedPose {
                    t_us,
                    q,
                    p,
                    quality: 0,
                    host_ns,
                });
                if self.packets == 1 || self.last_telemetry_emit.elapsed() >= Duration::from_millis(500)
                {
                    let secs = elapsed.as_secs_f64().max(1e-3);
                    self.last_telemetry_emit = Instant::now();
                    out.push(TrackerEvent::Telemetry(BackendTelemetry {
                        backend_name: self.name.clone(),
                        connected: true,
                        sample_rate_hz: self.packets as f64 / secs,
                        samples: self.packets,
                        bad_crc: self.bad_packets,
                        ..Default::default()
                    }));
                }
            }
            Err(_) => {
                self.bad_packets += 1;
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl HeadTrackerBackend for OpenTrackUdpBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn poll(&mut self, timeout: Duration, out: &mut Vec<TrackerEvent>) -> Result<bool, String> {
        let clamped = timeout.clamp(Duration::from_millis(1), Duration::from_millis(20));
        let _ = self.socket.set_read_timeout(Some(clamped));
        match self.socket.recv(&mut self.buf) {
            Ok(n) => {
                self.handle_datagram(n, out);
                // 非阻塞排空同批到达的残余 UDP 包，避免延迟堆积
                if self.socket.set_nonblocking(true).is_ok() {
                    for _ in 0..31 {
                        match self.socket.recv(&mut self.buf) {
                            Ok(m) => self.handle_datagram(m, out),
                            Err(_) => break,
                        }
                    }
                    let _ = self.socket.set_nonblocking(false);
                }
                Ok(true)
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.kind() == std::io::ErrorKind::Interrupted =>
            {
                Ok(true)
            }
            Err(e) => Err(format!("读取 OpenTrack UDP 失败: {e}")),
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
        #[cfg(not(target_arch = "wasm32"))]
        BackendConfig::OpenTrackUdp { bind_addr } => {
            Ok(Box::new(OpenTrackUdpBackend::bind(bind_addr.clone())?))
        }
        #[cfg(target_arch = "wasm32")]
        BackendConfig::OpenTrackUdp { .. } => {
            Err("WASM 目标不支持原生 UDP Socket（OpenTrack UDP）".into())
        }
        other => Err(format!(
            "后端 {other:?} 由实时回放内建驱动直接处理，不走流式 HeadTrackerBackend"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_serial_path_handles_non_ascii_without_panic() {
        assert_eq!(normalize_serial_path("串口1"), PathBuf::from("串口1"));
        assert_eq!(normalize_serial_path("äöü"), PathBuf::from("äöü"));
        #[cfg(target_os = "windows")]
        {
            assert_eq!(normalize_serial_path("com12"), PathBuf::from(r"\\.\COM12"));
            assert_eq!(normalize_serial_path(r"\\.\COM3"), PathBuf::from(r"\\.\COM3"));
        }
    }

    #[test]
    #[ignore = "需要本机已连接 RP2040 USB CDC 硬件接收板（如 Windows COM4）"]
    fn windows_live_rp2040_autodetect_and_stream_smoke() {
        let ports = list_serial_ports();
        println!("枚举串口 list_serial_ports() = {ports:?}");
        assert!(!ports.is_empty(), "未枚举到任何活跃串口");

        let mut backend =
            Rp2040SerialBackend::open("auto").expect("Rp2040SerialBackend::open(\"auto\")");
        let detected = backend.name().to_string();
        let mut events = Vec::with_capacity(128);
        let mut raw_imu_samples = 0u64;
        let mut last_tel: Option<BackendTelemetry> = None;

        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(1500) {
            events.clear();
            let keep = backend
                .poll(Duration::from_millis(20), &mut events)
                .expect("poll live RP2040");
            assert!(keep);
            for ev in events.drain(..) {
                match ev {
                    TrackerEvent::RawImu { .. } => raw_imu_samples += 1,
                    TrackerEvent::Telemetry(t) => last_tel = Some(t),
                    _ => {}
                }
            }
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let hz = raw_imu_samples as f64 / elapsed_s.max(1e-6);
        let bad_crc = backend.link.stats.bad_crc;
        let seq_gaps = backend.link.stats.seq_gaps;
        println!(
            "实机流采验收: backend={detected} | elapsed={elapsed_s:.2}s | raw_imu={raw_imu_samples} ({hz:.1} Hz) | bad_crc={bad_crc} | seq_gaps={seq_gaps} | last_tel={last_tel:?}"
        );
        assert!(
            raw_imu_samples >= 1500,
            "1.5 s 内应解码 ≥1500 帧 RawImu，实得 {raw_imu_samples}"
        );
        assert_eq!(bad_crc, 0, "实机流采不应出现 CRC 错帧，实得 {bad_crc}");

        // 验证优雅 drop 释放句柄后可立即再次 open("auto") 并继续解码
        drop(backend);
        let mut backend2 =
            Rp2040SerialBackend::open("auto").expect("re-open Rp2040SerialBackend(\"auto\")");
        let mut reopen_samples = 0u64;
        let t1 = Instant::now();
        while t1.elapsed() < Duration::from_millis(300) && reopen_samples < 50 {
            events.clear();
            assert!(backend2
                .poll(Duration::from_millis(20), &mut events)
                .expect("poll after reopen"));
            for ev in events.drain(..) {
                if matches!(ev, TrackerEvent::RawImu { .. }) {
                    reopen_samples += 1;
                }
            }
        }
        println!(
            "重开验收: backend2={} | reopen_samples={reopen_samples} in {:.0} ms",
            backend2.name(),
            t1.elapsed().as_secs_f64() * 1e3
        );
        assert!(
            reopen_samples >= 20,
            "drop 后立即重开应继续正常解码，实得 {reopen_samples}"
        );
    }
}
