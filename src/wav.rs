//! 最小 WAV 读写（16-bit PCM）。**刻意不引依赖**：离线渲染是 CI 要跑的路，越少依赖越好。
//!
//! 只支持读 16/24/32-bit PCM 与 float32、单/双声道；写 16-bit PCM。

#[derive(Debug, Clone)]
pub struct Audio {
    pub fs: f64,
    /// 逐声道样本（`channels[0]` = 左/单声道）
    pub channels: Vec<Vec<f32>>,
}

impl Audio {
    pub fn n_ch(&self) -> usize { self.channels.len() }
    pub fn frames(&self) -> usize { self.channels.first().map_or(0, |c| c.len()) }
    /// 下混成单声道（空间音频的输入是"一个声源信号"）。
    pub fn mono(&self) -> Vec<f32> {
        if self.n_ch() == 1 { return self.channels[0].clone() }
        let n = self.frames();
        (0..n).map(|i| self.channels.iter().map(|c| c[i]).sum::<f32>() / self.n_ch() as f32).collect()
    }
}

fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn rd_u16(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }

pub fn read_wav(bytes: &[u8]) -> Result<Audio, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("不是 RIFF/WAVE".into());
    }
    let (mut pos, mut fmt, mut data) = (12usize, None, None);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = rd_u32(bytes, pos + 4) as usize;
        let body = pos + 8;
        match id {
            b"fmt " => {
                if body + 16 > bytes.len() { return Err("fmt 块截断".into()) }
                fmt = Some((
                    rd_u16(bytes, body) as u32,        // 1=PCM, 3=float
                    rd_u16(bytes, body + 2) as usize,  // 声道
                    rd_u32(bytes, body + 4) as f64,    // 采样率
                    rd_u16(bytes, body + 14) as usize, // 位深
                ));
            }
            b"data" => data = Some((body, len.min(bytes.len().saturating_sub(body)))),
            _ => {}
        }
        pos = body + len + (len & 1);
    }
    let (tag, ch, fs, bits) = fmt.ok_or("缺 fmt 块")?;
    let (off, len) = data.ok_or("缺 data 块")?;
    if ch == 0 || ch > 8 { return Err(format!("声道数 {ch} 不支持")) }
    let bytes_per = bits / 8;
    if bytes_per == 0 { return Err("位深 0".into()) }
    let frames = len / (bytes_per * ch);
    let mut channels = vec![Vec::with_capacity(frames); ch];
    for f in 0..frames {
        for (c, out) in channels.iter_mut().enumerate() {
            let o = off + (f * ch + c) * bytes_per;
            let v = match (tag, bits) {
                (1, 16) => i16::from_le_bytes([bytes[o], bytes[o + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let b = [bytes[o], bytes[o + 1], bytes[o + 2], 0];
                    (i32::from_le_bytes(b) >> 8) as f32 / 8_388_608.0
                }
                (1, 32) => i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f32 / 2_147_483_648.0,
                (3, 32) => f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                (t, b) => return Err(format!("不支持 tag={t} bits={b}")),
            };
            out.push(v);
        }
    }
    Ok(Audio { fs, channels })
}

pub fn write_wav_16(a: &Audio, path: &std::path::Path) -> Result<(), String> {
    let ch = a.n_ch().max(1);
    let frames = a.frames();
    let data_len = frames * ch * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());          // PCM
    out.extend_from_slice(&(ch as u16).to_le_bytes());
    out.extend_from_slice(&(a.fs as u32).to_le_bytes());
    out.extend_from_slice(&((a.fs as u32) * ch as u32 * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&((ch * 2) as u16).to_le_bytes());               // block align
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for f in 0..frames {
        for c in 0..ch {
            let v = a.channels.get(c).and_then(|x| x.get(f)).copied().unwrap_or(0.0);
            // ⚠️ 读的时候除的是 **32768**（i16 的满量程），写也必须乘 32768，
            // 否则往返会多一个 1/32768 的系统增益误差（`[踩过]` 第一版乘 32767，
            // 往返误差 4.5e−5 超过 1 LSB，被测试逮住）。
            let s = (v.clamp(-1.0, 1.0) * 32768.0).clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    std::fs::write(path, out).map_err(|e| format!("写 {} 失败: {e}", path.display()))
}
