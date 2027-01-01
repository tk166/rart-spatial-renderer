//! Shared FOA reflections. Both banks follow the same direct delay ramp, even
//! when the nearest source changes while a worker snapshot is in flight.
use super::{EarlyTapDto, Tap};
use rart_core::render::split::Butter3;
use rart_core::room::absorption::OCTAVE_CENTERS_HZ;

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn butter2(fs: f64, fc: f64, highpass: bool) -> Self {
        let k = (std::f64::consts::PI * fc / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k2);
        let (b0, b1, b2) = if highpass {
            (norm, -2.0 * norm, norm)
        } else {
            let b = k2 * norm;
            (b, 2.0 * b, b)
        };
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k2) * norm;
        Self { b0, b1, b2, a1, a2, z1: 0.0, z2: 0.0 }
    }

    /// Exact 2nd-order allpass matching `LP_LR4(z) + HP_LR4(z)` to machine precision (`< 1e-14`),
    /// replacing 4 biquads + 2 buffer copies per allpass stage with a single biquad.
    fn lr4_allpass(fs: f64, fc: f64) -> Self {
        let k = (std::f64::consts::PI * fc / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + std::f64::consts::SQRT_2 * k + k2);
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - std::f64::consts::SQRT_2 * k + k2) * norm;
        Self { b0: a2, b1: a1, b2: 1.0, a1, a2, z1: 0.0, z2: 0.0 }
    }
}

#[derive(Clone, Copy)]
struct Lr4Pair {
    s1: Biquad,
    s2: Biquad,
}

impl Lr4Pair {
    fn new(fs: f64, fc: f64, highpass: bool) -> Self {
        let b = Biquad::butter2(fs, fc, highpass);
        Self { s1: b, s2: b }
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        self.s2.step(self.s1.step(x))
    }
}

/// Zero-copy, in-register 6-band LR4 crossover with exact 1-biquad allpass phase alignment
/// (algebraically identical to `rart_core::render::stream::StreamSplit`, 2× fewer biquads & zero memcpys).
#[derive(Clone)]
struct FastSplit6 {
    fs: f64,
    hp: [Lr4Pair; 5],
    lp: [Lr4Pair; 5],
    // Band 0: 4 APs (e1..e4), Band 1: 3 APs (e2..e4), Band 2: 2 APs (e3..e4), Band 3: 1 AP (e4)
    ap0: [Biquad; 4],
    ap1: [Biquad; 3],
    ap2: [Biquad; 2],
    ap3: Biquad,
}

impl FastSplit6 {
    fn new(fs: f64, centers: [f64; 6]) -> Self {
        let edges: [f64; 5] = std::array::from_fn(|i| (centers[i] * centers[i + 1]).sqrt());
        let hp = std::array::from_fn(|i| Lr4Pair::new(fs, edges[i], true));
        let lp = std::array::from_fn(|i| Lr4Pair::new(fs, edges[i], false));
        let ap = |idx: usize| Biquad::lr4_allpass(fs, edges[idx]);
        Self {
            fs,
            hp,
            lp,
            ap0: [ap(1), ap(2), ap(3), ap(4)],
            ap1: [ap(2), ap(3), ap(4)],
            ap2: [ap(3), ap(4)],
            ap3: ap(4),
        }
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> [f64; 6] {
        let mut b0 = self.lp[0].step(x);
        let n1 = self.hp[0].step(x);

        let mut b1 = self.lp[1].step(n1);
        let n2 = self.hp[1].step(n1);

        let mut b2 = self.lp[2].step(n2);
        let n3 = self.hp[2].step(n2);

        let mut b3 = self.lp[3].step(n3);
        let n4 = self.hp[3].step(n3);

        let b4 = self.lp[4].step(n4);
        let b5 = self.hp[4].step(n4);

        for f in &mut self.ap0 {
            b0 = f.step(b0);
        }
        for f in &mut self.ap1 {
            b1 = f.step(b1);
        }
        for f in &mut self.ap2 {
            b2 = f.step(b2);
        }
        b3 = self.ap3.step(b3);

        [b0, b1, b2, b3, b4, b5]
    }

    fn copy_state_from(&mut self, other: &Self) {
        if (self.fs - other.fs).abs() > 0.5 {
            return;
        }
        self.hp = other.hp;
        self.lp = other.lp;
        self.ap0 = other.ap0;
        self.ap1 = other.ap1;
        self.ap2 = other.ap2;
        self.ap3 = other.ap3;
    }
}

struct Path {
    tap: EarlyTapDto,
    hp: Option<Butter3>,
}

pub(super) struct LiveEarly {
    fs: f64,
    block: usize,
    split: FastSplit6,
    history: Vec<[f64; 6]>,
    cursor: usize,
    current: Vec<Path>,
    previous: Vec<Path>,
    hp: Option<Butter3>,
    fade: usize,
    length: usize,
    direct: f64,
    target: f64,
}

impl LiveEarly {
    pub fn new(
        fs: f64,
        block: usize,
        capacity: usize,
        direct: f64,
        taps: &[Tap],
        fx: Option<f64>,
    ) -> Self {
        let block = block.max(1);
        let split = FastSplit6::new(fs, OCTAVE_CENTERS_HZ);
        let hp = fx.map(|fc| Butter3::new(fs, fc, true));
        let capacity = capacity.max(taps.len());
        let mut current = Vec::with_capacity(capacity);
        let mut max_gap = 0.22_f64;
        for t in taps {
            let delay_s = (t.delay_s - direct).max(0.0);
            max_gap = max_gap.max(delay_s);
            current.push(Path {
                tap: EarlyTapDto {
                    delay_s,
                    gain: t.gain,
                    direction: t.direction,
                },
                hp,
            });
        }
        // 块写优先（先写 block 帧再读 cursor0 - (i + 2)），环长需额外预留 + block 帧防止边界覆盖未读抽头。
        let history_len =
            (((max_gap + direct.max(0.22)) * fs).ceil() as usize + block + 4).next_power_of_two();
        Self {
            fs,
            block,
            split,
            history: vec![[0.; 6]; history_len],
            cursor: 0,
            current,
            previous: Vec::with_capacity(capacity),
            hp,
            fade: 0,
            length: 0,
            direct: direct * fs,
            target: direct * fs,
        }
    }

    pub fn warm_from(&mut self, old: &Self) {
        self.split.copy_state_from(&old.split);
        self.direct = old.direct;
        let n = self.history.len().min(old.history.len());
        let start = self.history.len() - n;
        let end = old.cursor;
        let recent = end.min(n);
        self.history[start..start + n - recent]
            .copy_from_slice(&old.history[old.history.len() - (n - recent)..]);
        self.history[start + n - recent..].copy_from_slice(&old.history[end - recent..end]);
        self.cursor = 0;
    }

    pub fn fading(&self) -> bool {
        self.fade < self.length
    }

    pub fn accepts(&self, taps: &[EarlyTapDto]) -> bool {
        let max_samples = self.history.len().saturating_sub(self.block + 4) as f64;
        taps.len() <= self.previous.capacity()
            && taps.iter().all(|t| {
                t.delay_s >= 0.
                    && (t.delay_s + 0.22) * self.fs <= max_samples
                    && t.direction.iter().chain(&t.gain).all(|v| v.is_finite())
            })
    }

    pub fn swap(&mut self, taps: &[EarlyTapDto], length: usize) {
        std::mem::swap(&mut self.current, &mut self.previous);
        self.current.clear();
        for tap in taps {
            self.current.push(Path {
                tap: tap.clone(),
                hp: self.hp,
            });
        }
        self.fade = 0;
        self.length = length;
    }

    pub fn set_direct(&mut self, delay: f64) {
        self.target = (delay * self.fs).min((self.fs * 0.22).ceil());
    }

    pub fn render(&mut self, input: &[f32], [w, y, z, x]: [&mut [f32]; 4]) {
        let n = input.len();
        // Match StreamEngine's per-block direct_delay_cur slew limit.
        let limit = 0.015 * n as f64;
        let delta = (self.target - self.direct).clamp(-limit, limit);
        let mask = self.history.len() - 1;
        let cursor0 = self.cursor;

        // 1) 单遍零拷贝分带并直接写入循环历史（L1 缓存友好）。
        for k in 0..n {
            let s = input[k];
            let xf = if s.is_finite() { s as f64 } else { 0.0 };
            self.history[(cursor0 + k) & mask] = self.split.step(xf);
        }

        // 2) 稳态快路径（听者未移动且无早反交叉淡化）：
        //    每条反射抽头延迟 (i, f) 与 4 点拉格朗日权重整块恒定；
        //    利用滑动窗口复用前 3 步的 6 带点积，每样本仅需 1 次 6 带点积（相比 4 次点积提速 ~4×）。
        if delta == 0.0 && self.fade >= self.length {
            let direct = self.direct;
            let hist = &self.history;
            for path in &mut self.current {
                let t = &path.tap;
                let g = t.gain;
                let delay = direct + t.delay_s * self.fs;
                let i = delay as usize;
                let f = delay - i as f64;
                let dx = t.direction[0] as f32;
                let dy = t.direction[1] as f32;
                let dz = t.direction[2] as f32;
                let dot6 = |idx: usize| -> f64 {
                    let fr = &hist[idx & mask];
                    fr[0] * g[0]
                        + fr[1] * g[1]
                        + fr[2] * g[2]
                        + fr[3] * g[3]
                        + fr[4] * g[4]
                        + fr[5] * g[5]
                };

                if i == 0 {
                    let w0 = 1.0 - f;
                    let w1 = f;
                    let mut u_prev = dot6(cursor0.wrapping_sub(1));
                    if let Some(hp) = &mut path.hp {
                        for k in 0..n {
                            let u_cur = dot6(cursor0.wrapping_add(k));
                            let sample = hp.step(u_cur * w0 + u_prev * w1);
                            u_prev = u_cur;
                            let v = sample as f32;
                            w[k] += v;
                            y[k] += v * dy;
                            z[k] += v * dz;
                            x[k] += v * dx;
                        }
                    } else {
                        for k in 0..n {
                            let u_cur = dot6(cursor0.wrapping_add(k));
                            let v = (u_cur * w0 + u_prev * w1) as f32;
                            u_prev = u_cur;
                            w[k] += v;
                            y[k] += v * dy;
                            z[k] += v * dz;
                            x[k] += v * dx;
                        }
                    }
                } else {
                    let c0 = -f * (f - 1.0) * (f - 2.0) / 6.0;
                    let c1 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
                    let c2 = -(f + 1.0) * f * (f - 2.0) / 2.0;
                    let c3 = (f + 1.0) * f * (f - 1.0) / 6.0;
                    let mut u_m2 = dot6(cursor0.wrapping_sub(i + 2));
                    let mut u_m1 = dot6(cursor0.wrapping_sub(i + 1));
                    let mut u_0 = dot6(cursor0.wrapping_sub(i));
                    let base = cursor0.wrapping_sub(i - 1);
                    if let Some(hp) = &mut path.hp {
                        for k in 0..n {
                            let u_p1 = dot6(base.wrapping_add(k));
                            let sample = hp.step(c0 * u_p1 + c1 * u_0 + c2 * u_m1 + c3 * u_m2);
                            u_m2 = u_m1;
                            u_m1 = u_0;
                            u_0 = u_p1;
                            let v = sample as f32;
                            w[k] += v;
                            y[k] += v * dy;
                            z[k] += v * dz;
                            x[k] += v * dx;
                        }
                    } else {
                        for k in 0..n {
                            let u_p1 = dot6(base.wrapping_add(k));
                            let v = (c0 * u_p1 + c1 * u_0 + c2 * u_m1 + c3 * u_m2) as f32;
                            u_m2 = u_m1;
                            u_m1 = u_0;
                            u_0 = u_p1;
                            w[k] += v;
                            y[k] += v * dy;
                            z[k] += v * dz;
                            x[k] += v * dx;
                        }
                    }
                }
            }
            self.cursor = (cursor0 + n) & mask;
            return;
        }

        // 3) 动态漫游/淡化通用路径（支持每样本直达延迟斜坡与双库等功率交叉淡化）。
        for k in 0..n {
            let cur = (cursor0 + k) & mask;
            let direct = self.direct + delta * ((k + 1) as f64 / n as f64);
            let (new, old) = if self.fade < self.length {
                let angle = std::f64::consts::FRAC_PI_2 * self.fade as f64 / self.length as f64;
                self.fade += 1;
                angle.sin_cos()
            } else {
                (1., 0.)
            };
            for (paths, weight) in [(&mut self.current, new), (&mut self.previous, old)] {
                if weight == 0. && self.fade >= self.length {
                    continue;
                }
                for path in paths {
                    let t = &path.tap;
                    let delay = direct + t.delay_s * self.fs;
                    let i = delay as usize;
                    let f = delay - i as f64;
                    let at = |back| {
                        let frame = &self.history[cur.wrapping_sub(back) & mask];
                        let mut sum = 0.;
                        for b in 0..6 {
                            sum += frame[b] * t.gain[b];
                        }
                        sum
                    };
                    // Four-point Lagrange, causal linear fallback below one sample.
                    let mut sample = if i == 0 {
                        at(0) * (1. - f) + at(1) * f
                    } else {
                        -at(i - 1) * f * (f - 1.) * (f - 2.) / 6.
                            + at(i) * (f + 1.) * (f - 1.) * (f - 2.) / 2.
                            - at(i + 1) * (f + 1.) * f * (f - 2.) / 2.
                            + at(i + 2) * (f + 1.) * f * (f - 1.) / 6.
                    };
                    if let Some(hp) = &mut path.hp {
                        sample = hp.step(sample);
                    }
                    let v = (sample * weight) as f32;
                    w[k] += v;
                    y[k] += v * t.direction[1] as f32;
                    z[k] += v * t.direction[2] as f32;
                    x[k] += v * t.direction[0] as f32;
                }
            }
        }
        self.cursor = (cursor0 + n) & mask;
        self.direct += delta;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_and_new_impulses_follow_live_direct_delay() {
        let fs = 48000.;
        let mut bank = LiveEarly::new(fs, 128, 2, 0., &[], None);
        let mut tap = EarlyTapDto {
            delay_s: 8. / fs,
            gain: [1.; 6],
            direction: [1., 0., 0.],
        };
        bank.swap(&[tap.clone()], 128);
        bank.set_direct(16. / fs);
        let mut w = [0.; 128];
        let mut x = [0.; 128];
        let mut y = [0.; 128];
        let mut z = [0.; 128];
        for _ in 0..10 {
            bank.render(&[0.; 128], [&mut w, &mut y, &mut z, &mut x]);
        }
        tap.delay_s = 32. / fs;
        tap.direction = [0., 1., 0.];
        bank.swap(&[tap], 128);
        let mut impulse = [0.; 128];
        impulse[0] = 1.;
        bank.render(&impulse, [&mut w, &mut y, &mut z, &mut x]);
        let onset = |s: &[f32]| s.iter().position(|v| v.abs() > 1e-6);
        assert_eq!(onset(&x), Some(24));
        assert_eq!(onset(&y), Some(48));
    }

    #[test]
    fn fast_split6_matches_core_stream_split_to_machine_precision() {
        use rart_core::render::stream::StreamSplit;
        let fs = 48_000.0;
        let mut fast = FastSplit6::new(fs, OCTAVE_CENTERS_HZ);
        let mut core = StreamSplit::new(fs, OCTAVE_CENTERS_HZ);
        core.reserve_block(128);
        let mut inp = vec![0.0f64; 128];
        inp[0] = 1.0;
        for i in 1..128 {
            inp[i] = 0.3 * (2.0 * std::f64::consts::PI * 330.0 * i as f64 / fs).sin()
                + 0.2 * (2.0 * std::f64::consts::PI * 2400.0 * i as f64 / fs).sin();
        }
        core.process_into(&inp);
        let bands = core.bands();
        let mut max_err = 0.0f64;
        for k in 0..128 {
            let got = fast.step(inp[k]);
            for b in 0..6 {
                max_err = max_err.max((got[b] - bands[b][k]).abs());
            }
        }
        assert!(
            max_err < 1e-12,
            "FastSplit6 应与 StreamSplit 逐带精确等价，max_err={max_err:.3e}"
        );
    }
}
