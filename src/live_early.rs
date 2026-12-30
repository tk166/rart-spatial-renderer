//! Shared FOA reflections. Both banks follow the same direct delay ramp, even
//! when the nearest source changes while a worker snapshot is in flight.
use super::{EarlyTapDto, Tap};
use rart_core::render::{split::Butter3, stream::StreamSplit};
use rart_core::room::absorption::OCTAVE_CENTERS_HZ;

struct Path {
    tap: EarlyTapDto,
    hp: Option<Butter3>,
}

pub(super) struct LiveEarly {
    fs: f64,
    split: StreamSplit,
    input: Vec<f64>,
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
        let mut split = StreamSplit::new(fs, OCTAVE_CENTERS_HZ);
        split.reserve_block(block);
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
        let history_len =
            (((max_gap + direct.max(0.22)) * fs).ceil() as usize + 4).next_power_of_two();
        Self {
            fs,
            split,
            input: vec![0.; block],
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
        taps.len() <= self.previous.capacity()
            && taps.iter().all(|t| {
                t.delay_s >= 0.
                    && (t.delay_s + 0.22) * self.fs <= (self.history.len() - 4) as f64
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
        for (dst, &s) in self.input.iter_mut().zip(input) {
            *dst = if s.is_finite() { s as f64 } else { 0. };
        }
        self.split.process_into(&self.input);
        let bands = self.split.bands();
        // Match StreamEngine's per-block direct_delay_cur slew limit.
        let limit = 0.015 * input.len() as f64;
        let delta = (self.target - self.direct).clamp(-limit, limit);
        let mask = self.history.len() - 1;
        for k in 0..input.len() {
            self.history[self.cursor] = std::array::from_fn(|b| bands[b][k]);
            let direct = self.direct + delta * ((k + 1) as f64 / input.len() as f64);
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
                        let frame = &self.history[self.cursor.wrapping_sub(back) & mask];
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
            self.cursor = (self.cursor + 1) & mask;
        }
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
}
