//! Time-domain 3-band energy and onset analyzer.
//!
//! Splits mono-downmixed PCM blocks into low (kick-like), mid (snare-like),
//! and high (hat-like) bands using one-pole lowpass/highpass filters, then
//! emits per-lane onsets whenever a band's energy rises sharply over its
//! recent running average.

use std::f32::consts::TAU;

use crate::analyzer::{AnalysisFrame, Analyzer, Onset};
use crate::input::PcmBlock;
use crate::types::Seconds;

/// Low/mid crossover frequency (Hz). Isolates kick fundamentals (40–150 Hz).
const LOW_CUTOFF_HZ: f32 = 160.0;
/// Mid/high crossover frequency (Hz). Isolates hi-hat/cymbal energy.
const HIGH_CUTOFF_HZ: f32 = 2500.0;

/// Minimum time between consecutive onsets in the same lane (seconds).
const REFRACTORY_SECONDS: Seconds = 0.120;

/// Number of sub-blocks per PCM block used for sub-block onset localization.
const SUB_BINS: usize = 8;

/// Time constant for the adaptive recent-energy average (seconds).
const AVG_TAU_SECONDS: f32 = 0.25;

/// Minimum band RMS required before an onset can fire, per lane.
const NOISE_FLOOR: [f32; 3] = [0.02, 0.015, 0.008];

/// Required ratio of current band energy over its recent average to fire an onset.
const ONSET_RATIO_THRESHOLD: [f32; 3] = [2.0, 2.0, 2.0];

/// Required ratio of current band energy over the previous block's energy to
/// ensure we trigger on a rising edge rather than a decaying tail.
const RISE_OVER_PREV_RATIO: f32 = 1.25;

/// Three-band time-domain [`Analyzer`] producing band energies, RMS,
/// spectral flux, and kick/snare/hat-lane onsets.
#[derive(Debug, Clone)]
pub struct BandAnalyzer {
    sample_rate: u32,
    alpha_low: f32,
    alpha_high: f32,
    /// Two cascaded one-pole lowpass stages for cleaner kick isolation.
    lp_low_1: f32,
    lp_low_2: f32,
    /// One-pole lowpass stage whose complement yields the high band.
    lp_high: f32,
    /// Previous block's per-band RMS (for flux and rising-edge checks).
    prev_bands: [f32; 3],
    /// Adaptive running average of per-band RMS.
    recent_avg: [f32; 3],
    /// Last sub-bin RMS from the previous block, per lane (for sub-block edge timing).
    prev_tail_rms: [f32; 3],
    /// Media time of the last emitted onset per lane.
    last_onset_at: [Option<Seconds>; 3],
}

impl BandAnalyzer {
    /// Create a fresh analyzer with zeroed filter and onset state.
    pub fn new() -> Self {
        Self {
            sample_rate: 0,
            alpha_low: 0.0,
            alpha_high: 0.0,
            lp_low_1: 0.0,
            lp_low_2: 0.0,
            lp_high: 0.0,
            prev_bands: [0.0; 3],
            recent_avg: [0.0; 3],
            prev_tail_rms: [0.0; 3],
            last_onset_at: [None; 3],
        }
    }

    /// Reset all filter state and onset history (e.g. when starting a new track).
    pub fn reset(&mut self) {
        self.lp_low_1 = 0.0;
        self.lp_low_2 = 0.0;
        self.lp_high = 0.0;
        self.prev_bands = [0.0; 3];
        self.recent_avg = [0.0; 3];
        self.prev_tail_rms = [0.0; 3];
        self.last_onset_at = [None; 3];
    }

    fn ensure_sample_rate(&mut self, sample_rate: u32) {
        if sample_rate == self.sample_rate || sample_rate == 0 {
            return;
        }
        self.sample_rate = sample_rate;
        let sr = sample_rate as f32;
        self.alpha_low = one_pole_alpha(LOW_CUTOFF_HZ, sr);
        self.alpha_high = one_pole_alpha(HIGH_CUTOFF_HZ, sr);
    }
}

impl Default for BandAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

fn one_pole_alpha(cutoff_hz: f32, sample_rate: f32) -> f32 {
    if sample_rate <= 0.0 {
        return 0.0;
    }
    (1.0 - (-TAU * cutoff_hz / sample_rate).exp()).clamp(0.0, 1.0)
}

impl Analyzer for BandAnalyzer {
    fn analyze(&mut self, block: &PcmBlock) -> AnalysisFrame {
        let channels = usize::from(block.channels);
        if channels == 0 || block.sample_rate == 0 || block.samples.len() < channels {
            return AnalysisFrame {
                at: block.start,
                bands: [0.0; 3],
                rms: 0.0,
                flux: 0.0,
                onsets: Vec::new(),
            };
        }

        self.ensure_sample_rate(block.sample_rate);

        let frames = block.samples.len() / channels;
        let inv_channels = 1.0 / (channels as f32);
        let alpha_low = self.alpha_low;
        let alpha_high = self.alpha_high;

        let mut total_sq = 0.0_f64;
        let mut band_sq = [0.0_f64; 3];
        let mut sub_sq = [[0.0_f64; SUB_BINS]; 3];
        let mut sub_count = [0_usize; SUB_BINS];

        for (frame_idx, frame) in block.samples.chunks_exact(channels).enumerate() {
            let mono = if channels == 1 {
                frame[0]
            } else {
                frame.iter().copied().sum::<f32>() * inv_channels
            };

            // Split into low / mid / high using one-pole filters.
            self.lp_low_1 += alpha_low * (mono - self.lp_low_1);
            self.lp_low_2 += alpha_low * (self.lp_low_1 - self.lp_low_2);
            let low = self.lp_low_2;

            self.lp_high += alpha_high * (mono - self.lp_high);
            let high = mono - self.lp_high;
            let mid = self.lp_high - low;

            let m = f64::from(mono);
            total_sq += m * m;

            let vals = [f64::from(low), f64::from(mid), f64::from(high)];
            let bin = (frame_idx * SUB_BINS) / frames;
            sub_count[bin] += 1;
            for b in 0..3 {
                let sq = vals[b] * vals[b];
                band_sq[b] += sq;
                sub_sq[b][bin] += sq;
            }
        }

        let inv_frames = 1.0 / (frames as f64);
        let rms = ((total_sq * inv_frames).sqrt() as f32).clamp(0.0, 1.0);

        let mut bands = [0.0_f32; 3];
        for b in 0..3 {
            bands[b] = ((band_sq[b] * inv_frames).sqrt() as f32).clamp(0.0, 1.0);
        }

        // Half-wave rectified spectral flux across the three bands.
        let flux: f32 = bands
            .iter()
            .zip(self.prev_bands.iter())
            .map(|(&cur, &prev)| (cur - prev).max(0.0))
            .sum();

        let block_dur = block.duration();
        let mut onsets = Vec::new();

        for lane in 0..3 {
            let energy = bands[lane];
            let avg = self.recent_avg[lane];
            let prev = self.prev_bands[lane];
            let floor = NOISE_FLOOR[lane];
            let baseline = avg.max(floor * 0.5);

            // Compute per-sub-bin RMS to pinpoint the sharpest rising edge within the block.
            let mut sub_rms = [0.0_f32; SUB_BINS];
            for bin in 0..SUB_BINS {
                if sub_count[bin] > 0 {
                    sub_rms[bin] = (sub_sq[lane][bin] / (sub_count[bin] as f64)).sqrt() as f32;
                }
            }

            let sharp_over_avg = energy >= floor && energy > avg * ONSET_RATIO_THRESHOLD[lane];
            let rising_edge = energy > prev * RISE_OVER_PREV_RATIO || prev < floor * 0.5;

            if sharp_over_avg && rising_edge {
                // Find the sub-bin with the strongest positive jump.
                let mut best_bin = 0_usize;
                let mut best_jump = sub_rms[0] - self.prev_tail_rms[lane];
                for bin in 1..SUB_BINS {
                    let jump = sub_rms[bin] - sub_rms[bin - 1];
                    if jump > best_jump {
                        best_jump = jump;
                        best_bin = bin;
                    }
                }
                let onset_time = block.start + (best_bin as f64 / SUB_BINS as f64) * block_dur;

                let refractory_clear = match self.last_onset_at[lane] {
                    Some(last) => onset_time - last >= REFRACTORY_SECONDS,
                    None => true,
                };

                if refractory_clear {
                    // Combine relative rise over baseline with absolute band energy
                    // so loud kicks/snares carry higher strength than quiet hats.
                    let rel_rise = ((energy - baseline) / energy.max(1e-6)).clamp(0.0, 1.0);
                    let mag_scale = energy / (energy + 0.15);
                    let strength = (rel_rise * mag_scale).clamp(0.0, 1.0);
                    onsets.push(Onset {
                        at: onset_time,
                        lane: lane as u8,
                        strength,
                    });
                    self.last_onset_at[lane] = Some(onset_time);
                }
            }

            // Update tail RMS and running average after detection.
            self.prev_tail_rms[lane] = sub_rms[SUB_BINS - 1];
        }

        let ema_alpha = (1.0 - (-(block_dur as f32) / AVG_TAU_SECONDS).exp()).clamp(0.01, 1.0);
        for (avg, &band) in self.recent_avg.iter_mut().zip(bands.iter()) {
            *avg += ema_alpha * (band - *avg);
        }
        self.prev_bands = bands;

        AnalysisFrame {
            at: block.start,
            bands,
            rms,
            flux,
            onsets,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_block(start: Seconds, freq_hz: f32, amp: f32, sr: u32, len: usize) -> PcmBlock {
        let samples = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (TAU * freq_hz * t).sin() * amp
            })
            .collect();
        PcmBlock {
            start,
            sample_rate: sr,
            channels: 1,
            samples,
        }
    }

    #[test]
    fn separates_low_mid_and_high_tones() {
        let sr = 44100;
        let len = 1024;

        let mut low_a = BandAnalyzer::new();
        let low_frame = low_a.analyze(&sine_block(0.0, 80.0, 0.8, sr, len));
        assert!(low_frame.bands[0] > low_frame.bands[1]);
        assert!(low_frame.bands[0] > low_frame.bands[2]);

        let mut mid_a = BandAnalyzer::new();
        let mid_frame = mid_a.analyze(&sine_block(0.0, 800.0, 0.8, sr, len));
        assert!(mid_frame.bands[1] > mid_frame.bands[0]);
        assert!(mid_frame.bands[1] > mid_frame.bands[2]);

        let mut high_a = BandAnalyzer::new();
        let high_frame = high_a.analyze(&sine_block(0.0, 8000.0, 0.8, sr, len));
        assert!(high_frame.bands[2] > high_frame.bands[0]);
        assert!(high_frame.bands[2] > high_frame.bands[1]);
    }

    #[test]
    fn downmixes_stereo_to_mono() {
        let sr = 44100;
        let frames = 1024;
        // Opposite-phase channels cancel on mono downmix.
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (TAU * 100.0 * (i as f32 / sr as f32)).sin() * 0.8;
            samples.push(v);
            samples.push(-v);
        }
        let block = PcmBlock {
            start: 0.0,
            sample_rate: sr,
            channels: 2,
            samples,
        };
        let mut analyzer = BandAnalyzer::new();
        let frame = analyzer.analyze(&block);
        assert!(frame.rms < 1e-6);
        assert!(frame.onsets.is_empty());
    }

    #[test]
    fn refractory_period_blocks_rapid_double_triggers() {
        let sr = 44100;
        let len = 1024;
        let dt = len as f64 / sr as f64;
        let mut analyzer = BandAnalyzer::new();

        // Feed silence, then a kick, then silence, then another kick 50 ms later.
        for i in 0..10 {
            let silent = PcmBlock {
                start: i as f64 * dt,
                sample_rate: sr,
                channels: 1,
                samples: vec![0.0; len],
            };
            analyzer.analyze(&silent);
        }
        let f1 = analyzer.analyze(&sine_block(10.0 * dt, 80.0, 0.9, sr, len));
        assert!(f1.onsets.iter().any(|o| o.lane == 0));

        // 46 ms later (< 120 ms refractory) should not re-trigger lane 0.
        let silent = PcmBlock {
            start: 11.0 * dt,
            sample_rate: sr,
            channels: 1,
            samples: vec![0.0; len],
        };
        analyzer.analyze(&silent);
        let f2 = analyzer.analyze(&sine_block(12.0 * dt, 80.0, 0.9, sr, len));
        assert!(!f2.onsets.iter().any(|o| o.lane == 0));
    }
}
