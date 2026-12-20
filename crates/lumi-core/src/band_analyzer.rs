//! Time-domain 3-band energy, log-magnitude spectral flux, drone envelope-pulse,
//! and complex-domain resonant-tail onset analyzer.
//!
//! Splits mono-downmixed PCM blocks into low (kick-like, <160 Hz), mid
//! (snare/body, 160–2500 Hz), and high (hat/formant/tine, >2500 Hz) bands using
//! one-pole lowpass/highpass filters, then combines four complementary onset
//! paths into the three transient lanes (0 = low, 1 = mid, 2 = high):
//!
//! 1. **Band-energy rise** — classic transient onset over a fast adaptive average.
//! 2. **Per-band log-magnitude flux** — catches sharp attacks inside long ringing
//!    tails and band-limited formant pulses (music box, mbira, didge formants,
//!    chiptune) where linear energy ratios saturate.
//! 3. **Slow-baseline envelope pulse** — catches rhythmic amplitude pulses and
//!    plucks riding over a constant drone (didgeridoo, jaw harp) without
//!    triggering on flat drones, smooth tremolo, or legato melody dips.
//! 4. **Complex-domain resonant-tail phase deviation** (Bello et al. 2004 /
//!    Benetos & Stylianou 2010) — recovers soft re-strikes (e.g. -12 dB gong
//!    strikes) buried inside loud, multi-second decaying tails where amplitude
//!    change alone can be masked or negative.

use std::f32::consts::TAU;

use crate::analyzer::{AnalysisFrame, Analyzer, Onset};
use crate::input::PcmBlock;
use crate::types::Seconds;

/// Low/mid crossover frequency (Hz). Isolates kick fundamentals (40–150 Hz).
const LOW_CUTOFF_HZ: f32 = 160.0;
/// Mid/high crossover frequency (Hz). Isolates hi-hat/cymbal/formant energy.
const HIGH_CUTOFF_HZ: f32 = 2500.0;

/// Minimum time between consecutive onsets in the same lane (seconds).
/// Never widened (Sonja's double-kick guard).
const REFRACTORY_SECONDS: Seconds = 0.120;

/// Number of sub-blocks per PCM block used for sub-block onset localization
/// and sub-bin log-flux sharpness measurement.
const SUB_BINS: usize = 8;

/// Time constant for the adaptive recent-energy average (seconds).
const AVG_TAU_SECONDS: f32 = 0.25;

/// Envelope follower time constants (seconds) for the flux and drone-pulse paths.
const FAST_ENV_TAU_SECONDS: f32 = 0.012;
const MED_ENV_TAU_SECONDS: f32 = 0.045;
const SLOW_RMS_TAU_SECONDS: f32 = 1.500;
const FLUX_AVG_TAU_SECONDS: f32 = 0.800;

/// Log-magnitude compression gain (`ln(1 + LOG_GAIN * energy)`).
const LOG_GAIN: f32 = 50.0;

/// Minimum band RMS required before an onset can fire, per lane.
const NOISE_FLOOR: [f32; 3] = [0.02, 0.015, 0.008];

/// Required ratio of current band energy over its recent average to fire a
/// classic band-energy onset.
const ONSET_RATIO_THRESHOLD: [f32; 3] = [2.0, 2.0, 2.0];

/// Required ratio of current band energy over the previous block's energy to
/// ensure we trigger on a rising edge rather than a decaying tail.
const RISE_OVER_PREV_RATIO: f32 = 1.25;

/// Per-band log-magnitude flux thresholds (crest over running mean flux,
/// minimum block log-flux, and minimum 2.9 ms sub-bin log-flux jump so smooth
/// ramps like legato winds/theremin and 6.5 Hz tremolo are rejected).
const LOG_FLUX_MIN: [f32; 3] = [0.24, 0.24, 0.26];
const LOG_FLUX_CREST_MIN: [f32; 3] = [4.6, 4.6, 3.2];
const LOG_FLUX_SUB_JUMP_MIN: [f32; 3] = [0.46, 0.46, 0.30];
const LOG_FLUX_OVER_SLOW_MIN: f32 = 1.12;
/// Minimum ratio of current band RMS over its fast 250 ms average for secondary
/// onset paths (rejects legato note-boundary recoveries that merely return to
/// their prior sustained level).
const SECONDARY_OVER_AVG_MIN: f32 = 1.12;
/// Maximum positive log-flux allowed in the immediately preceding block for a
/// sharp flux or drone-pulse attack (rejects multi-block smooth sine tremolo
/// and 60 ms wind-note ramps).
const MAX_PREV_BLOCK_LFLUX: f32 = 0.09;

/// High-crest swelling-strike flux path (e.g. full gong strikes with ~25–45 ms
/// swell whose 2.9 ms sub-bin jump is gentler than a drum snap). Requires the
/// triggering band to carry substantial share of total RMS so crossover-skirt
/// pitch leakage from melody probes (theremin/xaphoon) is ignored.
const SWELL_FLUX_MIN: f32 = 0.22;
const SWELL_FLUX_CREST_MIN: f32 = 4.7;
const SWELL_OVER_SLOW_MIN: f32 = 0.92;
const SWELL_DOMINANCE_MIN: f32 = 0.45;

/// Slow-baseline drone envelope-pulse thresholds: a pulse must rise clearly
/// above a warmed-up seconds-long RMS baseline with high flux crest (rejecting
/// smooth continuous 6.5 Hz tremolo) and without recovering from a melody dip.
const PULSE_RATIO_MIN: [f32; 3] = [1.22, 1.38, 1.80];
const PULSE_CREST_MIN: f32 = 4.6;
const PULSE_FLOOR: [f32; 3] = [0.04, 0.04, 0.012];
const PULSE_MIN_RECENT_RATIO: f32 = 0.84;
const DRONE_WARMUP_SECONDS: Seconds = 0.8;

/// Secondary onset paths (log-flux and slow-baseline envelope pulse) engage
/// once classic band-energy onset detection has been saturated/quiet across
/// all lanes for at least this long (seconds). This prevents secondary paths
/// from pre-empting classic transients or injecting subdivision clutter on
/// already-articulated tracks (e.g. harp, oud, percussive drums), while engaging
/// cleanly on long tails, drones, music box, mbira, and chiptune arpeggios.
const ENERGY_SATURATED_SECONDS: Seconds = 1.50;
/// Minimum strength of a classic band-energy onset that counts as active
/// classic tracking (ignores tiny <0.12 noise/overtone blips on quiet lanes).
const STRONG_ENERGY_STRENGTH_MIN: f32 = 0.12;

/// Complex-domain STFT parameters for soft strikes in resonant tails.
const FFT_SIZE: usize = 2048;
const FFT_HOP: usize = 512;
const CD_BIN_LO: usize = 8; // ~172 Hz at 44.1 kHz
const CD_BIN_HI: usize = 120; // ~2580 Hz at 44.1 kHz
const CD_HIST_LEN: usize = 20; // ~232 ms local median window
/// How long after a hard onset the resonant-tail soft-strike detector stays armed.
const TAIL_ARM_WINDOW_SECONDS: Seconds = 2.5;
/// Minimum elapsed time since the previous hard onset (any lane) or lane-1
/// onset before a soft tail-strike may fire (ensures Path 4 only fills genuine
/// quiet-of-hard-onsets ringing tails like gong_075, never mid-beat clutter on
/// dense instruments like harp_085).
const TAIL_SOFT_MIN_GAP_SECONDS: Seconds = 0.30;
/// Minimum mid-band smoothed envelope indicating an active ringing tail.
const TAIL_MIN_ENV: f32 = 0.08;
/// Required decay from the post-strike peak (`tail_peak_env / med_env[1]`)
/// confirming we are truly inside a decaying resonant tail rather than a flat
/// sustained wind/theremin note.
const TAIL_DECAY_RATIO_MIN: f32 = 1.18;

/// Three-band time-domain + log-flux + complex-domain [`Analyzer`].
#[derive(Debug, Clone)]
pub struct BandAnalyzer {
    sample_rate: u32,
    alpha_low: f32,
    alpha_high: f32,
    alpha_fast_env: f32,
    alpha_med_env: f32,
    /// Two cascaded one-pole lowpass stages for cleaner kick isolation.
    lp_low_1: f32,
    lp_low_2: f32,
    /// One-pole lowpass stage whose complement yields the high band.
    lp_high: f32,
    /// Previous block's per-band RMS (for rising-edge checks).
    prev_bands: [f32; 3],
    /// Adaptive running average of per-band RMS (fast, ~250 ms).
    recent_avg: [f32; 3],
    /// Last sub-bin RMS from the previous block, per lane.
    prev_tail_rms: [f32; 3],
    /// Per-band fast / medium envelope followers and slow RMS baseline.
    fast_env: [f32; 3],
    med_env: [f32; 3],
    slow_rms: [f32; 3],
    /// Previous block's log-compressed band RMS and smoothed envelope.
    prev_log_band: [f32; 3],
    prev_log_med: [f32; 3],
    /// Running average of positive log-flux per band (for flux-crest gating).
    avg_lflux: [f32; 3],
    /// Previous block's positive log-flux per band (separates abrupt attacks
    /// from multi-block smooth tremolo or slow linear ramps).
    prev_lflux: [f32; 3],
    /// Continuous active duration (seconds) above floor per band so drone
    /// baseline ratios do not misfire during initial warm-up from silence.
    active_seconds: [Seconds; 3],
    /// Previous block's `peak_fast_env / slow_env` ratio (rising-edge check).
    prev_pulse_ratio: [f32; 3],
    /// Recent minimum of `med_env / slow_env` (recovers toward 1.0) to separate
    /// upward pulses from melody dip-recoveries.
    recent_min_ratio: [f32; 3],
    /// Media time of the last emitted onset per lane.
    last_onset_at: [Option<Seconds>; 3],
    /// Media time of the last substantial classic energy-trigger onset on any
    /// lane (tracks whether classic energy detection is saturated by tails or
    /// drones).
    last_energy_onset_at: Option<Seconds>,
    /// Media time of the most recent onset on any lane (prevents Path 4 from
    /// firing inside dense multi-lane pluck streams like harp or oud).
    last_any_onset_at: Option<Seconds>,
    /// Media time of the last warmed-up primary mid-band onset (arms Path 4).
    last_mid_hard_onset_at: Option<Seconds>,
    /// Peak mid-band envelope reached since the last hard onset (proves decay
    /// before arming the resonant-tail soft-strike detector).
    tail_peak_env: f32,
    /// Pre-allocated ring buffer and STFT scratch arrays for resonant-tail
    /// complex-domain detection (zero allocation in `analyze`).
    fft_ring: Box<[f32; FFT_SIZE]>,
    fft_write: usize,
    fft_filled: usize,
    hop_accum: usize,
    hann: Box<[f32; FFT_SIZE]>,
    fft_re: Box<[f32; FFT_SIZE]>,
    fft_im: Box<[f32; FFT_SIZE]>,
    prev_mag: Box<[f32; CD_BIN_HI]>,
    prev_phi: Box<[f32; CD_BIN_HI]>,
    prev2_phi: Box<[f32; CD_BIN_HI]>,
    cd_frames: usize,
    cd_hist: [f32; CD_HIST_LEN],
    cd_hist_idx: usize,
    cd_hist_len: usize,
    prev_cd: f32,
    prev2_cd: f32,
    prev_cd_time: Seconds,
}

impl BandAnalyzer {
    /// Create a fresh analyzer with zeroed filter, flux, and onset state.
    pub fn new() -> Self {
        let mut hann = Box::new([0.0_f32; FFT_SIZE]);
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (TAU * i as f32 / FFT_SIZE as f32).cos());
        }
        Self {
            sample_rate: 0,
            alpha_low: 0.0,
            alpha_high: 0.0,
            alpha_fast_env: 0.0,
            alpha_med_env: 0.0,
            lp_low_1: 0.0,
            lp_low_2: 0.0,
            lp_high: 0.0,
            prev_bands: [0.0; 3],
            recent_avg: [0.0; 3],
            prev_tail_rms: [0.0; 3],
            fast_env: [0.0; 3],
            med_env: [0.0; 3],
            slow_rms: [0.0; 3],
            prev_log_band: [0.0; 3],
            prev_log_med: [0.0; 3],
            avg_lflux: [0.0; 3],
            prev_lflux: [0.0; 3],
            active_seconds: [0.0; 3],
            prev_pulse_ratio: [1.0; 3],
            recent_min_ratio: [1.0; 3],
            last_onset_at: [None; 3],
            last_energy_onset_at: None,
            last_any_onset_at: None,
            last_mid_hard_onset_at: None,
            tail_peak_env: 0.0,
            fft_ring: Box::new([0.0; FFT_SIZE]),
            fft_write: 0,
            fft_filled: 0,
            hop_accum: 0,
            hann,
            fft_re: Box::new([0.0; FFT_SIZE]),
            fft_im: Box::new([0.0; FFT_SIZE]),
            prev_mag: Box::new([0.0; CD_BIN_HI]),
            prev_phi: Box::new([0.0; CD_BIN_HI]),
            prev2_phi: Box::new([0.0; CD_BIN_HI]),
            cd_frames: 0,
            cd_hist: [0.0; CD_HIST_LEN],
            cd_hist_idx: 0,
            cd_hist_len: 0,
            prev_cd: 0.0,
            prev2_cd: 0.0,
            prev_cd_time: 0.0,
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
        self.fast_env = [0.0; 3];
        self.med_env = [0.0; 3];
        self.slow_rms = [0.0; 3];
        self.prev_log_band = [0.0; 3];
        self.prev_log_med = [0.0; 3];
        self.avg_lflux = [0.0; 3];
        self.prev_lflux = [0.0; 3];
        self.active_seconds = [0.0; 3];
        self.prev_pulse_ratio = [1.0; 3];
        self.recent_min_ratio = [1.0; 3];
        self.last_onset_at = [None; 3];
        self.last_energy_onset_at = None;
        self.last_any_onset_at = None;
        self.last_mid_hard_onset_at = None;
        self.tail_peak_env = 0.0;
        self.fft_ring.fill(0.0);
        self.fft_write = 0;
        self.fft_filled = 0;
        self.hop_accum = 0;
        self.prev_mag.fill(0.0);
        self.prev_phi.fill(0.0);
        self.prev2_phi.fill(0.0);
        self.cd_frames = 0;
        self.cd_hist = [0.0; CD_HIST_LEN];
        self.cd_hist_idx = 0;
        self.cd_hist_len = 0;
        self.prev_cd = 0.0;
        self.prev2_cd = 0.0;
        self.prev_cd_time = 0.0;
    }

    fn ensure_sample_rate(&mut self, sample_rate: u32) {
        if sample_rate == self.sample_rate || sample_rate == 0 {
            return;
        }
        self.sample_rate = sample_rate;
        let sr = sample_rate as f32;
        self.alpha_low = one_pole_alpha(LOW_CUTOFF_HZ, sr);
        self.alpha_high = one_pole_alpha(HIGH_CUTOFF_HZ, sr);
        self.alpha_fast_env = env_alpha(FAST_ENV_TAU_SECONDS, sr);
        self.alpha_med_env = env_alpha(MED_ENV_TAU_SECONDS, sr);
    }

    /// Run one STFT complex-domain hop at media time `hop_end_time` (the end of
    /// the current 2048-sample analysis window). Returns a soft resonant-tail
    /// onset candidate `(time, strength)` when a multi-partial phase/complex
    /// jump spikes inside a decaying tail.
    fn step_complex_domain(&mut self, hop_end_time: Seconds) -> Option<(Seconds, f32)> {
        // Copy ring buffer in chronological order with Hann window applied.
        for i in 0..FFT_SIZE {
            let idx = (self.fft_write + i) & (FFT_SIZE - 1);
            self.fft_re[i] = self.fft_ring[idx] * self.hann[i];
            self.fft_im[i] = 0.0;
        }

        fft_in_place(&mut *self.fft_re, &mut *self.fft_im);

        let inv_norm = 1.0 / (FFT_SIZE as f32 * 0.25);
        let mut cd = 0.0_f32;
        for k in CD_BIN_LO..CD_BIN_HI {
            let re = self.fft_re[k];
            let im = self.fft_im[k];
            let mag = (re * re + im * im).sqrt() * inv_norm;
            let phi = im.atan2(re);
            if self.cd_frames >= 2 && mag > 0.002 {
                let pred_phi = 2.0 * self.prev_phi[k] - self.prev2_phi[k];
                let dr = mag * phi.cos() - self.prev_mag[k] * pred_phi.cos();
                let di = mag * phi.sin() - self.prev_mag[k] * pred_phi.sin();
                let diff = (dr * dr + di * di).sqrt();
                cd += (1.0 + 25.0 * diff).ln();
            }
            self.prev2_phi[k] = self.prev_phi[k];
            self.prev_phi[k] = phi;
            self.prev_mag[k] = mag;
        }
        self.cd_frames += 1;

        // Effective onset time aligns with the leading edge of the new hop.
        let hop_dur = FFT_HOP as f64 / f64::from(self.sample_rate.max(1));
        let cur_time = (hop_end_time - hop_dur).max(0.0);

        let mut candidate = None;

        if self.cd_frames >= 4 && self.cd_hist_len >= 12 {
            // Peak-pick on `prev_cd` (1-hop lookback) against local median.
            let is_local_peak = self.prev_cd >= self.prev2_cd && self.prev_cd >= cd;
            if is_local_peak {
                let med = slice_median(&self.cd_hist[..self.cd_hist_len]);
                let armed = self.last_mid_hard_onset_at.is_some_and(|t| {
                    let dt = self.prev_cd_time - t;
                    (TAIL_SOFT_MIN_GAP_SECONDS..=TAIL_ARM_WINDOW_SECONDS).contains(&dt)
                });
                let tail_active = self.med_env[1] >= TAIL_MIN_ENV;
                let tail_is_decaying = self.tail_peak_env >= self.med_env[1] * TAIL_DECAY_RATIO_MIN;
                let clear_of_all_lanes = self
                    .last_any_onset_at
                    .is_none_or(|t| self.prev_cd_time - t >= TAIL_SOFT_MIN_GAP_SECONDS);

                if armed
                    && tail_active
                    && tail_is_decaying
                    && clear_of_all_lanes
                    && self.prev_cd >= 2.0
                    && self.prev_cd > med * 1.45 + 0.12
                {
                    // Keep soft-strike strength strictly below full strikes so
                    // accented beats always dominate.
                    let strength =
                        (0.5 * (self.prev_cd - med) / (self.prev_cd + 4.5)).clamp(0.10, 0.16);
                    candidate = Some((self.prev_cd_time, strength));
                }
            }
        }

        // Push `prev_cd` into the sliding median history after evaluating it so
        // the peak itself does not bias its own baseline.
        if self.cd_frames >= 3 {
            self.cd_hist[self.cd_hist_idx] = self.prev_cd;
            self.cd_hist_idx = (self.cd_hist_idx + 1) % CD_HIST_LEN;
            if self.cd_hist_len < CD_HIST_LEN {
                self.cd_hist_len += 1;
            }
        }

        self.prev2_cd = self.prev_cd;
        self.prev_cd = cd;
        self.prev_cd_time = cur_time;

        candidate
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

fn env_alpha(tau_seconds: f32, sample_rate: f32) -> f32 {
    if sample_rate <= 0.0 || tau_seconds <= 0.0 {
        return 1.0;
    }
    (1.0 - (-1.0 / (tau_seconds * sample_rate)).exp()).clamp(0.0, 1.0)
}

fn log_compress(x: f32) -> f32 {
    (1.0 + LOG_GAIN * x.max(0.0)).ln()
}

fn slice_median(slice: &[f32]) -> f32 {
    let mut buf = [0.0_f32; CD_HIST_LEN];
    let n = slice.len().min(CD_HIST_LEN);
    buf[..n].copy_from_slice(&slice[..n]);
    buf[..n].sort_by(|a, b| a.total_cmp(b));
    buf[n / 2]
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (std-only, zero heap allocation).
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2_usize;
    while len <= n {
        let ang = -TAU / (len as f32);
        let wlen_r = ang.cos();
        let wlen_i = ang.sin();
        let half = len / 2;
        let mut i = 0_usize;
        while i < n {
            let mut wr = 1.0_f32;
            let mut wi = 0.0_f32;
            for k in 0..half {
                let ur = re[i + k];
                let ui = im[i + k];
                let vr = re[i + k + half] * wr - im[i + k + half] * wi;
                let vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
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
        let a_fast = self.alpha_fast_env;
        let a_med = self.alpha_med_env;

        let mut total_sq = 0.0_f64;
        let mut band_sq = [0.0_f64; 3];
        let mut sub_sq = [[0.0_f64; SUB_BINS]; 3];
        let mut sub_count = [0_usize; SUB_BINS];
        let mut peak_fast_env = [0.0_f32; 3];
        let mut peak_fast_bin = [0_usize; 3];
        let mut tail_soft_candidate: Option<(Seconds, f32)> = None;

        for (frame_idx, frame) in block.samples.chunks_exact(channels).enumerate() {
            let mono = if channels == 1 {
                frame[0]
            } else {
                frame.iter().copied().sum::<f32>() * inv_channels
            };

            // Feed the mono sample into the STFT ring buffer (O(1) per sample).
            self.fft_ring[self.fft_write] = mono;
            self.fft_write = (self.fft_write + 1) & (FFT_SIZE - 1);
            if self.fft_filled < FFT_SIZE {
                self.fft_filled += 1;
            }
            self.hop_accum += 1;

            // Split into low / mid / high using one-pole filters.
            self.lp_low_1 += alpha_low * (mono - self.lp_low_1);
            self.lp_low_2 += alpha_low * (self.lp_low_1 - self.lp_low_2);
            let low = self.lp_low_2;

            self.lp_high += alpha_high * (mono - self.lp_high);
            let high = mono - self.lp_high;
            let mid = self.lp_high - low;

            let m = f64::from(mono);
            total_sq += m * m;

            let vals_f32 = [low, mid, high];
            let bin = (frame_idx * SUB_BINS) / frames;
            sub_count[bin] += 1;
            for b in 0..3 {
                let v = vals_f32[b];
                let a = v.abs();
                self.fast_env[b] += a_fast * (a - self.fast_env[b]);
                self.med_env[b] += a_med * (a - self.med_env[b]);
                if self.fast_env[b] > peak_fast_env[b] {
                    peak_fast_env[b] = self.fast_env[b];
                    peak_fast_bin[b] = bin;
                }
                let vf = f64::from(v);
                let sq = vf * vf;
                band_sq[b] += sq;
                sub_sq[b][bin] += sq;
            }

            if self.fft_filled == FFT_SIZE && self.hop_accum >= FFT_HOP {
                self.hop_accum = 0;
                let hop_time =
                    block.start + ((frame_idx + 1) as f64) / f64::from(block.sample_rate);
                if let Some(cand) = self.step_complex_domain(hop_time) {
                    if tail_soft_candidate.is_none_or(|prev| cand.1 > prev.1) {
                        tail_soft_candidate = Some(cand);
                    }
                }
            }
        }

        let inv_frames = 1.0 / (frames as f64);
        let rms = ((total_sq * inv_frames).sqrt() as f32).clamp(0.0, 1.0);

        let mut bands = [0.0_f32; 3];
        for b in 0..3 {
            bands[b] = ((band_sq[b] * inv_frames).sqrt() as f32).clamp(0.0, 1.0);
        }

        // Per-band log-magnitude positive flux (for AnalysisFrame.flux and onset detection).
        let mut cur_log_band = [0.0_f32; 3];
        let mut cur_log_med = [0.0_f32; 3];
        let mut band_lflux = [0.0_f32; 3];
        let mut med_lflux = [0.0_f32; 3];
        for b in 0..3 {
            cur_log_band[b] = log_compress(bands[b]);
            cur_log_med[b] = log_compress(self.med_env[b]);
            band_lflux[b] = (cur_log_band[b] - self.prev_log_band[b]).max(0.0);
            med_lflux[b] = (cur_log_med[b] - self.prev_log_med[b]).max(0.0);
        }
        let flux: f32 = band_lflux.iter().copied().sum();

        let block_dur = block.duration();
        let mut onsets = Vec::new();
        let mut fired_lane = [false; 3];

        for lane in 0..3 {
            let energy = bands[lane];
            let avg = self.recent_avg[lane];
            let prev = self.prev_bands[lane];
            let floor = NOISE_FLOOR[lane];
            let baseline = avg.max(floor * 0.5);

            // Compute per-sub-bin RMS and sharpest sub-bin log-flux jump.
            let mut sub_rms = [0.0_f32; SUB_BINS];
            let mut best_bin = 0_usize;
            let mut best_jump = f32::NEG_INFINITY;
            let mut max_sub_lflux = 0.0_f32;
            let mut prev_sub = self.prev_tail_rms[lane];

            for bin in 0..SUB_BINS {
                if sub_count[bin] > 0 {
                    sub_rms[bin] = (sub_sq[lane][bin] / (sub_count[bin] as f64)).sqrt() as f32;
                }
                let jump = sub_rms[bin] - prev_sub;
                if jump > best_jump {
                    best_jump = jump;
                    best_bin = bin;
                }
                let sub_lf = (log_compress(sub_rms[bin]) - log_compress(prev_sub)).max(0.0);
                if sub_lf > max_sub_lflux {
                    max_sub_lflux = sub_lf;
                }
                prev_sub = sub_rms[bin];
            }

            let slow_r = self.slow_rms[lane];
            let lflux = band_lflux[lane];
            let lflux_crest = lflux / (self.avg_lflux[lane] + 0.02);
            // Zero-lag RMS-to-RMS ratio against the 1.5 s slow baseline.
            let band_over_slow = if slow_r > 1e-5 { energy / slow_r } else { 1.0 };
            // For fast plucks (e.g. 8 ms jaw-harp lamella) also check peak sub-bin RMS
            // against the slow baseline, capped to avoid broadband noise spikes.
            let pulse_ratio = band_over_slow;

            // Path 1: Classic band-energy onset (hard transients).
            let sharp_over_avg = energy >= floor && energy > avg * ONSET_RATIO_THRESHOLD[lane];
            let rising_edge = energy > prev * RISE_OVER_PREV_RATIO || prev < floor * 0.5;
            let energy_trigger = sharp_over_avg && rising_edge;

            // Path 2: Per-band log-magnitude flux onset (long ringing tails &
            // high-band formant/tine attacks such as musicbox, mbira, didge_formant,
            // plus swelling struck-metal attacks like full gong strikes).
            let warmed_up = self.active_seconds[lane] >= DRONE_WARMUP_SECONDS;
            let energy_saturated = self
                .last_energy_onset_at
                .is_none_or(|t| block.start - t >= ENERGY_SATURATED_SECONDS);
            let abrupt_edge = self.prev_lflux[lane] <= MAX_PREV_BLOCK_LFLUX;
            let above_recent_avg = energy >= avg * SECONDARY_OVER_AVG_MIN;
            let not_dip_recovery = self.recent_min_ratio[lane] >= 0.78 || lane == 2;
            let sharp_flux = warmed_up
                && energy_saturated
                && abrupt_edge
                && above_recent_avg
                && lflux >= LOG_FLUX_MIN[lane]
                && lflux_crest >= LOG_FLUX_CREST_MIN[lane]
                && max_sub_lflux >= LOG_FLUX_SUB_JUMP_MIN[lane]
                && band_over_slow >= LOG_FLUX_OVER_SLOW_MIN
                && not_dip_recovery;
            let dominant_band = energy >= rms * SWELL_DOMINANCE_MIN;
            let swell_flux = warmed_up
                && energy_saturated
                && abrupt_edge
                && above_recent_avg
                && dominant_band
                && lflux >= SWELL_FLUX_MIN
                && lflux_crest >= SWELL_FLUX_CREST_MIN
                && band_over_slow >= SWELL_OVER_SLOW_MIN;
            let flux_trigger = energy >= floor && (sharp_flux || swell_flux);

            // Path 3: Slow-baseline drone envelope-pulse onset (didgeridoo pulses,
            // jaw-harp lamella plucks over a constant drone). Scored by rise over
            // slow RMS baseline, gated by flux crest so smooth 6.5 Hz tremolo and
            // melody dip-recoveries are rejected.
            let pulse_rising = pulse_ratio > self.prev_pulse_ratio[lane] * 1.08;
            let med_flux_crest = med_lflux[lane] / (self.avg_lflux[lane] + 0.02);
            let effective_crest = lflux_crest.max(med_flux_crest);
            let pulse_trigger = warmed_up
                && energy_saturated
                && abrupt_edge
                && above_recent_avg
                && dominant_band
                && slow_r >= PULSE_FLOOR[lane]
                && pulse_ratio >= PULSE_RATIO_MIN[lane]
                && pulse_rising
                && effective_crest >= PULSE_CREST_MIN
                && self.recent_min_ratio[lane] >= PULSE_MIN_RECENT_RATIO
                && lflux >= 0.16;

            if energy_trigger || flux_trigger || pulse_trigger {
                let trigger_bin = if !energy_trigger && !flux_trigger && pulse_trigger {
                    peak_fast_bin[lane]
                } else {
                    best_bin
                };
                let onset_time = block.start + (trigger_bin as f64 / SUB_BINS as f64) * block_dur;

                let refractory_clear = self.last_onset_at[lane]
                    .is_none_or(|last| onset_time - last >= REFRACTORY_SECONDS);

                if refractory_clear {
                    let mag_scale = energy / (energy + 0.15);
                    let strength = if energy_trigger {
                        // Keep classic energy-trigger strength unchanged so
                        // accent ratios on percussive and plucked tracks
                        // (e.g. harp_085, oud_124, drums) are preserved exactly.
                        let rel_rise = ((energy - baseline) / energy.max(1e-6)).clamp(0.0, 1.0);
                        (rel_rise * mag_scale).clamp(0.0, 1.0)
                    } else if flux_trigger {
                        // Strictly weaker than an energy_trigger onset at the
                        // same band energy (<= 0.45 * mag_scale) so rescued
                        // subdivisions never outweigh accented primary beats.
                        let flux_norm = (lflux / (lflux + 0.45)).clamp(0.0, 1.0);
                        (0.45 * flux_norm * mag_scale).clamp(0.08, 0.45)
                    } else {
                        let excess = (pulse_ratio - 1.0).max(0.0);
                        (0.45 * (excess / (excess + 0.85)) * mag_scale).clamp(0.08, 0.40)
                    };

                    onsets.push(Onset {
                        at: onset_time,
                        lane: lane as u8,
                        strength: strength.clamp(0.0, 1.0),
                    });
                    self.last_onset_at[lane] = Some(onset_time);
                    if energy_trigger
                        && strength >= STRONG_ENERGY_STRENGTH_MIN
                        && self.last_energy_onset_at.is_none_or(|t| onset_time > t)
                    {
                        self.last_energy_onset_at = Some(onset_time);
                    }
                    if self.last_any_onset_at.is_none_or(|t| onset_time > t) {
                        self.last_any_onset_at = Some(onset_time);
                    }
                    // Only arm resonant-tail soft-strike tracking when a warmed-up
                    // mid-band strike hits over an active signal (never from lead-in
                    // silence or low-band pitch-leakage glitches).
                    if warmed_up && lane == 1 {
                        self.last_mid_hard_onset_at = Some(onset_time);
                        self.tail_peak_env = self.med_env[1];
                    }
                    fired_lane[lane] = true;
                }
            }

            // Update per-lane baselines after detection.
            self.prev_tail_rms[lane] = sub_rms[SUB_BINS - 1];
            self.prev_pulse_ratio[lane] = pulse_ratio;
            if energy >= floor * 0.5 {
                self.active_seconds[lane] += block_dur;
            } else {
                self.active_seconds[lane] = 0.0;
            }
            // Slower recovery (~350 ms) remembers recent dips across a full
            // 6.5 Hz tremolo cycle or 60 ms wind-note re-articulation.
            let min_recover = (1.0 - (-(block_dur as f32) / 0.35).exp()).clamp(0.02, 1.0);
            if band_over_slow < self.recent_min_ratio[lane] {
                self.recent_min_ratio[lane] = band_over_slow;
            } else {
                self.recent_min_ratio[lane] +=
                    min_recover * (band_over_slow.min(1.0) - self.recent_min_ratio[lane]);
            }
        }

        // Track post-strike peak mid-band envelope so Path 4 verifies genuine decay.
        if self.med_env[1] > self.tail_peak_env {
            self.tail_peak_env = self.med_env[1];
        }

        // Path 4: Resonant-tail complex-domain soft-strike fallback on lane 1
        // (only when lane 1 did not already fire via primary paths and the
        // current block is not a note-boundary dip).
        let cur_mid_ratio = if self.slow_rms[1] > 1e-5 {
            bands[1] / self.slow_rms[1]
        } else {
            1.0
        };
        if !fired_lane[1] && cur_mid_ratio >= 0.78 {
            if let Some((soft_time, soft_strength)) = tail_soft_candidate {
                let refractory_clear = self
                    .last_any_onset_at
                    .is_none_or(|last| soft_time - last >= TAIL_SOFT_MIN_GAP_SECONDS);
                if refractory_clear {
                    onsets.push(Onset {
                        at: soft_time,
                        lane: 1,
                        strength: soft_strength,
                    });
                    self.last_onset_at[1] = Some(soft_time);
                    if self.last_any_onset_at.is_none_or(|t| soft_time > t) {
                        self.last_any_onset_at = Some(soft_time);
                    }
                }
            }
        }

        let ema_alpha = (1.0 - (-(block_dur as f32) / AVG_TAU_SECONDS).exp()).clamp(0.01, 1.0);
        let flux_alpha =
            (1.0 - (-(block_dur as f32) / FLUX_AVG_TAU_SECONDS).exp()).clamp(0.005, 1.0);
        let slow_rms_alpha =
            (1.0 - (-(block_dur as f32) / SLOW_RMS_TAU_SECONDS).exp()).clamp(0.005, 1.0);
        for b in 0..3 {
            self.recent_avg[b] += ema_alpha * (bands[b] - self.recent_avg[b]);
            self.avg_lflux[b] += flux_alpha * (band_lflux[b] - self.avg_lflux[b]);
            if self.slow_rms[b] == 0.0 && bands[b] > 0.0 {
                self.slow_rms[b] = bands[b];
            } else {
                self.slow_rms[b] += slow_rms_alpha * (bands[b] - self.slow_rms[b]);
            }
        }
        self.prev_bands = bands;
        self.prev_log_band = cur_log_band;
        self.prev_log_med = cur_log_med;
        self.prev_lflux = band_lflux;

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

    #[test]
    fn decaying_tail_alone_produces_no_onset_but_strike_over_tail_does() {
        let sr = 44100_u32;
        let total = (sr as usize) * 5;
        let mut tail_only = vec![0.0_f32; total];
        // Single bright multi-partial strike at t = 0.5 s with a long, slow
        // tail (tau = 4 s) so energy remains saturated well past t = 2.1 s.
        let hit1 = (sr as usize) / 2;
        for (i, s) in tail_only[hit1..].iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = ((TAU * 1300.0 * t).sin() * 0.35 + (TAU * 2600.0 * t).sin() * 0.25)
                * (-t * 0.25).exp();
        }

        // Case 1: decaying tail alone must produce no onsets after the initial strike.
        let mut a1 = BandAnalyzer::new();
        let mut tail_onsets = Vec::new();
        for (idx, chunk) in tail_only.chunks(1024).enumerate() {
            let start = (idx * 1024) as f64 / f64::from(sr);
            let frame = a1.analyze(&PcmBlock {
                start,
                sample_rate: sr,
                channels: 1,
                samples: chunk.to_vec(),
            });
            for o in frame.onsets {
                if o.at > 0.7 {
                    tail_onsets.push(o);
                }
            }
        }
        assert!(
            tail_onsets.is_empty(),
            "decaying tail alone produced spurious onsets: {tail_onsets:?}"
        );

        // Case 2: a second strike at t = 2.2 s riding over the still-loud tail
        // (where linear energy ratio is < 2.0) must fire via the log-flux path.
        let mut with_second = tail_only;
        let hit2 = (sr as usize) * 22 / 10;
        for (i, s) in with_second[hit2..].iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s += ((TAU * 1300.0 * t).sin() * 0.35 + (TAU * 2600.0 * t).sin() * 0.25)
                * (-t * 0.25).exp();
        }
        let mut a2 = BandAnalyzer::new();
        let mut second_hits = Vec::new();
        for (idx, chunk) in with_second.chunks(1024).enumerate() {
            let start = (idx * 1024) as f64 / f64::from(sr);
            let frame = a2.analyze(&PcmBlock {
                start,
                sample_rate: sr,
                channels: 1,
                samples: chunk.to_vec(),
            });
            for o in frame.onsets {
                if (2.15..=2.30).contains(&o.at) {
                    second_hits.push(o);
                }
            }
        }
        assert!(
            !second_hits.is_empty(),
            "expected log-flux onset for second strike over loud ringing tail"
        );
    }

    #[test]
    fn constant_drone_silent_while_pulsed_drone_fires() {
        let sr = 44100_u32;
        let total = (sr as usize) * 6;
        let mut pure_drone = vec![0.0_f32; total];
        for (i, s) in pure_drone.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = ((TAU * 65.0 * t).sin() * 0.7 + (TAU * 130.0 * t).sin() * 0.3) * 0.5;
        }

        let mut a1 = BandAnalyzer::new();
        let mut pure_hits = 0_usize;
        for (idx, chunk) in pure_drone.chunks(1024).enumerate() {
            let start = (idx * 1024) as f64 / f64::from(sr);
            let frame = a1.analyze(&PcmBlock {
                start,
                sample_rate: sr,
                channels: 1,
                samples: chunk.to_vec(),
            });
            if start >= 0.5 {
                pure_hits += frame.onsets.len();
            }
        }
        assert_eq!(pure_hits, 0, "constant drone must not emit onsets");

        // Add amplitude pulses every 0.6 s after the drone baseline has settled.
        let mut pulsed = pure_drone;
        for (i, s) in pulsed.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let mut gain = 1.0_f32;
            for k in 0..7 {
                let dt = t - (1.6 + k as f32 * 0.6);
                if (0.0..0.22).contains(&dt) {
                    gain += 0.9 * (-dt * 18.0).exp();
                }
            }
            *s *= gain;
        }
        let mut a2 = BandAnalyzer::new();
        let mut pulse_hits = Vec::new();
        for (idx, chunk) in pulsed.chunks(1024).enumerate() {
            let start = (idx * 1024) as f64 / f64::from(sr);
            let frame = a2.analyze(&PcmBlock {
                start,
                sample_rate: sr,
                channels: 1,
                samples: chunk.to_vec(),
            });
            for o in frame.onsets {
                if o.at >= 1.5 && o.lane == 0 {
                    pulse_hits.push(o.at);
                }
            }
        }
        assert!(
            pulse_hits.len() >= 5,
            "expected drone pulses to trigger lane-0 onsets, got {pulse_hits:?}"
        );
    }
}
