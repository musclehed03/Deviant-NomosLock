//! Streaming musical key detection via STFT chroma extraction, bass/cadence
//! tonal-center emphasis, key-profile correlation, and track-level voting.
//!
//! ## DSP & MIR pipeline (std-only, zero heap allocation in `push_pcm`)
//!
//! 1. **STFT chroma extraction**: pre-allocated 8192-point radix-2 FFT with
//!    Hann window and 2048-sample hop (~46.4 ms at 44.1 kHz, 5.38 Hz bin
//!    spacing) resolves the low register cleanly down to C1 (32.7 Hz) via
//!    parabolic log-magnitude peak interpolation. Local-floor peak picking
//!    and Wiener spectral flatness reject broadband noise and drum transients.
//! 2. **Per-octave weighting & subharmonic protection**: harmonic registers are
//!    weighted across octaves (tapering sub-bass rumble and high overtone
//!    melodies such as khoomei H8–H13). Peaks matching the exact odd-harmonic
//!    fingerprint of an `f0/2` subharmonic oscillator (`f/3` and `2f/3` both
//!    strong) are attenuated so `3*(f0/2)` (a fifth above `f0`) and `5*(f0/2)`
//!    (major third) cannot drag the tonic away from the true fundamental.
//! 3. **Key-profile correlation + relative major/minor discrimination**:
//!    accumulated duration-and-strength-weighted chroma is correlated against
//!    the **Krumhansl–Schmuckler (1990)** major and minor probe-tone profiles
//!    (Carol L. Krumhansl, *Cognitive Foundations of Musical Pitch*, Oxford
//!    University Press, 1990, Table 2.1, p. 30). Because relative major/minor
//!    pairs (e.g. C major and A natural minor) share the exact same pitch
//!    set, correlation is combined with low-register bass-root functional
//!    harmony (`I`, `V`, `IV` bass support), opening/closing tonal anchors,
//!    and authentic `V -> I` root cadences.
//! 4. **Confidence & relative-margin gating**: returns `None` when tonality is
//!    low (noise), correlation is flat (atonal/whole-tone/chromatic), overall
//!    confidence falls below [`MIN_KEY_CONFIDENCE`], or the top-2 keys form a
//!    relative major/minor pair separated by less than
//!    [`RELATIVE_KEY_MARGIN_EPS`].
//! 5. **Track-level [`KeyDecision`]**: mirrors [`crate::onset_tempo::TempoDecision`],
//!    accumulating confidence-and-duration-weighted votes across all 24 keys
//!    with hysteresis so a decisively locked key does not flicker between
//!    relative major/minor across sections.

use std::collections::VecDeque;
use std::f32::consts::TAU;

use crate::input::PcmBlock;
use crate::key::{KeyTracker, Mode, MusicalKey, PitchClass, MIN_KEY_CONFIDENCE};
use crate::types::{Confidence, Seconds};

/// STFT window length (8192 samples ≈ 185.8 ms at 44.1 kHz, Δf = 5.38 Hz).
/// Satisfies >=4096 @ 44.1 kHz and resolves bass semitones down to C1 (32.7 Hz)
/// with parabolic peak interpolation.
const FFT_SIZE: usize = 8192;
/// STFT hop size (2048 samples ≈ 46.4 ms at 44.1 kHz, 75% overlap).
const FFT_HOP: usize = 2048;
/// Number of unique non-negative frequency bins (`FFT_SIZE / 2 + 1`).
const HALF_BINS: usize = FFT_SIZE / 2 + 1;

/// Lowest frequency mapped into chroma (Hz, ~B0; captures f0/2 subharmonics).
const MIN_CHROMA_HZ: f32 = 31.0;
/// Highest frequency mapped into chroma (Hz, ~C8).
const MAX_CHROMA_HZ: f32 = 4200.0;
/// Upper edge of the low-register bass/root band (Hz, ~B3).
const MAX_BASS_HZ: f32 = 240.0;

/// Half-width (bins) for local spectral noise-floor estimation during peak
/// picking (`±8` bins ≈ ±43 Hz at 44.1 kHz).
const PEAK_FLOOR_RADIUS: usize = 8;
/// Peak-to-local-mean magnitude ratio required to treat a bin as tonal.
const PEAK_MIN_PROMINENCE: f32 = 1.85;
/// Minimum normalized spectral peak magnitude (above silence/quantization).
const PEAK_MIN_MAG: f32 = 0.0008;

/// Number of hops retained in the sliding chroma window (~18.6 s at 44.1 kHz).
const MAX_CHROMA_HOPS: usize = 400;
/// Maximum bass-root transitions retained for cadential resolution scoring.
const MAX_ROOT_TRANSITIONS: usize = 64;
/// Initial tonal duration (seconds) treated as the phrase-opening anchor.
const OPENING_ANCHOR_SECONDS: Seconds = 2.5;
/// Time constant (seconds) for smoothed instantaneous bass-root tracking.
const SMOOTH_BASS_TAU: Seconds = 0.30;
/// Time constant (seconds) for recent/phrase-final bass anchor tracking.
const RECENT_BASS_TAU: Seconds = 2.5;
/// Minimum hold time (seconds) before a bass pitch class counts as a stable
/// chord root (filters glissandi and percussive transients).
const STABLE_ROOT_MIN_SECONDS: Seconds = 0.18;

/// **Krumhansl–Schmuckler (1990)** major probe-tone profile (C = 0).
///
/// Citation: Carol L. Krumhansl, *Cognitive Foundations of Musical Pitch*
/// (Oxford University Press, 1990), Table 2.1, p. 30 (Krumhansl & Kessler 1982).
const KS_MAJOR_PROFILE: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];

/// **Krumhansl–Schmuckler (1990)** minor probe-tone profile (tonic = 0).
///
/// Citation: Carol L. Krumhansl, *Cognitive Foundations of Musical Pitch*
/// (Oxford University Press, 1990), Table 2.1, p. 30 (Krumhansl & Kessler 1982).
const KS_MINOR_PROFILE: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

/// Weight of low-register functional bass-root support (`I`, `V`, `IV`) added
/// to the profile correlation score.
const WEIGHT_BASS_FUNCTIONAL: f64 = 0.38;
/// Weight of opening/closing bass tonal-anchor emphasis.
const WEIGHT_TONAL_ANCHOR: f64 = 0.14;
/// Weight of authentic (`V -> I`) and plagal (`IV -> I`) root cadences.
const WEIGHT_CADENCE: f64 = 0.14;
/// Weight of mode-defining 3rd + harmonic-minor leading-tone confirmation.
const WEIGHT_MODE_COLOR: f64 = 0.10;

/// Minimum Pearson correlation with the winning K–S key profile required to
/// report a key (rejects chromatic, whole-tone, and flat atonal spectra).
const MIN_PROFILE_CORRELATION: f64 = 0.42;
/// Minimum mean tonality across the active window (rejects broadband noise).
const MIN_MEAN_TONALITY: f64 = 0.18;
/// Minimum accumulated tonal duration (seconds) before emitting a window key.
const MIN_TONAL_SECONDS: Seconds = 1.0;

/// Minimum top-1 minus top-2 score margin required when the top two candidates
/// form a relative major/minor pair (e.g. C major vs A minor). Inside this
/// epsilon, the tracker returns `None` rather than guessing.
pub const RELATIVE_KEY_MARGIN_EPS: f64 = 0.045;

/// Minimum top-1 minus top-2 score margin for any non-relative pair (rejects
/// symmetrical scales such as whole-tone where 6 keys tie identically).
const MIN_GENERAL_KEY_MARGIN: f64 = 0.025;

/// Default frame step (seconds) before a delta between PCM blocks is observed.
const DEFAULT_BLOCK_DT: Seconds = 1024.0 / 44100.0;
/// Cap per-call delta time so pauses/seeks cannot inject giant vote spikes.
const MAX_BLOCK_DT: Seconds = 0.25;

/// Minimum confidence-weighted persistence (confidence * seconds) before
/// [`KeyDecision`] commits its first track-level lock.
const MIN_INITIAL_KEY_LOCK_VOTE: f64 = 1.4;
/// Minimum vote share of the winning key before committing an initial lock
/// (keeps diffuse / atonal wandering uncommitted).
const MIN_INITIAL_KEY_LOCK_SHARE: f64 = 0.45;

/// Hysteresis for flipping an already-locked key to its relative major/minor:
/// requires sustained confirmation AND clear track-level vote dominance so a
/// locked key never flickers between relative major/minor across sections.
const RELATIVE_SWITCH_MIN_SECONDS: Seconds = 10.0;
const RELATIVE_SWITCH_VOTE_FACTOR: f64 = 1.6;

/// Hysteresis for genuine mid-track modulation to an unrelated key (must outlast
/// a 4-bar bridge or secondary-key excursion such as a ballad's mediant bridge).
const KEY_CHANGE_MIN_SECONDS: Seconds = 12.0;
const KEY_CHANGE_MIN_VOTE: f64 = 7.5;
const KEY_VOTE_OVERTHROW_MIN_VOTE: f64 = 4.0;
const KEY_VOTE_OVERTHROW_FACTOR: f64 = 1.5;

/// Snapshot of a single STFT hop's pitch-class features.
#[derive(Debug, Clone, Copy)]
pub struct ChromaFrame {
    /// Media time at the center/leading edge of the analyzed hop.
    pub at: Seconds,
    /// Full-band pitch-class energies (C = 0 .. B = 11), L1-normalized.
    pub chroma: [f32; 12],
    /// Low-register (31–240 Hz) bass/root pitch-class energies, L1-normalized.
    pub bass_chroma: [f32; 12],
    /// Tonal purity of the hop (`0.0` = white noise, `1.0` = pure harmonic).
    pub tonality: f32,
    /// Root-mean-square amplitude of the hop (`0.0..=1.0`).
    pub rms: f32,
}

#[derive(Debug, Clone, Copy)]
struct HopEntry {
    chroma: [f32; 12],
    bass_chroma: [f32; 12],
    weight: f32,
    bass_weight: f32,
    tonality: f32,
    dur: f32,
}

#[derive(Debug, Clone, Copy)]
struct RootTransition {
    from: usize,
    to: usize,
}

/// Internal ranked key evaluation including the runner-up key and margin.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct KeyEval {
    pub best: MusicalKey,
    pub best_score: f64,
    pub best_corr: f64,
    pub runner_up: MusicalKey,
    pub runner_up_score: f64,
}

/// Streaming sliding-window chroma extractor and musical key estimator.
///
/// Mirrors [`crate::onset_tempo::OnsetTempoTracker`]: consumes [`PcmBlock`]s,
/// maintains bounded STFT and harmonic history with zero heap allocations per
/// block, and produces a confidence-gated [`MusicalKey`] estimate.
#[derive(Debug, Clone)]
pub struct ChromaKeyTracker {
    sample_rate: u32,
    fft_ring: Box<[f32; FFT_SIZE]>,
    fft_write: usize,
    fft_filled: usize,
    hop_accum: usize,
    hann: Box<[f32; FFT_SIZE]>,
    fft_re: Box<[f32; FFT_SIZE]>,
    fft_im: Box<[f32; FFT_SIZE]>,
    mag: Box<[f32; HALF_BINS]>,
    mag_prefix: Box<[f32; HALF_BINS + 1]>,
    hops: VecDeque<HopEntry>,
    opening_bass: [f64; 12],
    opening_tonal_dur: Seconds,
    recent_bass: [f64; 12],
    smooth_bass: [f64; 12],
    candidate_root: Option<usize>,
    candidate_root_dur: Seconds,
    stable_root: Option<usize>,
    transitions: VecDeque<RootTransition>,
    last_frame: Option<ChromaFrame>,
    current_eval: Option<KeyEval>,
    current: Option<MusicalKey>,
}

impl ChromaKeyTracker {
    /// Create a fresh streaming chroma key tracker with pre-allocated FFT
    /// buffers (no per-block heap allocation during [`KeyTracker::push_pcm`]).
    pub fn new() -> Self {
        let mut hann = Box::new([0.0_f32; FFT_SIZE]);
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (TAU * i as f32 / FFT_SIZE as f32).cos());
        }
        Self {
            sample_rate: 0,
            fft_ring: Box::new([0.0; FFT_SIZE]),
            fft_write: 0,
            fft_filled: 0,
            hop_accum: 0,
            hann,
            fft_re: Box::new([0.0; FFT_SIZE]),
            fft_im: Box::new([0.0; FFT_SIZE]),
            mag: Box::new([0.0; HALF_BINS]),
            mag_prefix: Box::new([0.0; HALF_BINS + 1]),
            hops: VecDeque::with_capacity(MAX_CHROMA_HOPS),
            opening_bass: [0.0; 12],
            opening_tonal_dur: 0.0,
            recent_bass: [0.0; 12],
            smooth_bass: [0.0; 12],
            candidate_root: None,
            candidate_root_dur: 0.0,
            stable_root: None,
            transitions: VecDeque::with_capacity(MAX_ROOT_TRANSITIONS),
            last_frame: None,
            current_eval: None,
            current: None,
        }
    }

    /// Most recent STFT hop's chroma snapshot, if at least one full FFT window
    /// has been processed.
    pub fn last_chroma_frame(&self) -> Option<ChromaFrame> {
        self.last_frame
    }

    /// Internal top-1 / runner-up evaluation before abstention gating.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn last_eval(&self) -> Option<KeyEval> {
        self.current_eval
    }

    /// Feed a PCM block into the STFT chroma pipeline and update the sliding
    /// window key estimate.
    pub fn push_pcm(&mut self, block: &PcmBlock) {
        let channels = usize::from(block.channels);
        if channels == 0 || block.sample_rate == 0 || block.samples.len() < channels {
            return;
        }
        if self.sample_rate != block.sample_rate {
            if self.sample_rate != 0 {
                self.reset();
            }
            self.sample_rate = block.sample_rate;
        }

        let inv_channels = 1.0 / (channels as f32);
        let mut ran_hop = false;

        for (frame_idx, frame) in block.samples.chunks_exact(channels).enumerate() {
            let mono = if channels == 1 {
                frame[0]
            } else {
                frame.iter().copied().sum::<f32>() * inv_channels
            };

            self.fft_ring[self.fft_write] = mono;
            self.fft_write = (self.fft_write + 1) & (FFT_SIZE - 1);
            if self.fft_filled < FFT_SIZE {
                self.fft_filled += 1;
            }
            self.hop_accum += 1;

            if self.fft_filled == FFT_SIZE && self.hop_accum >= FFT_HOP {
                self.hop_accum = 0;
                let hop_time =
                    block.start + ((frame_idx + 1) as f64) / f64::from(block.sample_rate);
                self.process_hop(hop_time);
                ran_hop = true;
            }
        }

        if ran_hop {
            self.recompute_key();
        }
    }

    /// Current gated musical key estimate, or `None` when not confident or when
    /// relative major/minor cannot be separated cleanly.
    pub fn estimate(&self) -> Option<MusicalKey> {
        self.current
    }

    /// Reset all STFT and harmonic history (new track).
    pub fn reset(&mut self) {
        self.fft_ring.fill(0.0);
        self.fft_write = 0;
        self.fft_filled = 0;
        self.hop_accum = 0;
        self.hops.clear();
        self.opening_bass = [0.0; 12];
        self.opening_tonal_dur = 0.0;
        self.recent_bass = [0.0; 12];
        self.smooth_bass = [0.0; 12];
        self.candidate_root = None;
        self.candidate_root_dur = 0.0;
        self.stable_root = None;
        self.transitions.clear();
        self.last_frame = None;
        self.current_eval = None;
        self.current = None;
    }

    fn process_hop(&mut self, hop_end_time: Seconds) {
        let sr = self.sample_rate as f32;
        if sr <= 0.0 {
            return;
        }
        let hop_dur = FFT_HOP as f64 / f64::from(self.sample_rate);

        // Copy ring buffer chronologically with Hann window and measure RMS.
        let mut sq_sum = 0.0_f64;
        for i in 0..FFT_SIZE {
            let idx = (self.fft_write + i) & (FFT_SIZE - 1);
            let s = self.fft_ring[idx];
            sq_sum += f64::from(s) * f64::from(s);
            self.fft_re[i] = s * self.hann[i];
            self.fft_im[i] = 0.0;
        }
        let rms = ((sq_sum / FFT_SIZE as f64).sqrt() as f32).clamp(0.0, 1.0);

        if rms < 1e-4 {
            let frame = ChromaFrame {
                at: hop_end_time,
                chroma: [0.0; 12],
                bass_chroma: [0.0; 12],
                tonality: 0.0,
                rms,
            };
            self.last_frame = Some(frame);
            return;
        }

        fft_in_place(&mut *self.fft_re, &mut *self.fft_im);

        let inv_norm = 1.0 / (FFT_SIZE as f32 * 0.25);
        let df = sr / FFT_SIZE as f32;
        let max_bin = ((MAX_CHROMA_HZ / df).ceil() as usize).min(HALF_BINS - 2);
        let min_bin = ((MIN_CHROMA_HZ / df).floor() as usize).max(2);

        // Populate magnitude spectrum and prefix sum up to `max_bin + radius`.
        let limit_bin = (max_bin + PEAK_FLOOR_RADIUS + 1).min(HALF_BINS - 1);
        self.mag_prefix[0] = 0.0;
        for k in 0..=limit_bin {
            let re = self.fft_re[k];
            let im = self.fft_im[k];
            let m = (re * re + im * im).sqrt() * inv_norm;
            self.mag[k] = m;
            self.mag_prefix[k + 1] = self.mag_prefix[k] + m;
        }

        // Compute spectral flatness (Wiener entropy) across 65..3000 Hz to
        // separate tonal harmony from white noise and unpitched percussion.
        let flat_lo = ((65.0 / df).floor() as usize).max(2);
        let flat_hi = ((3000.0 / df).ceil() as usize).min(limit_bin);
        let tonality = if flat_hi > flat_lo {
            let mut log_sum = 0.0_f64;
            let mut pow_sum = 0.0_f64;
            let count = (flat_hi - flat_lo + 1) as f64;
            for &m in &self.mag[flat_lo..=flat_hi] {
                let p = f64::from(m) * f64::from(m) + 1e-12;
                log_sum += p.ln();
                pow_sum += p;
            }
            let geom = (log_sum / count).exp();
            let arith = pow_sum / count;
            let flatness = if arith > 1e-12 {
                (geom / arith).clamp(0.0, 1.0)
            } else {
                1.0
            };
            // White noise Hann power flatness sits near ~0.56; tonal audio < 0.20.
            ((0.42 - flatness) / 0.34).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };

        // Find peak magnitude in the bass register for lowest-strong-peak bonus.
        let max_bass_bin = ((MAX_BASS_HZ / df).ceil() as usize).min(max_bin);
        let mut max_bass_mag = 0.0_f32;
        for &m in &self.mag[min_bin..=max_bass_bin] {
            if m > max_bass_mag {
                max_bass_mag = m;
            }
        }
        let mut lowest_strong_bass_bin: Option<usize> = None;

        let mut raw_chroma = [0.0_f32; 12];
        let mut raw_bass = [0.0_f32; 12];
        // Track exact parabolic-interpolated low fundamentals (<= 120 Hz) that
        // have a matching octave partner at 2*f (the f0/2 + f0 subharmonic pair)
        // so odd subharmonic partials 3*f and 5*f can be matched to ±2% (~34 cents)
        // without ever colliding with an adjacent semitone like the minor third.
        let mut sub_pairs = [(0.0_f32, 0.0_f32); 16];
        let mut sub_pair_count = 0_usize;

        for k in min_bin..=max_bin {
            let m = self.mag[k];
            if m < PEAK_MIN_MAG || m < self.mag[k - 1] || m < self.mag[k + 1] {
                continue;
            }

            let lo = k.saturating_sub(PEAK_FLOOR_RADIUS);
            let hi = (k + PEAK_FLOOR_RADIUS).min(limit_bin);
            let span = (hi - lo + 1) as f32;
            let local_mean = (self.mag_prefix[hi + 1] - self.mag_prefix[lo]) / span;
            if m < local_mean * PEAK_MIN_PROMINENCE {
                continue;
            }

            // Parabolic log-magnitude peak frequency interpolation (< 0.5 Hz).
            let lm = self.mag[k - 1].max(1e-9).ln();
            let lc = m.ln();
            let lp = self.mag[k + 1].max(1e-9).ln();
            let denom = lm - 2.0 * lc + lp;
            let delta = if denom < -1e-9 {
                (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let freq = (k as f32 + delta) * df;
            if !(MIN_CHROMA_HZ..=MAX_CHROMA_HZ).contains(&freq) {
                continue;
            }

            if freq <= 63.0 && m >= 0.01 && sub_pair_count < sub_pairs.len() {
                let m_oct = local_peak_mag(&self.mag[..=limit_bin], 2.0 * freq, df);
                if m_oct >= m * 0.35 {
                    sub_pairs[sub_pair_count] = (freq, m);
                    sub_pair_count += 1;
                }
            }

            // Subharmonic odd-partial suppression (Trap #2):
            // A physically real f0/2 subharmonic series (kargyraa or sub-synth)
            // sits in the sub-bass register (<= 63 Hz, below C2) and creates
            // decaying odd partials at 3*(f0/2) (+7 semitones = fifth!) and
            // 5*(f0/2) (+4 semitones = major 3rd!). Matching against the exact
            // interpolated sub-bass fundamental (±2.2%, ~38 cents) with a
            // decaying-series check (m_sub >= 0.65 * m) suppresses odd
            // subharmonic partials while leaving normal bass/piano chords
            // (C2 = 65.4 Hz and above) completely untouched.
            let mut sub_atten = 1.0_f32;
            let mut bass_sub_atten = 1.0_f32;
            if (80.0..=500.0).contains(&freq) {
                for &(f_sub, m_sub) in &sub_pairs[..sub_pair_count] {
                    let f3 = 3.0 * f_sub;
                    if (freq - f3).abs() <= freq * 0.022 && m_sub >= m * 0.65 {
                        sub_atten = sub_atten.min(0.18);
                        bass_sub_atten = bass_sub_atten.min(0.08);
                    }
                    let f5 = 5.0 * f_sub;
                    if (freq - f5).abs() <= freq * 0.022 && m_sub >= m * 0.80 {
                        sub_atten = sub_atten.min(0.08);
                        bass_sub_atten = bass_sub_atten.min(0.08);
                    }
                }
            }

            let midi = 69.0 + 12.0 * (freq / 440.0).log2();
            let oct_w = octave_weight(midi);
            // Log-compressed excess peak magnitude so one loud overtone cannot
            // overwhelm chord thirds and roots.
            let excess = (m - local_mean).max(0.0);
            let peak_mag = (1.0 + 14.0 * excess).ln();
            let energy = peak_mag * oct_w * sub_atten;

            accumulate_pitch_class(&mut raw_chroma, midi, energy);

            if freq <= MAX_BASS_HZ {
                let bass_reg_w = if freq <= 145.0 { 1.0 } else { 0.55 };
                let is_lowest_strong = if lowest_strong_bass_bin.is_none()
                    && m >= max_bass_mag * 0.35
                    && bass_sub_atten > 0.5
                {
                    lowest_strong_bass_bin = Some(k);
                    1.40
                } else {
                    1.0
                };
                let bass_energy = peak_mag * bass_reg_w * bass_sub_atten * is_lowest_strong;
                accumulate_pitch_class(&mut raw_bass, midi, bass_energy);
            }
        }

        let chroma_sum: f32 = raw_chroma.iter().sum();
        let bass_sum: f32 = raw_bass.iter().sum();

        let mut norm_chroma = [0.0_f32; 12];
        if chroma_sum > 1e-6 {
            for (dst, &v) in norm_chroma.iter_mut().zip(raw_chroma.iter()) {
                *dst = v / chroma_sum;
            }
        }
        let mut norm_bass = [0.0_f32; 12];
        if bass_sum > 1e-6 {
            for (dst, &v) in norm_bass.iter_mut().zip(raw_bass.iter()) {
                *dst = v / bass_sum;
            }
        }

        self.last_frame = Some(ChromaFrame {
            at: hop_end_time,
            chroma: norm_chroma,
            bass_chroma: norm_bass,
            tonality,
            rms,
        });

        let hop_weight = (hop_dur as f32) * tonality * rms.sqrt();
        let bass_weight = if bass_sum > 1e-6 {
            hop_weight * (bass_sum / (bass_sum + 0.25))
        } else {
            0.0
        };

        if self.hops.len() == MAX_CHROMA_HOPS {
            self.hops.pop_front();
        }
        self.hops.push_back(HopEntry {
            chroma: norm_chroma,
            bass_chroma: norm_bass,
            weight: hop_weight,
            bass_weight,
            tonality,
            dur: hop_dur as f32,
        });

        // Update structural bass-root trackers (opening anchor, recent/closing
        // anchor, and stable chord-root cadential transitions).
        if tonality >= MIN_MEAN_TONALITY as f32 && bass_sum > 1e-6 {
            let bw = f64::from(bass_weight);
            if self.opening_tonal_dur < OPENING_ANCHOR_SECONDS {
                self.opening_tonal_dur += hop_dur;
                for (acc, &v) in self.opening_bass.iter_mut().zip(norm_bass.iter()) {
                    *acc += f64::from(v) * bw;
                }
            }

            let alpha_recent = (1.0 - (-hop_dur / RECENT_BASS_TAU).exp()).clamp(0.01, 1.0);
            let alpha_smooth = (1.0 - (-hop_dur / SMOOTH_BASS_TAU).exp()).clamp(0.01, 1.0);
            for (pc, &nb) in norm_bass.iter().enumerate() {
                let v = f64::from(nb);
                self.recent_bass[pc] += alpha_recent * (v - self.recent_bass[pc]);
                self.smooth_bass[pc] += alpha_smooth * (v - self.smooth_bass[pc]);
            }

            // Track stable chord-root transitions for cadential emphasis.
            let smooth_sum: f64 = self.smooth_bass.iter().sum();
            if smooth_sum > 1e-6 {
                let mut best_pc = 0_usize;
                let mut best_val = 0.0_f64;
                for (pc, &v) in self.smooth_bass.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_pc = pc;
                    }
                }
                if best_val >= smooth_sum * 0.32 {
                    if self.candidate_root == Some(best_pc) {
                        self.candidate_root_dur += hop_dur;
                    } else {
                        self.candidate_root = Some(best_pc);
                        self.candidate_root_dur = hop_dur;
                    }
                    if self.candidate_root_dur >= STABLE_ROOT_MIN_SECONDS {
                        if let Some(prev) = self.stable_root {
                            if prev != best_pc {
                                if self.transitions.len() == MAX_ROOT_TRANSITIONS {
                                    self.transitions.pop_front();
                                }
                                self.transitions.push_back(RootTransition {
                                    from: prev,
                                    to: best_pc,
                                });
                            }
                        }
                        self.stable_root = Some(best_pc);
                    }
                }
            }
        }
    }

    fn recompute_key(&mut self) {
        if self.hops.is_empty() {
            self.current_eval = None;
            self.current = None;
            return;
        }

        let mut chroma = [0.0_f64; 12];
        let mut bass = [0.0_f64; 12];
        let mut total_w = 0.0_f64;
        let mut total_bass_w = 0.0_f64;
        let mut tonal_dur = 0.0_f64;
        let mut total_dur = 0.0_f64;
        let mut tonality_sum = 0.0_f64;

        for h in &self.hops {
            let w = f64::from(h.weight);
            let bw = f64::from(h.bass_weight);
            let d = f64::from(h.dur);
            total_dur += d;
            tonality_sum += f64::from(h.tonality) * d;
            if f64::from(h.tonality) >= MIN_MEAN_TONALITY {
                tonal_dur += d;
            }
            if w > 0.0 {
                total_w += w;
                for (acc, &c) in chroma.iter_mut().zip(h.chroma.iter()) {
                    *acc += f64::from(c) * w;
                }
            }
            if bw > 0.0 {
                total_bass_w += bw;
                for (acc, &b) in bass.iter_mut().zip(h.bass_chroma.iter()) {
                    *acc += f64::from(b) * bw;
                }
            }
        }

        let mean_tonality = if total_dur > 0.0 {
            tonality_sum / total_dur
        } else {
            0.0
        };

        if total_w <= 1e-6 || tonal_dur < MIN_TONAL_SECONDS || mean_tonality < MIN_MEAN_TONALITY {
            self.current_eval = None;
            self.current = None;
            return;
        }

        let chroma_norm = normalize_l1(chroma);
        let bass_norm = if total_bass_w > 1e-6 {
            normalize_l1(bass)
        } else {
            [0.0; 12]
        };
        let open_norm = normalize_l1(self.opening_bass);
        let recent_norm = normalize_l1(self.recent_bass);

        // Compute normalized cadential arrival strength per candidate tonic:
        // authentic V -> I (descending fifth, +7 -> 0) and plagal IV -> I (+5 -> 0).
        let mut cadence_major = [0.0_f64; 12];
        let mut cadence_minor = [0.0_f64; 12];
        if !self.transitions.is_empty() {
            let inv_t = 1.0 / (self.transitions.len() as f64);
            for tr in &self.transitions {
                let diff = (tr.from + 12 - tr.to) % 12;
                if diff == 7 {
                    // Authentic V -> I resolution into `tr.to`.
                    cadence_major[tr.to] += 1.0 * inv_t;
                    cadence_minor[tr.to] += 1.0 * inv_t;
                } else if diff == 5 {
                    // Plagal IV -> I resolution into `tr.to`.
                    cadence_major[tr.to] += 0.45 * inv_t;
                    cadence_minor[tr.to] += 0.45 * inv_t;
                } else if diff == 10 {
                    // Aeolian bVII -> i cadence in natural minor.
                    cadence_minor[tr.to] += 0.45 * inv_t;
                }
            }
        }

        // Score all 24 keys (12 Major + 12 Minor).
        let mut best_idx = 0_usize;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_corr = f64::NEG_INFINITY;
        let mut second_idx = 1_usize;
        let mut second_score = f64::NEG_INFINITY;

        for idx in 0..24 {
            let tonic = idx % 12;
            let mode = if idx < 12 { Mode::Major } else { Mode::Minor };
            let profile = match mode {
                Mode::Major => &KS_MAJOR_PROFILE,
                Mode::Minor => &KS_MINOR_PROFILE,
            };

            let corr = rotated_pearson(&chroma_norm, profile, tonic);

            // Functional bass-root emphasis: tonic + dominant (V) + subdominant (IV).
            // Crucially separates relative major/minor pairs (e.g. C major I-V-vi-IV
            // vs A minor i-iv-v-i) even when all 7 pitch classes match identically.
            let bass_func = bass_norm[tonic]
                + 0.35 * bass_norm[(tonic + 7) % 12]
                + 0.25 * bass_norm[(tonic + 5) % 12];

            // Opening + closing bass anchor emphasis.
            let anchor = 0.55 * open_norm[tonic] + 0.45 * recent_norm[tonic];

            // Cadential root-motion score.
            let cad = match mode {
                Mode::Major => cadence_major[tonic],
                Mode::Minor => cadence_minor[tonic],
            };

            // Mode-defining 3rd contrast (major 3rd vs minor 3rd) + raised 7th
            // harmonic-minor leading tone when in minor.
            let third_maj = chroma_norm[(tonic + 4) % 12];
            let third_min = chroma_norm[(tonic + 3) % 12];
            let mode_color = match mode {
                Mode::Major => third_maj - third_min,
                Mode::Minor => (third_min - third_maj) + 0.45 * chroma_norm[(tonic + 11) % 12],
            };

            let total_score = corr
                + WEIGHT_BASS_FUNCTIONAL * bass_func
                + WEIGHT_TONAL_ANCHOR * anchor
                + WEIGHT_CADENCE * cad
                + WEIGHT_MODE_COLOR * mode_color;

            if total_score > best_score {
                second_idx = best_idx;
                second_score = best_score;
                best_idx = idx;
                best_score = total_score;
                best_corr = corr;
            } else if total_score > second_score {
                second_idx = idx;
                second_score = total_score;
            }
        }

        let margin = (best_score - second_score).max(0.0);
        let best_tonic = PitchClass::from_index(best_idx % 12);
        let best_mode = if best_idx < 12 {
            Mode::Major
        } else {
            Mode::Minor
        };
        let runner_tonic = PitchClass::from_index(second_idx % 12);
        let runner_mode = if second_idx < 12 {
            Mode::Major
        } else {
            Mode::Minor
        };

        // Confidence combines profile fit, top-1/top-2 separation margin,
        // spectral tonality, and warmup ramp.
        let corr_term = ((best_corr - 0.20) / 0.65).clamp(0.0, 1.0);
        let margin_term = (margin / 0.22).clamp(0.0, 1.0);
        let tonal_term = ((mean_tonality - 0.12) / 0.55).clamp(0.0, 1.0);
        let warmup = (tonal_dur / 3.0).clamp(0.35, 1.0);
        let conf_val = (0.55 * corr_term + 0.45 * margin_term) * (0.4 + 0.6 * tonal_term) * warmup;
        let confidence = Confidence::new(conf_val as f32);

        let best_key = MusicalKey {
            tonic: best_tonic,
            mode: best_mode,
            confidence,
        };
        let runner_key = MusicalKey {
            tonic: runner_tonic,
            mode: runner_mode,
            confidence: Confidence::new((conf_val * 0.8).clamp(0.0, 1.0) as f32),
        };

        self.current_eval = Some(KeyEval {
            best: best_key,
            best_score,
            best_corr,
            runner_up: runner_key,
            runner_up_score: second_score,
        });

        // Abstention gates:
        // 1. Profile correlation must exceed atonal/flat-chroma threshold.
        if best_corr < MIN_PROFILE_CORRELATION {
            self.current = None;
            return;
        }
        // 2. General top-1 vs top-2 margin (rejects symmetrical whole-tone /
        //    diminished / chromatic distributions where multiple keys tie).
        if margin < MIN_GENERAL_KEY_MARGIN {
            self.current = None;
            return;
        }
        // 3. Relative major/minor margin gate: if the runner-up is the relative
        //    major/minor and the separation is inside RELATIVE_KEY_MARGIN_EPS,
        //    abstain rather than flipping a coin.
        if is_relative_pair(best_tonic, best_mode, runner_tonic, runner_mode)
            && margin < RELATIVE_KEY_MARGIN_EPS
        {
            self.current = None;
            return;
        }
        // 4. Overall confidence threshold.
        if !confidence.meets(MIN_KEY_CONFIDENCE) {
            self.current = None;
            return;
        }

        self.current = Some(best_key);
    }
}

impl Default for ChromaKeyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyTracker for ChromaKeyTracker {
    fn push_pcm(&mut self, block: &PcmBlock) {
        ChromaKeyTracker::push_pcm(self, block);
    }

    fn estimate(&self) -> Option<MusicalKey> {
        ChromaKeyTracker::estimate(self)
    }

    fn reset(&mut self) {
        ChromaKeyTracker::reset(self);
    }
}

// ---------------------------------------------------------------------------
// Track-level KeyDecision layer (mirrors TempoDecision)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct KeyChallenger {
    key_idx: usize,
    duration: Seconds,
    vote: f64,
}

/// Track-level musical key decision layer wrapping [`ChromaKeyTracker`].
///
/// Mirrors [`crate::onset_tempo::TempoDecision`]: accumulates
/// confidence-and-duration-weighted votes across all 24 major/minor keys,
/// requires non-diffuse consensus before committing an initial lock, holds the
/// established key across percussion breaks or noise (hysteresis), resists
/// relative major/minor flickering, and follows decisive mid-track modulations.
#[derive(Debug, Clone)]
pub struct KeyDecision {
    tracker: ChromaKeyTracker,
    last_block_at: Option<Seconds>,
    votes: [f64; 24],
    total_votes: f64,
    locked: Option<MusicalKey>,
    challenger: Option<KeyChallenger>,
}

impl KeyDecision {
    /// Create a fresh track-level key decision layer with no lock.
    pub fn new() -> Self {
        Self {
            tracker: ChromaKeyTracker::new(),
            last_block_at: None,
            votes: [0.0; 24],
            total_votes: 0.0,
            locked: None,
            challenger: None,
        }
    }

    /// Current stable track key, or `None` before any confident lock has been
    /// established.
    pub fn current(&self) -> Option<MusicalKey> {
        self.locked
    }

    /// Raw sliding-window estimate from the underlying [`ChromaKeyTracker`].
    pub fn window_estimate(&self) -> Option<MusicalKey> {
        self.tracker.estimate()
    }

    /// Feed one PCM audio block into the chroma tracker and update the
    /// track-level key decision.
    pub fn push_pcm(&mut self, block: &PcmBlock) {
        let dt = match self.last_block_at {
            Some(prev) if block.start > prev => (block.start - prev).min(MAX_BLOCK_DT),
            Some(_) => block.duration().clamp(0.001, MAX_BLOCK_DT),
            None => block.duration().clamp(DEFAULT_BLOCK_DT, MAX_BLOCK_DT),
        };
        if self.last_block_at.is_none_or(|prev| block.start >= prev) {
            self.last_block_at = Some(block.start);
        }

        self.tracker.push_pcm(block);

        let Some(est) = self.tracker.estimate() else {
            // Breakdown / noise / ambiguous window hysteresis: hold locked key
            // and gently decay any uncommitted challenger.
            if let Some(ch) = self.challenger.as_mut() {
                let decay = (-dt / 2.5).exp();
                ch.duration *= decay;
                ch.vote *= decay;
                if ch.duration < 0.05 {
                    self.challenger = None;
                }
            }
            return;
        };

        let est_idx = key_to_index(est.tonic, est.mode);
        let vote_weight = f64::from(est.confidence.score()) * dt;
        self.votes[est_idx] += vote_weight;
        self.total_votes += vote_weight;

        match self.locked {
            None => self.try_initial_lock(est),
            Some(cur) => self.update_locked(cur, est, est_idx, dt, vote_weight),
        }
    }

    /// Reset all chroma and track-level voting state (new track).
    pub fn reset(&mut self) {
        self.tracker.reset();
        self.last_block_at = None;
        self.votes = [0.0; 24];
        self.total_votes = 0.0;
        self.locked = None;
        self.challenger = None;
    }

    fn leading_key_vote(&self) -> Option<(usize, f64, usize, f64)> {
        let mut best_idx = 0_usize;
        let mut best_val = 0.0_f64;
        let mut second_idx = 1_usize;
        let mut second_val = 0.0_f64;
        for (idx, &v) in self.votes.iter().enumerate() {
            if v > best_val {
                second_idx = best_idx;
                second_val = best_val;
                best_idx = idx;
                best_val = v;
            } else if v > second_val {
                second_idx = idx;
                second_val = v;
            }
        }
        if best_val <= 0.0 {
            None
        } else {
            Some((best_idx, best_val, second_idx, second_val))
        }
    }

    fn try_initial_lock(&mut self, est: MusicalKey) {
        let Some((best_idx, best_vote, second_idx, second_vote)) = self.leading_key_vote() else {
            return;
        };
        if best_vote < MIN_INITIAL_KEY_LOCK_VOTE {
            return;
        }
        let share = if self.total_votes > 1e-9 {
            best_vote / self.total_votes
        } else {
            0.0
        };
        if share < MIN_INITIAL_KEY_LOCK_SHARE {
            return;
        }
        // If top-2 track votes are a relative major/minor pair that are nearly
        // tied, stay uncommitted until one side pulls ahead cleanly.
        let (t1, m1) = index_to_key(best_idx);
        let (t2, m2) = index_to_key(second_idx);
        if is_relative_pair(t1, m1, t2, m2) && second_vote > 0.0 && best_vote < second_vote * 1.25 {
            return;
        }
        self.locked = Some(MusicalKey {
            tonic: t1,
            mode: m1,
            confidence: est.confidence,
        });
        self.challenger = None;
    }

    fn update_locked(
        &mut self,
        cur: MusicalKey,
        est: MusicalKey,
        est_idx: usize,
        dt: Seconds,
        vote_weight: f64,
    ) {
        let cur_idx = key_to_index(cur.tonic, cur.mode);
        if est_idx == cur_idx {
            // Confirming the established key: clear challenger and smooth confidence.
            self.challenger = None;
            let alpha = (1.0 - (-dt / 1.5).exp()).clamp(0.01, 1.0) as f32;
            let next_conf =
                cur.confidence.score() + alpha * (est.confidence.score() - cur.confidence.score());
            self.locked = Some(MusicalKey {
                tonic: cur.tonic,
                mode: cur.mode,
                confidence: Confidence::new(next_conf.max(MIN_KEY_CONFIDENCE)),
            });
            return;
        }

        // Accumulate contradictory window into challenger.
        let ch = match self.challenger {
            Some(mut prev) if prev.key_idx == est_idx => {
                prev.duration += dt;
                prev.vote += vote_weight;
                prev
            }
            _ => KeyChallenger {
                key_idx: est_idx,
                duration: dt,
                vote: vote_weight,
            },
        };
        self.challenger = Some(ch);

        let cur_vote = self.votes[cur_idx];
        let cand_vote = self.votes[est_idx];

        // Relative major/minor hysteresis: never flicker between relative keys
        // unless the challenger is BOTH sustained and decisively ahead in track votes.
        if is_relative_pair(cur.tonic, cur.mode, est.tonic, est.mode) {
            if ch.duration >= RELATIVE_SWITCH_MIN_SECONDS
                && cand_vote >= cur_vote * RELATIVE_SWITCH_VOTE_FACTOR
            {
                let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
                self.locked = Some(MusicalKey {
                    tonic: est.tonic,
                    mode: est.mode,
                    confidence: Confidence::new(mean_conf.max(MIN_KEY_CONFIDENCE)),
                });
                self.challenger = None;
            }
            return;
        }

        // Cumulative vote-leader overthrow (e.g. recovery from an intro ambiguity).
        if ch.duration >= 1.5
            && cand_vote >= KEY_VOTE_OVERTHROW_MIN_VOTE
            && cand_vote >= cur_vote * KEY_VOTE_OVERTHROW_FACTOR
        {
            let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
            self.locked = Some(MusicalKey {
                tonic: est.tonic,
                mode: est.mode,
                confidence: Confidence::new(mean_conf.max(MIN_KEY_CONFIDENCE)),
            });
            self.challenger = None;
            return;
        }

        // Sustained mid-track modulation to a new key.
        if ch.duration >= KEY_CHANGE_MIN_SECONDS && ch.vote >= KEY_CHANGE_MIN_VOTE {
            for v in &mut self.votes {
                *v *= 0.25;
            }
            self.total_votes *= 0.25;
            self.votes[est_idx] += ch.vote;
            self.total_votes += ch.vote;
            let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
            self.locked = Some(MusicalKey {
                tonic: est.tonic,
                mode: est.mode,
                confidence: Confidence::new(mean_conf.max(MIN_KEY_CONFIDENCE)),
            });
            self.challenger = None;
        }
    }
}

impl Default for KeyDecision {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyTracker for KeyDecision {
    fn push_pcm(&mut self, block: &PcmBlock) {
        KeyDecision::push_pcm(self, block);
    }

    fn estimate(&self) -> Option<MusicalKey> {
        KeyDecision::current(self)
    }

    fn reset(&mut self) {
        KeyDecision::reset(self);
    }
}

// ---------------------------------------------------------------------------
// Helpers (std-only)
// ---------------------------------------------------------------------------

fn key_to_index(tonic: PitchClass, mode: Mode) -> usize {
    let base = tonic as usize;
    match mode {
        Mode::Major => base,
        Mode::Minor => base + 12,
    }
}

fn index_to_key(idx: usize) -> (PitchClass, Mode) {
    let tonic = PitchClass::from_index(idx % 12);
    let mode = if idx < 12 { Mode::Major } else { Mode::Minor };
    (tonic, mode)
}

/// True when `(t1, m1)` and `(t2, m2)` are relative major/minor (e.g. C major
/// and A minor: minor tonic + 3 semitones == major tonic).
fn is_relative_pair(t1: PitchClass, m1: Mode, t2: PitchClass, m2: Mode) -> bool {
    match (m1, m2) {
        (Mode::Minor, Mode::Major) => (t1 as u8 + 3) % 12 == t2 as u8,
        (Mode::Major, Mode::Minor) => (t2 as u8 + 3) % 12 == t1 as u8,
        _ => false,
    }
}

/// Per-octave chroma weight emphasizing core harmony (C2–B5) while gently
/// tapering deep sub-bass rumble (< C2) and high overtone bands (> C6, e.g.
/// khoomei H8–H13 overtone melodies).
fn octave_weight(midi: f32) -> f32 {
    if midi < 36.0 {
        0.55
    } else if midi < 48.0 {
        1.00
    } else if midi < 72.0 {
        1.15
    } else if midi < 84.0 {
        0.85
    } else if midi < 96.0 {
        0.35
    } else {
        0.15
    }
}

/// Smoothly accumulate `energy` into the nearest pitch-class bin(s) for a
/// fractional MIDI note number.
fn accumulate_pitch_class(chroma: &mut [f32; 12], midi: f32, energy: f32) {
    if energy <= 0.0 || !midi.is_finite() {
        return;
    }
    let nearest = midi.round();
    let frac = (midi - nearest).abs();
    if frac <= 0.45 {
        let pc = (nearest as i32).rem_euclid(12) as usize;
        // Raised-cosine weighting peaks at exact equal temperament and tapers
        // cleanly toward quarter-tone boundaries.
        let w = 0.5 * (1.0 + (std::f32::consts::PI * (frac / 0.50)).cos());
        chroma[pc] += energy * w;
    }
}

/// Lookup maximum spectral magnitude within ±1 bin of `freq_hz`.
fn local_peak_mag(mag: &[f32], freq_hz: f32, df: f32) -> f32 {
    let center = (freq_hz / df).round() as isize;
    let mut best = 0.0_f32;
    for off in -1_isize..=1_isize {
        let idx = center + off;
        if idx >= 0 && (idx as usize) < mag.len() {
            best = best.max(mag[idx as usize]);
        }
    }
    best
}

fn normalize_l1(v: [f64; 12]) -> [f64; 12] {
    let sum: f64 = v.iter().sum();
    if sum <= 1e-12 {
        return [0.0; 12];
    }
    let mut out = [0.0_f64; 12];
    for i in 0..12 {
        out[i] = v[i] / sum;
    }
    out
}

/// Pearson correlation between `chroma` and `profile` rotated so that index 0
/// of `profile` aligns with `tonic`.
fn rotated_pearson(chroma: &[f64; 12], profile: &[f64; 12], tonic: usize) -> f64 {
    let mean_x = chroma.iter().sum::<f64>() / 12.0;
    let mean_y = profile.iter().sum::<f64>() / 12.0;
    let mut num = 0.0_f64;
    let mut den_x = 0.0_f64;
    let mut den_y = 0.0_f64;
    for step in 0..12 {
        let dx = chroma[(tonic + step) % 12] - mean_x;
        let dy = profile[step] - mean_y;
        num += dx * dy;
        den_x += dx * dx;
        den_y += dy * dy;
    }
    let denom = (den_x * den_y).sqrt();
    if denom > 1e-12 {
        (num / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (std-only, zero heap allocation).
pub(crate) fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn midi_hz(midi: f32) -> f32 {
        440.0 * 2.0_f32.powf((midi - 69.0) / 12.0)
    }

    fn feed_samples<T: KeyTracker>(tracker: &mut T, sr: u32, samples: &[f32]) {
        let block_frames = 1024_usize;
        for (idx, chunk) in samples.chunks(block_frames).enumerate() {
            let block = PcmBlock {
                start: (idx * block_frames) as f64 / f64::from(sr),
                sample_rate: sr,
                channels: 1,
                samples: chunk.to_vec(),
            };
            tracker.push_pcm(&block);
        }
    }

    fn synth_chord_loop(
        sr: u32,
        dur_s: f32,
        tonic: usize,
        chords: &[(usize, [usize; 3])],
        subharmonic: bool,
    ) -> Vec<f32> {
        let total = (sr as f32 * dur_s) as usize;
        let mut out = vec![0.0_f32; total];
        let bar_samples = sr as usize * 2; // 2 s per chord
        for (i, sample) in out.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let bar = (i / bar_samples) % chords.len();
            let (root_off, ivs) = chords[bar];
            let bass_midi = 36 + ((tonic + root_off) % 12);
            let bass_hz = midi_hz(bass_midi as f32);
            let mut v = (TAU * bass_hz * t).sin() * 0.35 + (TAU * bass_hz * 2.0 * t).sin() * 0.12;
            if subharmonic {
                let sub = bass_hz * 0.5;
                v += (TAU * sub * t).sin() * 0.30
                    + (TAU * sub * 3.0 * t).sin() * 0.18
                    + (TAU * sub * 5.0 * t).sin() * 0.07;
            }
            for &iv in &ivs {
                let f = midi_hz((48 + tonic + root_off + iv) as f32);
                v += (TAU * f * t).sin() * 0.16 + (TAU * f * 2.0 * t).sin() * 0.05;
            }
            *sample = v.clamp(-1.0, 1.0);
        }
        out
    }

    #[test]
    fn fft_recovers_single_sine_bin() {
        let mut re = vec![0.0_f32; 64];
        let mut im = vec![0.0_f32; 64];
        let target_bin = 7_usize;
        for (i, r) in re.iter_mut().enumerate() {
            *r = (TAU * target_bin as f32 * i as f32 / 64.0).cos();
        }
        fft_in_place(&mut re, &mut im);
        let mut peak_bin = 0_usize;
        let mut peak_mag = 0.0_f32;
        for k in 0..32 {
            let m = (re[k] * re[k] + im[k] * im[k]).sqrt();
            if m > peak_mag {
                peak_mag = m;
                peak_bin = k;
            }
        }
        assert_eq!(peak_bin, target_bin);
        assert!(peak_mag > 30.0);
    }

    #[test]
    fn separates_relative_major_and_natural_minor_pairs() {
        let sr = 44100_u32;
        // C major: I-V-vi-IV (shares every pitch class with A natural minor).
        let c_maj_pcm = synth_chord_loop(
            sr,
            10.0,
            0,
            &[
                (0, [0, 4, 7]),
                (7, [0, 4, 7]),
                (9, [0, 3, 7]),
                (5, [0, 4, 7]),
            ],
            false,
        );
        let mut dec_maj = KeyDecision::new();
        feed_samples(&mut dec_maj, sr, &c_maj_pcm);
        let got_maj = dec_maj.current().expect("C major must lock");
        assert_eq!(got_maj.tonic, PitchClass::C);
        assert_eq!(got_maj.mode, Mode::Major);

        // A natural minor: i-iv-v-i (NO raised G#, shares exact same 7 pitches as C major).
        let a_min_pcm = synth_chord_loop(
            sr,
            10.0,
            9,
            &[
                (0, [0, 3, 7]),
                (5, [0, 3, 7]),
                (7, [0, 3, 7]),
                (0, [0, 3, 7]),
            ],
            false,
        );
        let mut dec_min = KeyDecision::new();
        feed_samples(&mut dec_min, sr, &a_min_pcm);
        let got_min = dec_min.current().expect("A minor must lock");
        assert_eq!(got_min.tonic, PitchClass::A);
        assert_eq!(got_min.mode, Mode::Minor);
    }

    #[test]
    fn subharmonic_f0_over_2_does_not_drag_tonic() {
        let sr = 44100_u32;
        // D minor i-iv-V-i with heavy f0/2 + 3*(f0/2) + 5*(f0/2) subharmonic layer.
        let pcm = synth_chord_loop(
            sr,
            10.0,
            2,
            &[
                (0, [0, 3, 7]),
                (5, [0, 3, 7]),
                (7, [0, 4, 7]),
                (0, [0, 3, 7]),
            ],
            true,
        );
        let mut dec = KeyDecision::new();
        feed_samples(&mut dec, sr, &pcm);
        let got = dec.current().expect("D minor with subharmonic must lock");
        assert_eq!(got.tonic, PitchClass::D);
        assert_eq!(got.mode, Mode::Minor);
    }

    #[test]
    fn white_noise_and_chromatic_abstain() {
        let sr = 44100_u32;
        // Deterministic PRNG white noise.
        let mut state = 0x1234_5678_u32;
        let mut noise = Vec::with_capacity(sr as usize * 8);
        for _ in 0..(sr as usize * 8) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = ((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            noise.push(x * 0.4);
        }
        let mut dec_noise = KeyDecision::new();
        feed_samples(&mut dec_noise, sr, &noise);
        assert!(
            dec_noise.current().is_none(),
            "white noise must abstain, got {:?}",
            dec_noise.current()
        );

        // Equal-weight 12-tone chromatic sequence.
        let mut chrom = vec![0.0_f32; sr as usize * 8];
        let step = sr as usize / 4;
        for (i, s) in chrom.iter_mut().enumerate() {
            let pc = (i / step) % 12;
            let f = midi_hz((48 + pc) as f32);
            let t = i as f32 / sr as f32;
            *s = (TAU * f * t).sin() * 0.4;
        }
        let mut dec_chrom = KeyDecision::new();
        feed_samples(&mut dec_chrom, sr, &chrom);
        assert!(
            dec_chrom.current().is_none(),
            "chromatic loop must abstain, got {:?}",
            dec_chrom.current()
        );
    }

    #[test]
    fn key_decision_resists_relative_major_minor_flicker() {
        let mut dec = KeyDecision::new();
        let c_maj = MusicalKey {
            tonic: PitchClass::C,
            mode: Mode::Major,
            confidence: Confidence::new(0.80),
        };
        let a_min = MusicalKey {
            tonic: PitchClass::A,
            mode: Mode::Minor,
            confidence: Confidence::new(0.75),
        };
        let c_idx = key_to_index(c_maj.tonic, c_maj.mode);
        let a_idx = key_to_index(a_min.tonic, a_min.mode);
        dec.votes[c_idx] = 8.0;
        dec.total_votes = 8.0;
        dec.locked = Some(c_maj);

        // 3 seconds of relative minor (< 5 s and < 1.6x vote share) must NOT flip.
        for _ in 0..120 {
            let dt = 0.025;
            let vw = f64::from(a_min.confidence.score()) * dt;
            dec.votes[a_idx] += vw;
            dec.total_votes += vw;
            let cur = dec.locked.unwrap();
            dec.update_locked(cur, a_min, a_idx, dt, vw);
        }
        assert_eq!(dec.current().unwrap().tonic, PitchClass::C);
        assert_eq!(dec.current().unwrap().mode, Mode::Major);
    }

    #[test]
    fn runner_up_is_tracked_and_relative_margin_gate_works() {
        let sr = 44100_u32;
        // Symmetrically alternate equal-length C major and A minor triads
        // (balanced opening/closing pair): the top two keys are C major and A
        // minor, and when their score margin falls inside RELATIVE_KEY_MARGIN_EPS
        // the gated estimate must abstain rather than coin-flip.
        let pcm = synth_chord_loop(
            sr,
            8.0,
            0,
            &[
                (0, [0, 4, 7]),
                (9, [0, 3, 7]),
                (9, [0, 3, 7]),
                (0, [0, 4, 7]),
            ],
            false,
        );
        let mut tracker = ChromaKeyTracker::new();
        feed_samples(&mut tracker, sr, &pcm);
        let eval = tracker.last_eval().expect("expected internal evaluation");
        assert!(eval.best_corr > 0.4);
        assert!(eval.best_score >= eval.runner_up_score);
        assert!(
            is_relative_pair(
                eval.best.tonic,
                eval.best.mode,
                eval.runner_up.tonic,
                eval.runner_up.mode
            ),
            "expected relative C major / A minor top-2, got {:?} vs {:?}",
            eval.best,
            eval.runner_up
        );
        if eval.best_score - eval.runner_up_score < RELATIVE_KEY_MARGIN_EPS {
            assert!(tracker.estimate().is_none());
        }
    }
}
