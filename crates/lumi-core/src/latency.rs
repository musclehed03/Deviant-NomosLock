//! Latency calibration (in v1, locked 2026-12-19).
//!
//! Two delays matter: the analysis path (sound in → engine knows) and the
//! output path (host renders → sound/pixels out). The calibrator measures
//! what it can automatically and produces one offset, applied by the song
//! clock, so a beat the engine schedules is the beat the audience sees
//! and hears. Manual offset remains the performer's override.
//!
//! ## Calibration modes
//!
//! 1. **Direct offset estimation** ([`estimate_offset_from_pairs`],
//!    [`estimate_offset_against_grid`]): robust median-based estimator with
//!    MAD spread gating. Wild outliers cannot drag the estimate, and
//!    scattered/inconsistent evidence returns `None` rather than fabricating
//!    a bad offset.
//! 2. **Host-driven calibration session** ([`HostCalibrationSession`]): the
//!    core cannot hear a speaker or microphone on its own. The host emits a
//!    click pattern, records observed loopback/microphone timestamps (or uses
//!    [`detect_click_onsets_pcm`] on captured PCM), and hands them to the
//!    session to compute and store a [`LatencyProfile`].

use crate::clock::SongClock;
use crate::input::PcmBlock;
use crate::types::{Confidence, Seconds};

/// Minimum number of matched onset/click pairs required to emit a latency
/// estimate.
pub const MIN_CALIBRATION_SAMPLES: usize = 5;

/// Maximum median absolute deviation (MAD) of residuals, in milliseconds,
/// allowed before the estimator refuses scattered evidence and returns `None`.
pub const MAX_ACCEPTED_MAD_MS: f64 = 15.0;

/// Maximum pairing window (seconds) when matching emitted clicks to observed
/// responses.
pub const MAX_PAIR_WINDOW_S: Seconds = 0.50;

/// Inlier radius around the median (milliseconds) used to reject bimodal or
/// uniformly scattered observations.
const INLIER_RADIUS_MS: f64 = 25.0;

/// Minimum fraction of matched observations that must fall within
/// [`INLIER_RADIUS_MS`] of the median.
const MIN_INLIER_RATIO: f64 = 0.55;

/// A latency profile for one device/configuration.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LatencyProfile {
    /// Measured analysis-path delay, milliseconds.
    pub analysis_ms: f64,
    /// Measured output-path delay, milliseconds.
    pub output_ms: f64,
}

impl LatencyProfile {
    /// Total offset the song clock should apply, milliseconds.
    pub fn total_offset_ms(&self) -> f64 {
        self.analysis_ms + self.output_ms
    }
}

/// The calibrator contract. Implementations run a short measurement
/// routine (e.g. click/response or loopback timestamps) and return the
/// resulting profile; hosts persist it per device.
pub trait LatencyCalibrator {
    /// Run calibration and return the measured profile.
    fn calibrate(&mut self) -> LatencyProfile;
}

/// Result of a robust median-based offset measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OffsetEstimate {
    /// Robust median offset (`observed - expected`), milliseconds.
    /// Positive means observed events arrive later than expected; negative
    /// means they arrive earlier.
    pub offset_ms: f64,
    /// Median absolute deviation (MAD) of the matched residuals, milliseconds.
    pub mad_ms: f64,
    /// Number of matched onset/click pairs contributing to the estimate.
    pub sample_count: usize,
    /// Confidence in this estimate (`0.0..=1.0`).
    pub confidence: Confidence,
}

/// Reason a [`HostCalibrationSession`] refused to produce a calibrated profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibrationFailure {
    /// No calibration run has been started yet.
    NotStarted,
    /// Fewer than [`MIN_CALIBRATION_SAMPLES`] click/response pairs were matched.
    InsufficientSamples,
    /// Observed timestamps were too scattered (high MAD or low inlier ratio).
    EvidenceTooScattered,
}

/// State of a host-driven latency calibration session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CalibrationState {
    /// Ready to start a new measurement.
    Idle,
    /// Actively collecting observed response timestamps for an emitted pattern.
    Measuring,
    /// Measurement succeeded; holds the measured [`LatencyProfile`] and
    /// underlying [`OffsetEstimate`].
    Calibrated(LatencyProfile, OffsetEstimate),
    /// Measurement refused to commit an untrustworthy offset.
    Failed(CalibrationFailure),
}

/// Estimate constant offset (`observed - expected`, ms) from emitted click
/// timestamps and observed response timestamps.
///
/// Each emitted click is matched greedily to the nearest unused observed
/// timestamp within `±MAX_PAIR_WINDOW_S`. Returns `None` when fewer than
/// [`MIN_CALIBRATION_SAMPLES`] pairs match or when residuals are too scattered
/// (`mad_ms > MAX_ACCEPTED_MAD_MS` or inlier ratio `< 0.55`).
pub fn estimate_offset_from_pairs(
    emitted: &[Seconds],
    observed: &[Seconds],
) -> Option<OffsetEstimate> {
    if emitted.len() < MIN_CALIBRATION_SAMPLES || observed.len() < MIN_CALIBRATION_SAMPLES {
        return None;
    }

    let mut used = vec![false; observed.len()];
    let mut residuals_ms = Vec::with_capacity(emitted.len());

    for &t_emit in emitted {
        let mut best_idx = None;
        let mut best_abs = MAX_PAIR_WINDOW_S;
        for (i, &t_obs) in observed.iter().enumerate() {
            if used[i] {
                continue;
            }
            let diff = (t_obs - t_emit).abs();
            if diff <= best_abs {
                best_abs = diff;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            used[idx] = true;
            residuals_ms.push((observed[idx] - t_emit) * 1000.0);
        }
    }

    summarize_residuals(&mut residuals_ms)
}

/// Estimate constant offset (`observed - grid`, ms) from detected onset
/// timestamps and the [`SongClock`] musical grid they should land on.
///
/// Each onset is wrapped circularly onto the nearest beat interval
/// `[-beat_dur/2, +beat_dur/2]` around the circular mean phase so beat-boundary
/// wrap-around cannot bias the median. Returns `None` when evidence is too
/// sparse or scattered.
pub fn estimate_offset_against_grid(
    onsets: &[Seconds],
    clock: &SongClock,
) -> Option<OffsetEstimate> {
    if onsets.len() < MIN_CALIBRATION_SAMPLES {
        return None;
    }
    let beat_dur = clock.beat_duration();
    if beat_dur <= 0.0 || !beat_dur.is_finite() {
        return None;
    }

    // Compute circular mean beat-phase angle to center residuals cleanly.
    let tau = std::f64::consts::TAU;
    let mut sin_sum = 0.0_f64;
    let mut cos_sum = 0.0_f64;
    let mut phases = Vec::with_capacity(onsets.len());
    for &t in onsets {
        let beat = clock.position_at(t).beat;
        let frac = beat - beat.round(); // in [-0.5, 0.5]
        let angle = frac * tau;
        sin_sum += angle.sin();
        cos_sum += angle.cos();
        phases.push(frac);
    }

    // Mean resultant length R in [0, 1]: near 0 means uniform/random scatter
    // around the beat cycle (instant guard against scattered random onsets).
    let r = (sin_sum * sin_sum + cos_sum * cos_sum).sqrt() / onsets.len() as f64;
    if r < 0.45 {
        return None;
    }

    // Center residuals in [-0.5, +0.5] beats around circular mean angle, then
    // express in milliseconds relative to beat 0 (wrapping into [-T/2, T/2]).
    let mean_frac = sin_sum.atan2(cos_sum) / tau;
    let mut centered_ms = Vec::with_capacity(phases.len());
    for &frac in &phases {
        let mut d = frac - mean_frac;
        if d > 0.5 {
            d -= 1.0;
        } else if d < -0.5 {
            d += 1.0;
        }
        centered_ms.push((mean_frac + d) * beat_dur * 1000.0);
    }

    let mut est = summarize_residuals(&mut centered_ms)?;
    // Fold final median into (-beat_dur/2, +beat_dur/2] ms.
    let half_beat_ms = beat_dur * 500.0;
    while est.offset_ms > half_beat_ms {
        est.offset_ms -= beat_dur * 1000.0;
    }
    while est.offset_ms <= -half_beat_ms {
        est.offset_ms += beat_dur * 1000.0;
    }
    Some(est)
}

/// Detect sharp click/transient onset timestamps from interleaved PCM blocks at
/// ~1 ms resolution (useful for host loopback click calibration or testing
/// shifted audio files without coarse block quantization).
///
/// Uses a short 2 ms RMS envelope with an adaptive threshold and refractory
/// window (`min_gap_s`, default `0.15 s`).
pub fn detect_click_onsets_pcm(blocks: &[PcmBlock], min_gap_s: Seconds) -> Vec<Seconds> {
    if blocks.is_empty() {
        return Vec::new();
    }
    let sr = blocks[0].sample_rate;
    let ch = usize::from(blocks[0].channels);
    if sr == 0 || ch == 0 {
        return Vec::new();
    }

    // Compute 1 ms energy frames across the audio stream.
    let hop = ((sr as usize) / 1000).max(1);
    let mut frame_times = Vec::new();
    let mut frame_rms = Vec::new();

    for blk in blocks {
        if blk.sample_rate != sr || usize::from(blk.channels) != ch {
            continue;
        }
        let n_frames = blk.samples.len() / ch;
        let mut pos = 0_usize;
        while pos < n_frames {
            let end = (pos + hop).min(n_frames);
            let mut sq = 0.0_f64;
            for f in pos..end {
                let mut mono = 0.0_f64;
                for c in 0..ch {
                    mono += f64::from(blk.samples[f * ch + c]);
                }
                mono /= ch as f64;
                sq += mono * mono;
            }
            let rms = (sq / (end - pos).max(1) as f64).sqrt();
            frame_times.push(blk.start + pos as f64 / f64::from(sr));
            frame_rms.push(rms);
            pos = end;
        }
    }

    if frame_rms.len() < 8 {
        return Vec::new();
    }

    let peak_rms = frame_rms.iter().copied().fold(0.0_f64, f64::max);
    if peak_rms < 1e-4 {
        return Vec::new();
    }

    // Compute positive half-wave first difference (onset rise) and pick
    // thresholded leading edges.
    let mut rise = vec![0.0_f64; frame_rms.len()];
    let mut max_rise = 0.0_f64;
    for i in 2..frame_rms.len() {
        let prev = 0.5 * (frame_rms[i - 1] + frame_rms[i - 2]);
        let r = (frame_rms[i] - prev).max(0.0);
        rise[i] = r;
        if r > max_rise {
            max_rise = r;
        }
    }
    if max_rise < 1e-5 {
        return Vec::new();
    }

    let thresh = max_rise * 0.22;
    let gap = min_gap_s.max(0.05);
    let mut onsets = Vec::new();
    let mut last_t = -1e9_f64;

    let mut i = 2_usize;
    while i + 1 < rise.len() {
        if rise[i] >= thresh && frame_times[i] - last_t >= gap {
            // Walk back at most 2 ms to the earliest sample where the onset
            // crossed 35% of the local rise peak (precise leading edge).
            let mut local_peak_idx = i;
            let search_end = (i + 8).min(rise.len());
            for j in i..search_end {
                if rise[j] > rise[local_peak_idx] {
                    local_peak_idx = j;
                }
            }
            let edge_thr = rise[local_peak_idx] * 0.35;
            let mut edge_idx = local_peak_idx;
            while edge_idx > i.saturating_sub(2) && rise[edge_idx - 1] >= edge_thr {
                edge_idx -= 1;
            }
            let t = frame_times[edge_idx];
            onsets.push(t);
            last_t = t;
            i = local_peak_idx + 1;
        } else {
            i += 1;
        }
    }
    onsets
}

/// Host-driven latency calibration state machine.
///
/// The core cannot drive a speaker or read a microphone directly. The host:
/// 1. Calls [`Self::start_click_pattern`] or [`Self::start_periodic_clicks`] to
///    obtain/register the click emission schedule.
/// 2. Plays the clicks through the output device and records measured loopback
///    or microphone timestamps via [`Self::record_response`] (or
///    [`Self::record_round_trip`]).
/// 3. Calls [`Self::finish`] to compute and store the verified [`LatencyProfile`]
///    — or receive an explicit [`CalibrationFailure`] if the measurements were
///    too sparse or scattered.
#[derive(Debug, Clone)]
pub struct HostCalibrationSession {
    analysis_ms: f64,
    expected_clicks: Vec<Seconds>,
    observed_responses: Vec<Seconds>,
    state: CalibrationState,
}

impl HostCalibrationSession {
    /// Create a new idle session with a known analysis-path delay (ms, `0.0`
    /// when measuring combined loopback round-trip delay).
    pub fn new(analysis_ms: f64) -> Self {
        Self {
            analysis_ms,
            expected_clicks: Vec::new(),
            observed_responses: Vec::new(),
            state: CalibrationState::Idle,
        }
    }

    /// Current session state.
    pub fn state(&self) -> CalibrationState {
        self.state
    }

    /// The calibrated profile, if calibration has succeeded.
    pub fn profile(&self) -> Option<LatencyProfile> {
        match self.state {
            CalibrationState::Calibrated(profile, _) => Some(profile),
            _ => None,
        }
    }

    /// The underlying robust offset estimate, if calibration has succeeded.
    pub fn last_estimate(&self) -> Option<OffsetEstimate> {
        match self.state {
            CalibrationState::Calibrated(_, est) => Some(est),
            _ => None,
        }
    }

    /// Begin a measurement session with explicit click emission times.
    pub fn start_click_pattern(&mut self, emission_times: Vec<Seconds>) {
        self.expected_clicks = emission_times;
        self.observed_responses.clear();
        self.state = CalibrationState::Measuring;
    }

    /// Begin a measurement session with `count` evenly spaced clicks starting
    /// at `start_s` separated by `interval_s`, returning the schedule for the
    /// host to play.
    pub fn start_periodic_clicks(
        &mut self,
        start_s: Seconds,
        interval_s: Seconds,
        count: usize,
    ) -> Vec<Seconds> {
        let step = interval_s.max(0.1);
        let times: Vec<Seconds> = (0..count).map(|i| start_s + i as f64 * step).collect();
        self.start_click_pattern(times.clone());
        times
    }

    /// Record one observed response timestamp (seconds on the same monotonic
    /// clock as the emitted clicks).
    pub fn record_response(&mut self, observed_at: Seconds) {
        if matches!(self.state, CalibrationState::Measuring) && observed_at.is_finite() {
            self.observed_responses.push(observed_at);
        }
    }

    /// Convenience helper when the host captures paired `(emitted, observed)`
    /// round-trip timestamps directly.
    pub fn record_round_trip(&mut self, emitted_at: Seconds, observed_at: Seconds) {
        if !matches!(self.state, CalibrationState::Measuring) {
            self.expected_clicks.clear();
            self.observed_responses.clear();
            self.state = CalibrationState::Measuring;
        }
        if emitted_at.is_finite() && observed_at.is_finite() {
            self.expected_clicks.push(emitted_at);
            self.observed_responses.push(observed_at);
        }
    }

    /// Finish the session and compute the verified [`LatencyProfile`].
    ///
    /// Refuses with [`CalibrationFailure`] rather than storing a noisy guess.
    pub fn finish(&mut self) -> Result<(LatencyProfile, OffsetEstimate), CalibrationFailure> {
        if !matches!(self.state, CalibrationState::Measuring) {
            return match self.state {
                CalibrationState::Calibrated(p, e) => Ok((p, e)),
                CalibrationState::Failed(err) => Err(err),
                _ => {
                    self.state = CalibrationState::Failed(CalibrationFailure::NotStarted);
                    Err(CalibrationFailure::NotStarted)
                }
            };
        }

        if self.expected_clicks.len() < MIN_CALIBRATION_SAMPLES
            || self.observed_responses.len() < MIN_CALIBRATION_SAMPLES
        {
            self.state = CalibrationState::Failed(CalibrationFailure::InsufficientSamples);
            return Err(CalibrationFailure::InsufficientSamples);
        }

        match estimate_offset_from_pairs(&self.expected_clicks, &self.observed_responses) {
            Some(est) => {
                let profile = LatencyProfile {
                    analysis_ms: self.analysis_ms,
                    output_ms: est.offset_ms,
                };
                self.state = CalibrationState::Calibrated(profile, est);
                Ok((profile, est))
            }
            None => {
                self.state = CalibrationState::Failed(CalibrationFailure::EvidenceTooScattered);
                Err(CalibrationFailure::EvidenceTooScattered)
            }
        }
    }

    /// Reset back to [`CalibrationState::Idle`].
    pub fn reset(&mut self) {
        self.expected_clicks.clear();
        self.observed_responses.clear();
        self.state = CalibrationState::Idle;
    }
}

impl Default for HostCalibrationSession {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl LatencyCalibrator for HostCalibrationSession {
    fn calibrate(&mut self) -> LatencyProfile {
        match self.finish() {
            Ok((profile, _)) => profile,
            Err(_) => self.profile().unwrap_or_default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn summarize_residuals(residuals_ms: &mut [f64]) -> Option<OffsetEstimate> {
    if residuals_ms.len() < MIN_CALIBRATION_SAMPLES {
        return None;
    }
    residuals_ms.sort_by(|a, b| a.total_cmp(b));
    let med = median_sorted(residuals_ms);

    let mut abs_devs: Vec<f64> = residuals_ms.iter().map(|&r| (r - med).abs()).collect();
    abs_devs.sort_by(|a, b| a.total_cmp(b));
    let mad = median_sorted(&abs_devs);

    if mad > MAX_ACCEPTED_MAD_MS {
        return None;
    }

    let inliers = abs_devs.iter().filter(|&&d| d <= INLIER_RADIUS_MS).count();
    let inlier_ratio = inliers as f64 / residuals_ms.len() as f64;
    if inlier_ratio < MIN_INLIER_RATIO {
        return None;
    }

    let count_factor = ((residuals_ms.len() as f64) / 12.0).clamp(0.45, 1.0);
    let spread_factor = (1.0 - mad / MAX_ACCEPTED_MAD_MS).clamp(0.0, 1.0);
    let confidence = Confidence::new((count_factor * (0.35 + 0.65 * spread_factor)) as f32);

    Some(OffsetEstimate {
        offset_ms: med,
        mad_ms: mad,
        sample_count: residuals_ms.len(),
        confidence,
    })
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Meter;

    #[test]
    fn median_estimator_recovers_constant_shifts_with_wild_outliers() {
        let emitted: Vec<Seconds> = (0..12).map(|i| 0.5 + i as f64 * 0.5).collect();
        // +35 ms constant shift, plus 2 wild outliers (+210 ms and -180 ms)
        let mut obs_pos: Vec<Seconds> = emitted.iter().map(|&t| t + 0.035).collect();
        obs_pos[2] += 0.210;
        obs_pos[9] -= 0.180;
        let est = estimate_offset_from_pairs(&emitted, &obs_pos).expect("should estimate");
        assert!((est.offset_ms - 35.0).abs() <= 1.0, "got {}", est.offset_ms);
        assert!(est.mad_ms < 2.0);
        assert!(est.confidence.meets(0.75));

        // -20 ms constant shift with slight ±1.5 ms jitter
        let jitter = [0.001, -0.0015, 0.0005, -0.001, 0.0015, 0.0, -0.0005, 0.001, -0.001, 0.0, 0.0005, -0.001];
        let obs_neg: Vec<Seconds> = emitted
            .iter()
            .zip(jitter.iter())
            .map(|(&t, &j)| t - 0.020 + j)
            .collect();
        let est_neg = estimate_offset_from_pairs(&emitted, &obs_neg).expect("should estimate");
        assert!(
            (est_neg.offset_ms - (-20.0)).abs() <= 2.0,
            "got {}",
            est_neg.offset_ms
        );
    }

    #[test]
    fn scattered_random_onsets_return_none() {
        let clock = SongClock::new(120.0, Meter::default(), 0.0);
        // Deterministic pseudo-random shifts spanning [-240 ms, +240 ms]
        let mut lcg: u64 = 987654321;
        let mut onsets = Vec::new();
        for i in 0..24 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((lcg >> 33) as f64) / (u32::MAX as f64); // [0, 1)
            let shift = (u - 0.5) * 0.48; // [-240 ms, +240 ms]
            onsets.push(i as f64 * 0.5 + shift);
        }
        assert!(
            estimate_offset_against_grid(&onsets, &clock).is_none(),
            "scattered random onsets must return None"
        );
    }

    #[test]
    fn host_calibration_session_lifecycle() {
        let mut session = HostCalibrationSession::new(4.0);
        assert_eq!(session.state(), CalibrationState::Idle);
        let clicks = session.start_periodic_clicks(1.0, 0.5, 10);
        assert_eq!(session.state(), CalibrationState::Measuring);
        for t in clicks {
            session.record_response(t + 0.035);
        }
        let (profile, est) = session.finish().expect("calibration succeeds");
        assert!((profile.output_ms - 35.0).abs() < 1e-6);
        assert!((profile.analysis_ms - 4.0).abs() < 1e-6);
        assert!((profile.total_offset_ms() - 39.0).abs() < 1e-6);
        assert_eq!(est.sample_count, 10);
        assert_eq!(session.calibrate(), profile);
    }
}
