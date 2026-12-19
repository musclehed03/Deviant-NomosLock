//! Inter-onset-interval (IOI) histogram tempo tracker.
//!
//! Collects kick-lane (lane 0) onsets within a sliding time window, builds an
//! IOI histogram over 40–240 BPM, scores candidate tempi by how cleanly they
//! explain the observed onsets (including integer multiples of the beat
//! period), and applies half/double octave disambiguation toward the 70–170
//! BPM heartland.
//!
//! When the kick lane has too few in-range intervals (for example a 3/4 waltz
//! with kick only on beat 1, or a kickless breakdown), the tracker falls back
//! to coalesced all-lane onsets before deciding whether a confident tempo
//! exists. If confidence stays below [`MIN_CONFIDENCE`], [`TempoTracker::estimate`]
//! returns `None`.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use crate::analyzer::{AnalysisFrame, Onset};
use crate::tempo::{TempoEstimate, TempoTracker, MIN_CONFIDENCE};
use crate::types::{Confidence, Seconds};

const MIN_BPM: f64 = 40.0;
const MAX_BPM: f64 = 240.0;

/// Heartland tempo range preferred during half/double disambiguation.
const HEARTLAND_MIN_BPM: f64 = 70.0;
const HEARTLAND_MAX_BPM: f64 = 170.0;

/// Sliding history window (seconds) so tempo drift is tracked rather than blurred.
const WINDOW_SECONDS: Seconds = 10.0;
/// Hard cap on stored onsets to guarantee bounded memory and O(1) amortized work.
const MAX_ONSETS: usize = 128;
/// Minimum onsets required before attempting a tempo lock.
const MIN_ONSETS: usize = 4;

/// Histogram resolution (BPM per bin) spanning `MIN_BPM..=MAX_BPM`.
const HIST_STEP_BPM: f64 = 0.5;
const HIST_BINS: usize = 401; // (240 - 40) / 0.5 + 1

/// Maximum index lag when forming inter-onset intervals (keeps work linear).
const MAX_PAIR_LAG: usize = 4;
/// Maximum number of histogram peaks scored in full.
const MAX_CANDIDATES: usize = 12;

/// Coalescing window (seconds) when merging multi-lane onsets for fallback.
const ALL_LANE_MERGE_SECONDS: Seconds = 0.060;

/// Relative explained-onset threshold required for an octave fold (2x or x/2)
/// into the heartland to be accepted.
const OCTAVE_EXPLAINED_RATIO: f64 = 0.85;

/// Tempo tracker driven by [`AnalysisFrame`] onsets.
#[derive(Debug, Clone)]
pub struct OnsetTempoTracker {
    kick_onsets: VecDeque<Onset>,
    all_onsets: VecDeque<Onset>,
    latest_time: Seconds,
    current: Option<TempoEstimate>,
}

impl OnsetTempoTracker {
    /// Create a new tracker with no history.
    pub fn new() -> Self {
        Self {
            kick_onsets: VecDeque::with_capacity(MAX_ONSETS),
            all_onsets: VecDeque::with_capacity(MAX_ONSETS),
            latest_time: 0.0,
            current: None,
        }
    }

    fn push_kick(&mut self, onset: Onset) {
        if let Some(last) = self.kick_onsets.back() {
            if onset.at < last.at {
                return;
            }
        }
        if self.kick_onsets.len() == MAX_ONSETS {
            self.kick_onsets.pop_front();
        }
        self.kick_onsets.push_back(onset);
    }

    fn push_all_lane(&mut self, onset: Onset) {
        if let Some(last) = self.all_onsets.back_mut() {
            if onset.at < last.at {
                return;
            }
            // Coalesce simultaneous multi-band triggers from the same hit.
            if onset.at - last.at < ALL_LANE_MERGE_SECONDS {
                if onset.strength > last.strength {
                    last.strength = onset.strength;
                }
                return;
            }
        }
        if self.all_onsets.len() == MAX_ONSETS {
            self.all_onsets.pop_front();
        }
        self.all_onsets.push_back(onset);
    }

    fn prune(&mut self, now: Seconds) {
        let cutoff = now - WINDOW_SECONDS;
        while let Some(front) = self.kick_onsets.front() {
            if front.at < cutoff {
                self.kick_onsets.pop_front();
            } else {
                break;
            }
        }
        while let Some(front) = self.all_onsets.front() {
            if front.at < cutoff {
                self.all_onsets.pop_front();
            } else {
                break;
            }
        }
    }

    fn recompute(&mut self) {
        // Primary path: kick-lane (lane 0) onsets.
        if let Some(est) = estimate_from_onsets(&self.kick_onsets) {
            self.current = Some(est);
            return;
        }
        // Fallback when kicks are absent or slower than MIN_BPM (e.g. 3/4 waltz
        // with kick only on beat 1): evaluate coalesced all-lane onsets.
        self.current = estimate_from_onsets(&self.all_onsets);
    }
}

impl Default for OnsetTempoTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl TempoTracker for OnsetTempoTracker {
    fn push(&mut self, frame: &AnalysisFrame) {
        if frame.at > self.latest_time {
            self.latest_time = frame.at;
        }
        let had_new_onsets = !frame.onsets.is_empty();
        for &onset in &frame.onsets {
            if onset.at > self.latest_time {
                self.latest_time = onset.at;
            }
            if onset.lane == 0 {
                self.push_kick(onset);
            }
            self.push_all_lane(onset);
        }

        self.prune(self.latest_time);

        if had_new_onsets {
            self.recompute();
        } else if self.kick_onsets.len() < MIN_ONSETS && self.all_onsets.len() < MIN_ONSETS {
            self.current = None;
        }
    }

    fn estimate(&self) -> Option<TempoEstimate> {
        self.current
    }

    fn reset(&mut self) {
        self.kick_onsets.clear();
        self.all_onsets.clear();
        self.latest_time = 0.0;
        self.current = None;
    }
}

#[derive(Debug, Clone, Copy)]
struct CandidateEval {
    bpm: f64,
    grid_score: f64,
    rank_score: f64,
}

fn estimate_from_onsets(onsets: &VecDeque<Onset>) -> Option<TempoEstimate> {
    let n = onsets.len();
    if n < MIN_ONSETS {
        return None;
    }

    // 1. Build an IOI histogram across 40..=240 BPM.
    let mut hist = [0.0_f64; HIST_BINS];
    let mut any_ioi = false;

    for i in 0..n {
        let a = onsets[i];
        let max_j = (i + MAX_PAIR_LAG).min(n - 1);
        for (j, &b) in onsets.iter().enumerate().take(max_j + 1).skip(i + 1) {
            let dt = b.at - a.at;
            if dt <= 0.0 {
                continue;
            }
            let bpm = 60.0 / dt;
            if !(MIN_BPM..=MAX_BPM).contains(&bpm) {
                continue;
            }
            any_ioi = true;
            let lag = (j - i) as f64;
            let pair_weight = (f64::from(a.strength) * f64::from(b.strength))
                .sqrt()
                .max(0.1)
                / lag;

            let center = (bpm - MIN_BPM) / HIST_STEP_BPM;
            let base = center.round() as isize;
            // Small triangular smear (±2 bins = ±1.0 BPM) to absorb jitter.
            for offset in -2_isize..=2_isize {
                let idx = base + offset;
                if (0..HIST_BINS as isize).contains(&idx) {
                    let dist = (center - idx as f64).abs();
                    let kernel = (1.0 - dist / 2.5).max(0.0);
                    hist[idx as usize] += pair_weight * kernel;
                }
            }
        }
    }

    if !any_ioi {
        return None;
    }

    // 2. Collect top local peaks from the histogram.
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    for i in 0..HIST_BINS {
        let val = hist[i];
        if val <= 0.0 {
            continue;
        }
        let left = if i > 0 { hist[i - 1] } else { 0.0 };
        let right = if i + 1 < HIST_BINS { hist[i + 1] } else { 0.0 };
        if val >= left && val >= right {
            peaks.push((i, val));
        }
    }
    if peaks.is_empty() {
        return None;
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.truncate(MAX_CANDIDATES);

    // 3. Score each candidate by how well it explains the onsets (with period refinement).
    let mut best: Option<CandidateEval> = None;
    for (bin, _) in peaks {
        let init_bpm = MIN_BPM + (bin as f64) * HIST_STEP_BPM;
        let eval = evaluate_and_refine(onsets, init_bpm);
        match best {
            Some(cur) if eval.rank_score <= cur.rank_score => {}
            _ => best = Some(eval),
        }
    }

    let mut winner = best?;
    let mut octave_corrected = false;

    // 4. Half/double disambiguation toward the 70–170 BPM heartland.
    if winner.bpm < HEARTLAND_MIN_BPM {
        let doubled = winner.bpm * 2.0;
        if doubled <= MAX_BPM {
            let alt = evaluate_and_refine(onsets, doubled);
            if alt.grid_score >= winner.grid_score * OCTAVE_EXPLAINED_RATIO {
                winner = alt;
                octave_corrected = true;
            }
        }
    } else if winner.bpm > HEARTLAND_MAX_BPM {
        let halved = winner.bpm * 0.5;
        if halved >= MIN_BPM {
            let alt = evaluate_and_refine(onsets, halved);
            if alt.grid_score >= winner.grid_score * OCTAVE_EXPLAINED_RATIO {
                winner = alt;
                octave_corrected = true;
            }
        }
    }

    // 5. Confidence from the winning candidate's share of explained onsets,
    //    gently ramped for very small onset counts to reject sparse noise flukes.
    let sample_ramp = (n as f64 / 6.0).min(1.0);
    let conf = Confidence::new((winner.grid_score * sample_ramp) as f32);
    if !conf.meets(MIN_CONFIDENCE) {
        return None;
    }

    Some(TempoEstimate {
        bpm: winner.bpm.clamp(MIN_BPM, MAX_BPM),
        confidence: conf,
        octave_corrected,
    })
}

/// Evaluate a candidate BPM, refine its period via least-squares fit on the
/// explained beat indices, and return the refined score.
fn evaluate_and_refine(onsets: &VecDeque<Onset>, init_bpm: f64) -> CandidateEval {
    let init_period = 60.0 / init_bpm;
    let init_phi = circular_mean_phase(onsets, init_period);
    let tol = phase_tolerance_cycles(init_period);

    // OLS fit of t_i = a + P * k_i across all onsets explained by the initial grid.
    let mut count = 0_usize;
    let mut sum_k = 0.0_f64;
    let mut sum_t = 0.0_f64;
    let mut sum_kk = 0.0_f64;
    let mut sum_kt = 0.0_f64;

    for o in onsets {
        let rel = (o.at - init_phi) / init_period;
        let k = rel.round();
        if (rel - k).abs() <= tol {
            count += 1;
            sum_k += k;
            sum_t += o.at;
            sum_kk += k * k;
            sum_kt += k * o.at;
        }
    }

    let mut bpm = init_bpm;
    if count >= 3 {
        let nf = count as f64;
        let mean_k = sum_k / nf;
        let mean_t = sum_t / nf;
        let var_k = sum_kk / nf - mean_k * mean_k;
        if var_k > 1e-6 {
            let cov_kt = sum_kt / nf - mean_k * mean_t;
            let refined_period = cov_kt / var_k;
            if refined_period > 0.0 {
                let refined_bpm = 60.0 / refined_period;
                if (MIN_BPM..=MAX_BPM).contains(&refined_bpm)
                    && (refined_bpm - init_bpm).abs() / init_bpm <= 0.05
                {
                    bpm = refined_bpm;
                }
            }
        }
    }

    score_at_bpm(onsets, bpm)
}

fn score_at_bpm(onsets: &VecDeque<Onset>, bpm: f64) -> CandidateEval {
    let period = 60.0 / bpm;
    let phi = circular_mean_phase(onsets, period);
    let tol = phase_tolerance_cycles(period);

    // Graded phase alignment: 1.0 for dead-on, tapering linearly to 0.0 at tol.
    let mut explained = 0.0_f64;
    for o in onsets {
        let cyc = ((o.at - phi) / period).rem_euclid(1.0);
        let dist = cyc.min(1.0 - cyc);
        if dist <= tol {
            explained += 1.0 - (dist / tol);
        }
    }
    let grid_score = explained / (onsets.len() as f64);

    // Direct consecutive IOI support prevents 2x/3x/4x sub-harmonics from
    // outranking the fundamental during primary candidate selection.
    let mut ioi_support = 0.0_f64;
    let pairs = onsets.len().saturating_sub(1);
    if pairs > 0 {
        for i in 0..pairs {
            let dt = onsets[i + 1].at - onsets[i].at;
            let ratio = dt / period;
            let mult = ratio.round();
            if mult >= 1.0 && (ratio - mult).abs() <= tol * mult.min(2.0) {
                let mult_weight = match mult as u32 {
                    1 => 1.0,
                    2 => 0.7,
                    3 | 4 => 0.3,
                    _ => 0.1,
                };
                ioi_support += mult_weight;
            }
        }
        ioi_support /= pairs as f64;
    }

    let rank_score = grid_score * (0.7 + 0.3 * ioi_support);
    CandidateEval {
        bpm,
        grid_score,
        rank_score,
    }
}

fn circular_mean_phase(onsets: &VecDeque<Onset>, period: f64) -> Seconds {
    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    for o in onsets {
        let angle = TAU * (o.at / period);
        let w = f64::from(o.strength).max(0.1);
        sum_sin += w * angle.sin();
        sum_cos += w * angle.cos();
    }
    (sum_sin.atan2(sum_cos) / TAU).rem_euclid(1.0) * period
}

/// Phase matching tolerance in cycles: at most ±10% of a beat and ±45 ms.
fn phase_tolerance_cycles(period: Seconds) -> f64 {
    0.10_f64.min(0.045 / period)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_with_onset(at: Seconds, lane: u8, strength: f32) -> AnalysisFrame {
        AnalysisFrame {
            at,
            bands: [0.0; 3],
            rms: 0.0,
            flux: 0.0,
            onsets: vec![Onset { at, lane, strength }],
        }
    }

    #[test]
    fn locks_onto_steady_120_bpm_kicks() {
        let mut tracker = OnsetTempoTracker::new();
        for i in 0..20 {
            tracker.push(&frame_with_onset(0.5 + i as f64 * 0.5, 0, 0.9));
        }
        let est = tracker.estimate().expect("expected confident estimate");
        assert!((est.bpm - 120.0).abs() < 0.5, "got {}", est.bpm);
        assert!(!est.octave_corrected);
        assert!(est.confidence.meets(MIN_CONFIDENCE));
    }

    #[test]
    fn folds_60_bpm_kicks_into_heartland_with_octave_flag() {
        let mut tracker = OnsetTempoTracker::new();
        for i in 0..12 {
            tracker.push(&frame_with_onset(0.5 + i as f64 * 1.0, 0, 0.9));
        }
        let est = tracker.estimate().expect("expected confident estimate");
        assert!((est.bpm - 120.0).abs() < 0.5, "got {}", est.bpm);
        assert!(est.octave_corrected);
    }

    #[test]
    fn locks_onto_offbeat_free_sparse_kick_pattern() {
        // Kicks on beats 1, 2, 4 of a 128 BPM bar (missing beat 3).
        let beat = 60.0 / 128.0;
        let mut tracker = OnsetTempoTracker::new();
        for bar in 0..6 {
            for &b in &[0_u32, 1, 3] {
                let t = 0.5 + (bar * 4 + b) as f64 * beat;
                tracker.push(&frame_with_onset(t, 0, 0.9));
            }
        }
        let est = tracker.estimate().expect("expected confident estimate");
        assert!((est.bpm - 128.0).abs() < 1.0, "got {}", est.bpm);
    }

    #[test]
    fn returns_none_on_irregular_onsets() {
        let mut tracker = OnsetTempoTracker::new();
        let times = [0.21, 0.67, 1.54, 1.91, 3.02, 3.88, 4.19, 5.47, 6.03, 7.61];
        for &t in &times {
            tracker.push(&frame_with_onset(t, 0, 0.7));
        }
        assert!(
            tracker.estimate().is_none(),
            "irregular onsets must not force a grid: {:?}",
            tracker.estimate()
        );
    }

    #[test]
    fn reset_clears_state() {
        let mut tracker = OnsetTempoTracker::new();
        for i in 0..16 {
            tracker.push(&frame_with_onset(0.5 + i as f64 * 0.5, 0, 0.9));
        }
        assert!(tracker.estimate().is_some());
        tracker.reset();
        assert!(tracker.estimate().is_none());
    }
}
