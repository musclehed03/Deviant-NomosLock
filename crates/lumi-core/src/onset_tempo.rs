//! Inter-onset-interval (IOI) histogram tempo tracker and track-level
//! [`TempoDecision`] layer.
//!
//! [`OnsetTempoTracker`] collects kick-lane (lane 0) onsets within a sliding
//! time window, builds an IOI histogram over 40–240 BPM, scores candidate tempi
//! using strength-weighted grid-position alignment, and resolves half/double
//! ambiguity using even/odd accent asymmetry and sub-beat evidence. When the
//! kick lane has too few in-range intervals (e.g. a 3/4 waltz or kickless
//! breakdown), it falls back to coalesced all-lane onsets.
//!
//! [`TempoDecision`] wraps [`OnsetTempoTracker`] to maintain a stable
//! track-level tempo: it accumulates confidence-and-duration-weighted votes,
//! applies a slower-period octave bias (1.5x vote-share bar for doubles), holds
//! the lock across breakdowns (hysteresis), and tracks smooth drift or
//! sustained mid-track tempo changes.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use crate::analyzer::{AnalysisFrame, Onset};
use crate::tempo::{TempoEstimate, TempoTracker, MIN_CONFIDENCE};
use crate::types::{Confidence, Seconds};

const MIN_BPM: f64 = 40.0;
const MAX_BPM: f64 = 240.0;

/// Heartland tempo range preferred during half/double disambiguation.
const HEARTLAND_MIN_BPM: f64 = 70.0;
/// Upper edge of the fast-tempo heartland (keeps 174 BPM DnB intact while
/// folding 180+ BPM 8th-note locks down into 90–120 BPM).
const FAST_HEARTLAND_MAX_BPM: f64 = 176.0;

/// Sliding history window (seconds) so tempo drift is tracked rather than blurred.
const WINDOW_SECONDS: Seconds = 10.0;
/// Hard cap on stored onsets to guarantee bounded memory and O(1) amortized work.
const MAX_ONSETS: usize = 128;
/// Minimum onsets required before attempting a tempo lock.
const MIN_ONSETS: usize = 4;

/// Histogram resolution (BPM per bin) spanning `MIN_BPM..=MAX_BPM`.
const HIST_STEP_BPM: f64 = 0.5;
const HIST_BINS: usize = 401; // (240 - 40) / 0.5 + 1

/// Number of phase bins per beat cycle (divisible by 2, 3, and 4 for 8ths,
/// triplet swing, and 16ths).
const PHASE_BINS: usize = 24;

/// Maximum index lag when forming inter-onset intervals (keeps work linear).
const MAX_PAIR_LAG: usize = 4;
/// Maximum number of histogram peaks scored in full.
const MAX_CANDIDATES: usize = 12;

/// Coalescing window (seconds) when merging multi-lane onsets for fallback.
/// Kept strictly at 60 ms (never widened) so real 16th-note double-kicks survive.
const ALL_LANE_MERGE_SECONDS: Seconds = 0.060;

/// Minimum primary on-beat score required before crediting a secondary
/// musical subdivision (prevents irregular noise from cherry-picking bins).
const MIN_PRIMARY_FOR_SUBBEAT: f64 = 0.30;
/// Weight given to onsets landing on the single strongest metric subdivision
/// (straight 8th, swung 8th, or 16th).
const SUBBEAT_WEIGHT: f64 = 0.55;
/// Standard metric subdivision phases within a beat:
/// straight 8th (0.50), MPC swing (0.625), triplet swing (2/3), 16ths (0.25, 0.75).
const METRIC_SUBDIVISIONS: [f64; 5] = [0.5, 0.625, 2.0 / 3.0, 0.75, 0.25];

/// Relative explained-strength threshold required for a doubled candidate to
/// compete with the raw best slow period.
const OCTAVE_EXPLAINED_RATIO: f64 = 0.85;

/// Relative margin in mean explained onset strength needed for one octave
/// candidate to beat the other before falling back to the heartland tie-break.
const MEAN_STRENGTH_MARGIN: f64 = 0.05;

/// Even/odd accent ratio across all lanes that indicates a fast candidate
/// (140–176 BPM) is actually locking onto 8th notes of half that tempo.
/// True fast drum grooves sit around 1.05–1.20; 8th-note alternating patterns
/// (e.g. harp_085, Accralate) sit at 1.55+.
const HALVE_ASYMMETRY_THRESHOLD: f64 = 1.45;

/// Tempo tracker driven by [`AnalysisFrame`] onsets (sliding-window estimate).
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
        // Primary path: kick-lane (lane 0) onsets, with all-lane onsets as
        // grid-position and strength context during half/double disambiguation.
        if let Some(est) = estimate_from_onsets(&self.kick_onsets, &self.all_onsets) {
            self.current = Some(est);
            return;
        }
        // Fallback when kicks are absent, sparse, or slower than MIN_BPM
        // (e.g. 3/4 waltz, plucked strings, or swung synth grooves): evaluate
        // coalesced all-lane onsets.
        self.current = estimate_from_onsets(&self.all_onsets, &self.all_onsets);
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
    phase: Seconds,
    grid_score: f64,
    rank_score: f64,
}

#[derive(Debug, Clone, Copy)]
struct GridProfile {
    even_strength: f64,
    odd_strength: f64,
    half_strength: f64,
    quarter_strength: f64,
}

impl GridProfile {
    fn beat_strength(self) -> f64 {
        self.even_strength + self.odd_strength
    }

    fn asymmetry(self) -> f64 {
        let hi = self.even_strength.max(self.odd_strength);
        let lo = self.even_strength.min(self.odd_strength);
        if lo > 1e-6 {
            hi / lo
        } else if hi > 0.0 {
            10.0
        } else {
            1.0
        }
    }

    fn sub_ratio(self) -> f64 {
        let beats = self.beat_strength();
        if beats > 1e-6 {
            self.half_strength / beats
        } else {
            0.0
        }
    }

    fn quarter_share_of_offbeats(self) -> f64 {
        let offbeats = self.half_strength + self.quarter_strength;
        if offbeats > 1e-6 {
            self.quarter_strength / offbeats
        } else {
            0.0
        }
    }
}

fn in_heartland(bpm: f64) -> bool {
    (HEARTLAND_MIN_BPM..=FAST_HEARTLAND_MAX_BPM).contains(&bpm)
}

fn estimate_from_onsets(
    primary: &VecDeque<Onset>,
    context: &VecDeque<Onset>,
) -> Option<TempoEstimate> {
    let n = primary.len();
    if n < MIN_ONSETS {
        return None;
    }

    // 1. Build an IOI histogram across 40..=240 BPM.
    let mut hist = [0.0_f64; HIST_BINS];
    let mut any_ioi = false;

    for i in 0..n {
        let a = primary[i];
        let max_j = (i + MAX_PAIR_LAG).min(n - 1);
        for (j, &b) in primary.iter().enumerate().take(max_j + 1).skip(i + 1) {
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
                .max(0.05)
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

    // 3. Score each candidate by strength-weighted grid-position alignment.
    let mut best: Option<CandidateEval> = None;
    for (bin, _) in peaks {
        let init_bpm = MIN_BPM + (bin as f64) * HIST_STEP_BPM;
        let eval = evaluate_and_refine(primary, init_bpm);
        match best {
            Some(cur) if eval.rank_score <= cur.rank_score => {}
            _ => best = Some(eval),
        }
    }

    let raw_winner = best?;
    let mut winner = raw_winner;
    let mut octave_corrected = false;

    // 4. Grid-position and strength-aware half/double disambiguation.
    let strength_ctx = if context.is_empty() { primary } else { context };
    let ctx_profile = grid_profile(strength_ctx, raw_winner.bpm, raw_winner.phase);
    let pri_profile = grid_profile(primary, raw_winner.bpm, raw_winner.phase);

    if raw_winner.bpm < HEARTLAND_MIN_BPM {
        // Slow candidate (< 70 BPM): check whether doubling into the heartland
        // better explains the full musical pattern (e.g. half-time bass under a
        // faster melodic pattern like handpan_100), while keeping genuinely slow
        // beats with weaker offbeat hats (drums_050 / drums_060) at their true BPM.
        let doubled = raw_winner.bpm * 2.0;
        if doubled <= MAX_BPM {
            let alt = evaluate_and_refine(primary, doubled);
            if alt.grid_score >= raw_winner.grid_score * OCTAVE_EXPLAINED_RATIO {
                let has_double_time_melody = ctx_profile.quarter_strength
                    >= 0.12 * ctx_profile.beat_strength()
                    && ctx_profile.quarter_share_of_offbeats() >= 0.30;

                if has_double_time_melody {
                    winner = alt;
                    octave_corrected = true;
                } else {
                    let cur_mean =
                        mean_explained_strength(strength_ctx, raw_winner.bpm, raw_winner.phase);
                    let alt_mean = mean_explained_strength(strength_ctx, alt.bpm, alt.phase);

                    let alt_wins_on_strength = alt_mean > cur_mean * (1.0 + MEAN_STRENGTH_MARGIN);
                    let cur_wins_on_strength = cur_mean > alt_mean * (1.0 + MEAN_STRENGTH_MARGIN);

                    let fold = if alt_wins_on_strength {
                        true
                    } else if cur_wins_on_strength {
                        false
                    } else {
                        !in_heartland(raw_winner.bpm) && in_heartland(alt.bpm)
                    };

                    if fold {
                        winner = alt;
                        octave_corrected = true;
                    }
                }
            }
        }
    } else if raw_winner.bpm >= 2.0 * HEARTLAND_MIN_BPM {
        // Fast candidate (>= 140 BPM, so half >= 70 BPM): check whether the
        // tracker locked onto 8th-note subdivisions of the true beat.
        // Under the halved grid, even/odd positions become beat + 8th-note
        // offbeat, so the verified periodicity score is preserved.
        let sub_ratio = ctx_profile.sub_ratio();
        let all_asym = ctx_profile.asymmetry();
        let pri_asym = pri_profile.asymmetry();

        let above_fast_heartland = raw_winner.bpm > FAST_HEARTLAND_MAX_BPM
            && (raw_winner.bpm > 190.0
                || !(sub_ratio >= 0.48 && all_asym < 1.35 && pri_asym < 1.35));
        let strong_accent_alternation = all_asym >= HALVE_ASYMMETRY_THRESHOLD && sub_ratio < 0.40;

        if above_fast_heartland || strong_accent_alternation {
            winner = CandidateEval {
                bpm: raw_winner.bpm * 0.5,
                phase: raw_winner.phase,
                grid_score: raw_winner.grid_score,
                rank_score: raw_winner.rank_score,
            };
            octave_corrected = true;
        }
    }

    // 5. Confidence from the winning candidate's share of explained onset strength,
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
    let init_phi = find_best_phase(onsets, init_period);
    let tol = phase_tolerance_cycles(init_period);

    // OLS fit of t_i = a + P * k_i across onsets aligned to the primary beat phase.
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
    let phi = find_best_phase(onsets, period);
    let tol = phase_tolerance_cycles(period);
    let sub_tol = tol * 0.70;

    // Strength-weighted on-beat alignment plus optional credit for the single
    // strongest metric subdivision (handles swung 8ths and syncopated kicks
    // without letting irregular noise collect free score).
    let mut total_strength = 0.0_f64;
    let mut on_beat_strength = 0.0_f64;
    let mut sub_strengths = [0.0_f64; METRIC_SUBDIVISIONS.len()];

    for o in onsets {
        let w = f64::from(o.strength).max(0.05);
        total_strength += w;
        let cyc = ((o.at - phi) / period).rem_euclid(1.0);
        let d_on = cyc.min(1.0 - cyc);
        if d_on <= tol {
            on_beat_strength += w * (1.0 - (d_on / tol));
        } else {
            for (idx, &sub_off) in METRIC_SUBDIVISIONS.iter().enumerate() {
                let diff = (cyc - sub_off).abs();
                let d_sub = diff.min(1.0 - diff);
                if d_sub <= sub_tol {
                    sub_strengths[idx] += w * (1.0 - (d_sub / sub_tol));
                }
            }
        }
    }

    let on_beat_score = if total_strength > 0.0 {
        on_beat_strength / total_strength
    } else {
        0.0
    };

    let best_sub_score = if total_strength > 0.0 && on_beat_score >= MIN_PRIMARY_FOR_SUBBEAT {
        sub_strengths.iter().copied().fold(0.0_f64, f64::max) / total_strength
    } else {
        0.0
    };

    let grid_score = (on_beat_score + SUBBEAT_WEIGHT * best_sub_score).min(1.0);

    // Direct IOI support (strength-weighted, checking lags 1..=2 so swung 8th
    // patterns where beat-to-beat sits at lag 2 still score cleanly while
    // preventing 2x/3x/4x sub-harmonics from outranking the fundamental).
    let mut ioi_support = 0.0_f64;
    let mut ioi_weight_sum = 0.0_f64;
    let pairs = onsets.len().saturating_sub(1);
    if pairs > 0 {
        for i in 0..pairs {
            let a = onsets[i];
            let b = onsets[i + 1];
            let pair_w = (f64::from(a.strength) * f64::from(b.strength))
                .sqrt()
                .max(0.05);
            ioi_weight_sum += pair_w;

            let dt = b.at - a.at;
            let ratio = dt / period;
            let mult = ratio.round();
            if mult >= 1.0 && (ratio - mult).abs() <= tol * mult.min(2.0) {
                let mult_weight = match mult as u32 {
                    1 => 1.0,
                    2 => 0.7,
                    3 | 4 => 0.3,
                    _ => 0.1,
                };
                ioi_support += pair_w * mult_weight;
            }
        }
        if ioi_weight_sum > 0.0 {
            ioi_support /= ioi_weight_sum;
        }
    }

    let rank_score = grid_score * (0.7 + 0.3 * ioi_support);
    CandidateEval {
        bpm,
        phase: phi,
        grid_score,
        rank_score,
    }
}

/// Find the beat phase `phi` in `[0, period)` that maximizes on-beat onset
/// strength. Uses a 24-bin phase histogram so equal-strength 8th-note or
/// triplet-swing patterns never cancel out the way a raw 1st-harmonic circular
/// mean does, then refines `phi` via local circular mean of the winning cluster.
fn find_best_phase(onsets: &VecDeque<Onset>, period: f64) -> Seconds {
    let mut bins = [0.0_f64; PHASE_BINS];
    for o in onsets {
        let cyc = (o.at / period).rem_euclid(1.0);
        let pos = cyc * (PHASE_BINS as f64);
        let center = (pos.round() as usize) % PHASE_BINS;
        let w = f64::from(o.strength).max(0.05);
        bins[center] += w;
        bins[(center + 1) % PHASE_BINS] += 0.5 * w;
        bins[(center + PHASE_BINS - 1) % PHASE_BINS] += 0.5 * w;
    }

    let mut best_bin = 0_usize;
    let mut best_val = -1.0_f64;
    for (idx, &val) in bins.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_bin = idx;
        }
    }

    let coarse_cyc = (best_bin as f64) / (PHASE_BINS as f64);
    let tol = phase_tolerance_cycles(period).max(1.0 / (PHASE_BINS as f64));

    // Refine using circular mean of only the onsets near the winning phase bin.
    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    let mut matched = false;
    for o in onsets {
        let cyc = (o.at / period).rem_euclid(1.0);
        let diff = (cyc - coarse_cyc).abs();
        let dist = diff.min(1.0 - diff);
        if dist <= tol {
            let angle = TAU * cyc;
            let w = f64::from(o.strength).max(0.05);
            sum_sin += w * angle.sin();
            sum_cos += w * angle.cos();
            matched = true;
        }
    }

    if matched && (sum_sin.abs() > 1e-9 || sum_cos.abs() > 1e-9) {
        (sum_sin.atan2(sum_cos) / TAU).rem_euclid(1.0) * period
    } else {
        coarse_cyc * period
    }
}

/// Measure on-beat (even vs odd), half-beat (0.5), and quarter-beat (0.25/0.75)
/// onset strength distribution relative to `(bpm, phase)`.
fn grid_profile(onsets: &VecDeque<Onset>, bpm: f64, phase: Seconds) -> GridProfile {
    let period = 60.0 / bpm;
    let tol = 0.12_f64.min(0.045 / period);
    let mut profile = GridProfile {
        even_strength: 0.0,
        odd_strength: 0.0,
        half_strength: 0.0,
        quarter_strength: 0.0,
    };

    for o in onsets {
        let w = f64::from(o.strength).max(0.05);
        let rel = (o.at - phase) / period;
        let k = rel.round();
        let d_beat = (rel - k).abs();
        if d_beat <= tol {
            if (k as i64).rem_euclid(2) == 0 {
                profile.even_strength += w;
            } else {
                profile.odd_strength += w;
            }
            continue;
        }
        let cyc = rel.rem_euclid(1.0);
        if (cyc - 0.5).abs() <= tol {
            profile.half_strength += w;
        } else if (cyc - 0.25).abs() <= tol || (cyc - 0.75).abs() <= tol {
            profile.quarter_strength += w;
        }
    }

    profile
}

/// Mean onset strength among all onsets in `onsets` explained by `(bpm, phase)`.
fn mean_explained_strength(onsets: &VecDeque<Onset>, bpm: f64, phase: Seconds) -> f64 {
    let period = 60.0 / bpm;
    let tol = phase_tolerance_cycles(period);
    let mut sum = 0.0_f64;
    let mut count = 0_usize;

    for o in onsets {
        let cyc = ((o.at - phase) / period).rem_euclid(1.0);
        let dist = cyc.min(1.0 - cyc);
        if dist <= tol {
            sum += f64::from(o.strength).max(0.05);
            count += 1;
        }
    }

    if count > 0 {
        sum / (count as f64)
    } else {
        0.0
    }
}

/// Phase matching tolerance in cycles: at most ±10% of a beat and ±45 ms.
fn phase_tolerance_cycles(period: Seconds) -> f64 {
    0.10_f64.min(0.045 / period)
}

// ---------------------------------------------------------------------------
// Track-level TempoDecision layer
// ---------------------------------------------------------------------------

/// Default frame step (seconds) used for the very first frame before a delta
/// can be measured.
const DEFAULT_FRAME_DT: Seconds = 1024.0 / 44100.0;
/// Cap per-frame elapsed time so pauses/seeks cannot inject giant vote spikes.
const MAX_FRAME_DT: Seconds = 0.25;

/// Minimum confidence-weighted persistence (confidence * seconds) required
/// before emitting the first track-level lock. Filters out sub-second jitter
/// while staying responsive (~0.7–1.0 s of solid lock).
const MIN_INITIAL_LOCK_VOTE: f64 = 0.65;

/// Cluster half-width (BPM) when aggregating votes around a candidate tempo.
const VOTE_CLUSTER_RADIUS_BPM: f64 = 2.5;

/// A faster octave (2x) must hold at least this multiple of the slower
/// period's track-level vote share to beat it.
const OCTAVE_DOUBLE_CLEAR_FACTOR: f64 = 1.5;

/// Fractional BPM tolerance within which live window estimates are treated as
/// confirming or smoothly drifting the established track tempo.
const DRIFT_TRACK_TOLERANCE: f64 = 0.06;

/// Smoothing time constant (seconds) for tracking continuous drift within the
/// locked cluster.
const DRIFT_EMA_TAU_SECONDS: Seconds = 1.5;

/// Minimum sustained duration (seconds) of a contradictory tempo before
/// overthrowing an established track lock.
const TEMPO_CHANGE_MIN_SECONDS: Seconds = 4.0;
/// Minimum accumulated confidence-seconds for a contradictory tempo switch.
const TEMPO_CHANGE_MIN_VOTE: f64 = 2.7;
/// Sustained duration (seconds) needed to fold down to a slower octave once
/// track-level votes no longer favor the faster octave by 1.5x.
const OCTAVE_HALVE_MIN_SECONDS: Seconds = 2.5;

#[derive(Debug, Clone, Copy)]
struct ChallengerState {
    bpm: f64,
    duration: Seconds,
    vote: f64,
    octave_corrected: bool,
}

/// Track-level tempo decision layer wrapping [`OnsetTempoTracker`].
///
/// Accumulates confidence-and-duration-weighted votes across the track,
/// resolves half/double octave ties in favor of the slower period unless the
/// double holds at least 1.5x the vote share, holds the established tempo
/// across dropouts/breakdowns (hysteresis), and tracks both smooth tempo drift
/// and sustained real tempo changes.
#[derive(Debug, Clone)]
pub struct TempoDecision {
    tracker: OnsetTempoTracker,
    last_frame_at: Option<Seconds>,
    votes: [f64; HIST_BINS],
    locked: Option<TempoEstimate>,
    challenger: Option<ChallengerState>,
}

impl TempoDecision {
    /// Create a fresh track-level decision layer with no lock.
    pub fn new() -> Self {
        Self {
            tracker: OnsetTempoTracker::new(),
            last_frame_at: None,
            votes: [0.0; HIST_BINS],
            locked: None,
            challenger: None,
        }
    }

    /// Current stable track tempo, or `None` before any confident lock has
    /// been established.
    pub fn current(&self) -> Option<TempoEstimate> {
        self.locked
    }

    /// Raw estimate from the underlying sliding-window tracker.
    pub fn window_estimate(&self) -> Option<TempoEstimate> {
        self.tracker.estimate()
    }

    /// Feed one analysis frame into the window tracker and update the
    /// track-level decision.
    pub fn push(&mut self, frame: &AnalysisFrame) {
        let dt = match self.last_frame_at {
            Some(prev) if frame.at > prev => (frame.at - prev).min(MAX_FRAME_DT),
            Some(_) => DEFAULT_FRAME_DT,
            None => DEFAULT_FRAME_DT,
        };
        if self.last_frame_at.is_none_or(|prev| frame.at >= prev) {
            self.last_frame_at = Some(frame.at);
        }

        self.tracker.push(frame);

        let Some(est) = self.tracker.estimate() else {
            // Breakdown / dropout hysteresis: hold the established track tempo
            // and gently decay any uncommitted challenger.
            if let Some(ch) = self.challenger.as_mut() {
                let decay = (-dt / 2.0).exp();
                ch.duration *= decay;
                ch.vote *= decay;
                if ch.duration < 0.05 {
                    self.challenger = None;
                }
            }
            return;
        };

        let vote_weight = f64::from(est.confidence.score()) * dt;
        self.deposit_vote(est.bpm, vote_weight);

        match self.locked {
            None => self.try_initial_lock(est),
            Some(cur) => self.update_locked(cur, est, dt, vote_weight),
        }
    }

    /// Reset all window and track-level state (new track).
    pub fn reset(&mut self) {
        self.tracker.reset();
        self.last_frame_at = None;
        self.votes = [0.0; HIST_BINS];
        self.locked = None;
        self.challenger = None;
    }

    fn deposit_vote(&mut self, bpm: f64, weight: f64) {
        let center = (bpm.clamp(MIN_BPM, MAX_BPM) - MIN_BPM) / HIST_STEP_BPM;
        let base = center.round() as isize;
        for offset in -2_isize..=2_isize {
            let idx = base + offset;
            if (0..HIST_BINS as isize).contains(&idx) {
                let dist = (center - idx as f64).abs();
                let kernel = (1.0 - dist / 2.5).max(0.0);
                self.votes[idx as usize] += weight * kernel;
            }
        }
    }

    /// Return `(total_vote, weighted_mean_bpm)` for all bins within
    /// `±VOTE_CLUSTER_RADIUS_BPM` of `center_bpm`.
    fn cluster_vote(&self, center_bpm: f64) -> (f64, f64) {
        if !(MIN_BPM..=MAX_BPM).contains(&center_bpm) {
            return (0.0, center_bpm);
        }
        let lo = ((center_bpm - VOTE_CLUSTER_RADIUS_BPM - MIN_BPM) / HIST_STEP_BPM)
            .floor()
            .max(0.0) as usize;
        let hi = ((center_bpm + VOTE_CLUSTER_RADIUS_BPM - MIN_BPM) / HIST_STEP_BPM)
            .ceil()
            .min((HIST_BINS - 1) as f64) as usize;

        let mut sum_w = 0.0_f64;
        let mut sum_wb = 0.0_f64;
        for (idx, &w) in self.votes[lo..=hi].iter().enumerate() {
            if w > 0.0 {
                let b = MIN_BPM + ((lo + idx) as f64) * HIST_STEP_BPM;
                sum_w += w;
                sum_wb += w * b;
            }
        }
        let mean_bpm = if sum_w > 0.0 {
            sum_wb / sum_w
        } else {
            center_bpm
        };
        (sum_w, mean_bpm)
    }

    /// Pick the leading track-level candidate from the vote histogram, applying
    /// the slower-period octave bias (a double must hold at least 1.5x the vote
    /// share of its half to win).
    fn leading_vote_candidate(&self) -> Option<(f64, f64, bool)> {
        let mut best_bin = 0_usize;
        let mut best_val = 0.0_f64;
        for (idx, &v) in self.votes.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_bin = idx;
            }
        }
        if best_val <= 0.0 {
            return None;
        }
        let peak_bpm = MIN_BPM + (best_bin as f64) * HIST_STEP_BPM;
        let (peak_vote, mean_bpm) = self.cluster_vote(peak_bpm);

        // Slower-period octave bias: when half-tempo also accumulated votes and
        // the double is not at least 1.5x stronger, prefer the slower period.
        let half_bpm = mean_bpm * 0.5;
        if half_bpm >= MIN_BPM {
            let (half_vote, half_mean) = self.cluster_vote(half_bpm);
            if half_vote > 0.0 && peak_vote < OCTAVE_DOUBLE_CLEAR_FACTOR * half_vote {
                return Some((half_mean, half_vote, true));
            }
        }

        Some((mean_bpm, peak_vote, false))
    }

    fn try_initial_lock(&mut self, est: TempoEstimate) {
        let Some((cand_bpm, cand_vote, bias_folded)) = self.leading_vote_candidate() else {
            return;
        };
        if cand_vote >= MIN_INITIAL_LOCK_VOTE {
            self.locked = Some(TempoEstimate {
                bpm: cand_bpm.clamp(MIN_BPM, MAX_BPM),
                confidence: est.confidence,
                octave_corrected: est.octave_corrected || bias_folded,
            });
            self.challenger = None;
        }
    }

    fn update_locked(
        &mut self,
        cur: TempoEstimate,
        est: TempoEstimate,
        dt: Seconds,
        vote_weight: f64,
    ) {
        let rel_diff = (est.bpm - cur.bpm).abs() / cur.bpm.max(1.0);

        if rel_diff <= DRIFT_TRACK_TOLERANCE {
            // Confirming / smoothly drifting around the established track tempo.
            self.challenger = None;
            let alpha = (1.0 - (-dt / DRIFT_EMA_TAU_SECONDS).exp()).clamp(0.01, 1.0);
            let next_bpm = (cur.bpm + alpha * (est.bpm - cur.bpm)).clamp(MIN_BPM, MAX_BPM);
            let next_conf = cur.confidence.score()
                + (alpha as f32) * (est.confidence.score() - cur.confidence.score());
            self.locked = Some(TempoEstimate {
                bpm: next_bpm,
                confidence: Confidence::new(next_conf.max(MIN_CONFIDENCE)),
                octave_corrected: est.octave_corrected,
            });
            return;
        }

        // Contradictory estimate: accumulate into challenger.
        let ch = match self.challenger {
            Some(mut prev) if (est.bpm - prev.bpm).abs() / prev.bpm.max(1.0) <= 0.05 => {
                let new_vote = prev.vote + vote_weight;
                prev.bpm = (prev.bpm * prev.vote + est.bpm * vote_weight) / new_vote.max(1e-9);
                prev.duration += dt;
                prev.vote = new_vote;
                prev.octave_corrected = est.octave_corrected;
                prev
            }
            _ => ChallengerState {
                bpm: est.bpm,
                duration: dt,
                vote: vote_weight,
                octave_corrected: est.octave_corrected,
            },
        };
        self.challenger = Some(ch);

        // Octave relation checks against the established lock.
        let is_double_of_locked = (ch.bpm - cur.bpm * 2.0).abs() / (cur.bpm * 2.0) <= 0.05;
        let is_half_of_locked = (ch.bpm - cur.bpm * 0.5).abs() / (cur.bpm * 0.5) <= 0.05;

        if is_double_of_locked {
            // Slower-period bias: only move UP to 2x if the double is clearly
            // stronger (>= 1.5x track vote share) AND sustained.
            let (slow_vote, _) = self.cluster_vote(cur.bpm);
            let (fast_vote, fast_mean) = self.cluster_vote(ch.bpm);
            if fast_vote >= OCTAVE_DOUBLE_CLEAR_FACTOR * slow_vote
                && ch.duration >= TEMPO_CHANGE_MIN_SECONDS
                && ch.vote >= TEMPO_CHANGE_MIN_VOTE
            {
                let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
                self.locked = Some(TempoEstimate {
                    bpm: fast_mean.clamp(MIN_BPM, MAX_BPM),
                    confidence: Confidence::new(mean_conf.max(MIN_CONFIDENCE)),
                    octave_corrected: ch.octave_corrected,
                });
                self.challenger = None;
            }
            return;
        }

        if is_half_of_locked {
            // Slower-period bias: fold DOWN to half once the fast lock no longer
            // holds a 1.5x vote advantage and the slower read is sustained.
            let (fast_vote, _) = self.cluster_vote(cur.bpm);
            let (slow_vote, slow_mean) = self.cluster_vote(ch.bpm);
            if fast_vote < OCTAVE_DOUBLE_CLEAR_FACTOR * slow_vote
                && ch.duration >= OCTAVE_HALVE_MIN_SECONDS
            {
                let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
                self.locked = Some(TempoEstimate {
                    bpm: slow_mean.clamp(MIN_BPM, MAX_BPM),
                    confidence: Confidence::new(mean_conf.max(MIN_CONFIDENCE)),
                    octave_corrected: true,
                });
                self.challenger = None;
            }
            return;
        }

        // Genuine mid-track tempo change (non-octave): switch once sustained.
        let sustained_high_conf =
            ch.duration >= TEMPO_CHANGE_MIN_SECONDS && ch.vote >= TEMPO_CHANGE_MIN_VOTE;
        let sustained_long = ch.duration >= TEMPO_CHANGE_MIN_SECONDS * 1.5;

        if sustained_high_conf || sustained_long {
            // Decay stale section votes so the new tempo becomes the baseline.
            for v in &mut self.votes {
                *v *= 0.25;
            }
            self.deposit_vote(ch.bpm, ch.vote);
            let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
            self.locked = Some(TempoEstimate {
                bpm: ch.bpm.clamp(MIN_BPM, MAX_BPM),
                confidence: Confidence::new(mean_conf.max(MIN_CONFIDENCE)),
                octave_corrected: ch.octave_corrected,
            });
            self.challenger = None;
        }
    }
}

impl Default for TempoDecision {
    fn default() -> Self {
        Self::new()
    }
}

impl TempoTracker for TempoDecision {
    fn push(&mut self, frame: &AnalysisFrame) {
        TempoDecision::push(self, frame);
    }

    fn estimate(&self) -> Option<TempoEstimate> {
        self.current()
    }

    fn reset(&mut self) {
        TempoDecision::reset(self);
    }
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

    fn empty_frame(at: Seconds) -> AnalysisFrame {
        AnalysisFrame {
            at,
            bands: [0.0; 3],
            rms: 0.0,
            flux: 0.0,
            onsets: Vec::new(),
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
        // Uniform-strength kicks with no weaker offbeats: mean strength ties,
        // so the heartland tie-break folds 60 -> 120 with octave_corrected = true.
        let mut tracker = OnsetTempoTracker::new();
        for i in 0..12 {
            tracker.push(&frame_with_onset(0.5 + i as f64 * 1.0, 0, 0.9));
        }
        let est = tracker.estimate().expect("expected confident estimate");
        assert!((est.bpm - 120.0).abs() < 0.5, "got {}", est.bpm);
        assert!(est.octave_corrected);
    }

    #[test]
    fn slow_drums_with_weaker_offbeats_stay_at_true_slow_bpm() {
        for &bpm in &[50.0_f64, 60.0_f64] {
            let beat = 60.0 / bpm;
            let mut tracker = OnsetTempoTracker::new();
            for i in 0..12 {
                let t = 0.5 + i as f64 * beat;
                // Strong kick on the beat, weaker hat on the offbeat.
                tracker.push(&frame_with_onset(t, 0, 0.80));
                tracker.push(&frame_with_onset(t + beat * 0.5, 2, 0.35));
            }
            let est = tracker.estimate().expect("expected confident estimate");
            assert!(
                (est.bpm - bpm).abs() < 0.5,
                "expected {bpm} BPM, got {:.2} (octave_corrected={})",
                est.bpm,
                est.octave_corrected
            );
            assert!(!est.octave_corrected);
        }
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

    #[test]
    fn decision_holds_lock_through_breakdown_and_follows_tempo_change() {
        let mut decision = TempoDecision::new();
        let dt = 0.025;
        let mut t = 0.0;

        // 1. Before any beats, decision must be None.
        for _ in 0..20 {
            decision.push(&empty_frame(t));
            t += dt;
        }
        assert!(decision.current().is_none());

        // 2. Drive steady 120 BPM kicks for 12 seconds.
        let mut next_beat = t + 0.5;
        while t < 12.5 {
            if t >= next_beat {
                decision.push(&frame_with_onset(t, 0, 0.85));
                next_beat += 0.5;
            } else {
                decision.push(&empty_frame(t));
            }
            t += dt;
        }
        let locked = decision.current().expect("should lock at 120 BPM");
        assert!((locked.bpm - 120.0).abs() < 1.0, "got {:.2}", locked.bpm);

        // 3. 15-second silent breakdown: window tracker drops to None, decision holds 120.
        let breakdown_end = t + 15.0;
        while t < breakdown_end {
            decision.push(&empty_frame(t));
            t += dt;
        }
        assert!(decision.window_estimate().is_none());
        let held = decision
            .current()
            .expect("should hold lock across breakdown");
        assert!((held.bpm - 120.0).abs() < 1.0, "got {:.2}", held.bpm);

        // 4. Sustained tempo change to 144 BPM for 12 seconds: decision must follow.
        let mut next_fast = t + 0.2;
        let change_end = t + 12.0;
        while t < change_end {
            if t >= next_fast {
                decision.push(&frame_with_onset(t, 0, 0.85));
                next_fast += 60.0 / 144.0;
            } else {
                decision.push(&empty_frame(t));
            }
            t += dt;
        }
        let moved = decision.current().expect("should move to 144 BPM");
        assert!((moved.bpm - 144.0).abs() < 2.0, "got {:.2}", moved.bpm);
    }

    #[test]
    fn decision_slower_period_bias_requires_1_5x_for_double() {
        let mut decision = TempoDecision::new();
        // Seed 10 seconds of vote at 90 BPM and 12 seconds at 180 BPM (1.2x < 1.5x).
        decision.deposit_vote(90.0, 10.0);
        decision.deposit_vote(180.0, 12.0);
        let (winner, _, folded) = decision.leading_vote_candidate().unwrap();
        assert!((winner - 90.0).abs() < 1.0, "expected 90, got {winner:.2}");
        assert!(folded);

        // Once 180 BPM reaches 1.6x of 90 BPM (>= 1.5x), the double wins.
        decision.deposit_vote(180.0, 4.0);
        let (winner2, _, folded2) = decision.leading_vote_candidate().unwrap();
        assert!(
            (winner2 - 180.0).abs() < 1.0,
            "expected 180, got {winner2:.2}"
        );
        assert!(!folded2);
    }
}
