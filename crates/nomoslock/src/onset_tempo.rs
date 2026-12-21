//! Inter-onset-interval (IOI) histogram tempo tracker, dynamic-programming
//! (Viterbi) beat tracker, and track-level [`TempoDecision`] layer.
//!
//! [`OnsetTempoTracker`] collects kick-lane (lane 0) onsets within a sliding
//! time window, builds an IOI histogram over 40–240 BPM, scores candidate tempi
//! using strength-weighted grid-position alignment, and resolves half/double
//! ambiguity using even/odd accent asymmetry and sub-beat evidence. When the
//! kick lane has too few in-range intervals (e.g. a 3/4 waltz or kickless
//! breakdown), it falls back to coalesced all-lane onsets.
//!
//! [`DpBeatTracker`] provides a second, global-path estimation route over a
//! bounded trailing window (`DP_WINDOW_SECONDS = 16.0 s`) of the existing onset
//! record (kick/snare/hat lanes + spectral-flux lane). Its Viterbi search over
//! beat positions spans 40–240 BPM, rewarding onset strength at chosen beats
//! while penalizing unexplained strong interior onsets and beat-to-beat period
//! jumps (permitting smooth tempo drift).
//!
//! [`TempoDecision`] wraps both [`OnsetTempoTracker`] and [`DpBeatTracker`] to
//! maintain a stable track-level tempo: either path proposes into the same
//! confidence-and-duration-weighted vote histogram, slower-period octave bias,
//! track-level accent-grid level arbitration, and breakdown hysteresis, while
//! non-metrical disagreement between the two estimators lowers confidence.

use std::collections::VecDeque;
use std::f64::consts::TAU;

use crate::analyzer::{AnalysisFrame, Onset};
use crate::tempo::{TempoEstimate, TempoTracker, MIN_CONFIDENCE};
use crate::types::{Confidence, Meter, Seconds};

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

/// Minimum triplet subdivision strength (`1/3` and `2/3` of the slow period)
/// relative to beat strength indicating a `< HEARTLAND_MIN_BPM` candidate is a
/// 3-beat compound/triplet bar (e.g. a 60 BPM bar in a 180/120 triplet march)
/// rather than a true slow 4/4 beat (e.g. `drums_050` / `drums_060`).
const TRIPLET_SUB_RATIO_MIN: f64 = 0.20;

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
    triplet_strength: f64,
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

    /// True when substantial onset strength lands on the `1/3` and `2/3`
    /// triplet subdivisions of this period and outweighs the straight `1/2`
    /// offbeat (distinguishing compound/triple bars from slow 4/4 grooves).
    fn has_triplet_pulse(self) -> bool {
        let beats = self.beat_strength();
        beats > 1e-6
            && self.triplet_strength >= TRIPLET_SUB_RATIO_MIN * beats
            && self.triplet_strength > self.half_strength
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
                // A <70 BPM pulse with strong 1/3 and 2/3 triplet subdivisions
                // (e.g. a 1.0 s 3/4 bar at 60 BPM in a 180/120 triplet march)
                // is a bar-level sub-harmonic, not a slow 4/4 beat; lift it
                // into the heartland (~120 BPM triplet-eighth grouping) while
                // keeping straight slow 4/4 grooves (drums_050/060) untouched.
                let has_triplet_bar = ctx_profile.has_triplet_pulse();

                if has_double_time_melody || has_triplet_bar {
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

/// Measure on-beat (even vs odd), half-beat (0.5), quarter-beat (0.25/0.75),
/// and triplet (1/3, 2/3) onset strength distribution relative to `(bpm, phase)`.
fn grid_profile(onsets: &VecDeque<Onset>, bpm: f64, phase: Seconds) -> GridProfile {
    let period = 60.0 / bpm;
    let tol = 0.12_f64.min(0.045 / period);
    let mut profile = GridProfile {
        even_strength: 0.0,
        odd_strength: 0.0,
        half_strength: 0.0,
        quarter_strength: 0.0,
        triplet_strength: 0.0,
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
        } else if (cyc - (1.0 / 3.0)).abs() <= tol || (cyc - (2.0 / 3.0)).abs() <= tol {
            profile.triplet_strength += w;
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
// Dynamic-programming (Viterbi) global-path beat tracker
// ---------------------------------------------------------------------------

/// Bounded trailing window length (seconds) over which [`DpBeatTracker`]
/// searches for a globally consistent beat path.
pub const DP_WINDOW_SECONDS: Seconds = 16.0;

/// Minimum elapsed span (seconds) before [`DpBeatTracker`] begins proposing
/// beat-path estimates. Keeps early-lock latency governed by the fast sliding
/// window tracker while requiring multi-bar evidence for the global path.
const DP_MIN_SPAN_SECONDS: Seconds = 6.5;

/// Cadence (seconds) between bounded trailing-window DP solves.
const DP_REFRESH_INTERVAL: Seconds = 1.0;

/// Maximum trailing silence (seconds) allowed before clearing the DP proposal
/// so silent breakdowns cannot mint stale votes from prior audio.
const DP_SILENCE_TIMEOUT: Seconds = 3.0;

/// Internal uniform envelope frame rate (Hz, 20 ms step) used by the Viterbi
/// DP grid so behavior is invariant to audio sample rate and hop size.
const DP_GRID_HZ: f64 = 50.0;
const DP_GRID_DT: Seconds = 1.0 / DP_GRID_HZ;

/// Lag bounds (frames at `DP_GRID_HZ`) spanning `40..=240 BPM`.
const DP_MIN_LAG: usize = 12; // 250 BPM upper guard
const DP_MAX_LAG: usize = 75; // 40 BPM lower bound
const DP_LN_TABLE_LEN: usize = 160;

/// Bounded history caps for O(1) memory footprint inside [`DpBeatTracker`].
const DP_MAX_STORED_ONSETS: usize = 512;
const DP_MAX_STORED_FLUX: usize = 2048;

/// Minimum discrete coalesced onset count and onset rate (onsets/s) required
/// before blending continuous `frame.flux` into the DP onset envelope. Excludes
/// periodic drone/vibrato/tremolo probes that modulate flux without transient
/// rhythmic attacks while unlocking spectral flux on dense musical textures.
const DP_FLUX_MIN_ONSETS: usize = 12;
const DP_FLUX_MIN_RATE: f64 = 0.80;

/// Lane weights when building the discrete onset envelope (kick, snare/mid, hat).
const DP_LANE_WEIGHTS: [f64; 3] = [1.0, 0.95, 0.55];
/// Blend weight for high-pass normalized spectral flux when active.
const DP_FLUX_BLEND_WEIGHT: f64 = 0.70;

/// Viterbi transition & beat-path objective weights:
/// - `DP_NOMINAL_PENALTY`: gentle pull toward candidate period `tau` (allows
///   smooth drift across the trailing window).
/// - `DP_DRIFT_PENALTY`: strong quadratic log-ratio penalty on beat-to-beat
///   period jumps `ln(d / prev_p)^2`.
/// - `DP_ORPHAN_PENALTY`: penalty on unexplained strong interior onset energy
///   strictly above `DP_ORPHAN_THRESH` between consecutive chosen beats.
/// - `DP_GHOST_BEAT_PENALTY`: small baseline cost per beat step to penalize
///   placing beats on silence (suppressing empty 2x subdivisions).
const DP_NOMINAL_PENALTY: f64 = 3.0;
const DP_DRIFT_PENALTY: f64 = 18.0;
const DP_ORPHAN_PENALTY: f64 = 0.22;
const DP_ORPHAN_THRESH: f64 = 0.35;
const DP_GHOST_BEAT_PENALTY: f64 = 0.18;

/// Gentle musical-heartland prior parameters used when ranking metrical-family
/// Viterbi paths.
const DP_PRIOR_CENTER_BPM: f64 = 108.0;
const DP_PRIOR_SIGMA: f64 = 0.48;
const DP_PRIOR_WEIGHT: f64 = 0.25;

/// Fast-tempo even/odd symmetry penalty guarding against 8th-note doubling.
const DP_EO_PENALTY_MIN_BPM: f64 = 135.0;
const DP_EO_MIN_SYMMETRY: f64 = 0.65;
const DP_EO_PENALTY_FACTOR: f64 = 0.80;

/// Acceptance floors for [`DpBeatTracker`] proposals:
/// rejects rubato/unmetered material (e.g. `Agnus Dei X`, random noise) while
/// recovering silent-quarter and dense/sparse rhythmic grooves.
const DP_MIN_RANK: f64 = 0.25;
const DP_MIN_STABILITY: f64 = 0.50;
const DP_MIN_AUTOCORR: f64 = 0.16;
/// Relaxed autocorrelation floor for sparse discrete-only beat paths (zero
/// flux, high path stability and geometric alignment).
const DP_SPARSE_DISCRETE_MIN_AC: f64 = 0.11;
const DP_SPARSE_DISCRETE_MIN_RANK: f64 = 0.30;
const DP_SPARSE_DISCRETE_MIN_STAB: f64 = 0.78;

/// Relative BPM tolerance within which the window and DP paths are considered
/// to agree on the same tempo.
const DP_AGREE_TOLERANCE: f64 = 0.05;
/// Confidence multiplier applied when the window and DP paths both lock onto
/// unrelated (non-metrical) periods.
const DP_DISAGREE_CONF_SCALE: f32 = 0.70;
/// Mild confidence multiplier when both paths lock onto the same underlying
/// pulse grid at different metrical levels (`×2`, `×1/2`, `×3/2`, `×2/3`, etc.).
const DP_METRICAL_CONF_SCALE: f32 = 0.94;

/// Dynamic-programming (Viterbi) beat tracker operating over a bounded trailing
/// window ([`DP_WINDOW_SECONDS`]) of the existing onset and spectral-flux record.
///
/// Forms a second estimation path beside [`OnsetTempoTracker`]: rewards onset
/// strength at chosen beat times while penalizing unexplained strong onsets
/// between beats and beat-to-beat period jumps, allowing slow tempo bends
/// without level flips.
#[derive(Debug, Clone)]
pub struct DpBeatTracker {
    onsets: VecDeque<Onset>,
    flux_samples: VecDeque<(Seconds, f32)>,
    first_frame_at: Option<Seconds>,
    latest_time: Seconds,
    last_active_at: Option<Seconds>,
    last_compute_at: Option<Seconds>,
    current: Option<TempoEstimate>,
}

impl DpBeatTracker {
    /// Create a fresh DP beat tracker with empty trailing buffers.
    pub fn new() -> Self {
        Self {
            onsets: VecDeque::with_capacity(DP_MAX_STORED_ONSETS),
            flux_samples: VecDeque::with_capacity(DP_MAX_STORED_FLUX),
            first_frame_at: None,
            latest_time: 0.0,
            last_active_at: None,
            last_compute_at: None,
            current: None,
        }
    }

    fn push_onset(&mut self, onset: Onset) {
        if let Some(last) = self.onsets.back() {
            if onset.at + 0.060 < last.at {
                return;
            }
        }
        if self.onsets.len() == DP_MAX_STORED_ONSETS {
            self.onsets.pop_front();
        }
        self.onsets.push_back(onset);
        if self.last_active_at.is_none_or(|prev| onset.at > prev) {
            self.last_active_at = Some(onset.at);
        }
    }

    fn push_flux(&mut self, at: Seconds, flux: f32) {
        if let Some(last) = self.flux_samples.back_mut() {
            if at < last.0 {
                return;
            }
            // Merge ultra-high-rate frames (<10 ms) to keep memory bounded even at 192 kHz.
            if at - last.0 < 0.010 {
                if flux > last.1 {
                    last.1 = flux;
                }
                return;
            }
        }
        if self.flux_samples.len() == DP_MAX_STORED_FLUX {
            self.flux_samples.pop_front();
        }
        self.flux_samples.push_back((at, flux));
        if flux > 0.05 && self.last_active_at.is_none_or(|prev| at > prev) {
            self.last_active_at = Some(at);
        }
    }

    fn prune(&mut self, now: Seconds) {
        let cutoff = now - DP_WINDOW_SECONDS;
        while let Some(front) = self.onsets.front() {
            if front.at < cutoff {
                self.onsets.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(t, _)) = self.flux_samples.front() {
            if t < cutoff {
                self.flux_samples.pop_front();
            } else {
                break;
            }
        }
    }

    fn recompute(&mut self) {
        let now = self.latest_time;
        self.last_compute_at = Some(now);
        self.current = dp_estimate_window(&self.onsets, &self.flux_samples, now);
    }
}

impl Default for DpBeatTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl TempoTracker for DpBeatTracker {
    fn push(&mut self, frame: &AnalysisFrame) {
        if self.first_frame_at.is_none() {
            self.first_frame_at = Some(frame.at);
        }
        if frame.at > self.latest_time {
            self.latest_time = frame.at;
        }
        for &onset in &frame.onsets {
            if onset.at > self.latest_time {
                self.latest_time = onset.at;
            }
            self.push_onset(onset);
        }
        if frame.flux > 0.0 || !self.flux_samples.is_empty() {
            self.push_flux(frame.at, frame.flux);
        }

        self.prune(self.latest_time);

        // Silence guard: clear stale proposals immediately during breakdowns.
        if self
            .last_active_at
            .is_none_or(|act| self.latest_time - act > DP_SILENCE_TIMEOUT)
        {
            self.current = None;
            return;
        }

        let origin = self.first_frame_at.unwrap_or(self.latest_time);
        if self.latest_time - origin < DP_MIN_SPAN_SECONDS {
            return;
        }

        let due = self
            .last_compute_at
            .is_none_or(|last| self.latest_time - last >= DP_REFRESH_INTERVAL);
        if due {
            self.recompute();
        }
    }

    fn estimate(&self) -> Option<TempoEstimate> {
        self.current
    }

    fn reset(&mut self) {
        self.onsets.clear();
        self.flux_samples.clear();
        self.first_frame_at = None;
        self.latest_time = 0.0;
        self.last_active_at = None;
        self.last_compute_at = None;
        self.current = None;
    }
}

struct DpPathEval {
    bpm: f64,
    geom: f64,
    stab: f64,
    eo: f64,
    ibis: Vec<f64>,
}

fn dp_autocorr(signal: &[f64], max_lag: usize) -> Vec<f64> {
    let n = signal.len();
    let mut ac = vec![0.0_f64; max_lag + 1];
    if n <= DP_MIN_LAG + 2 {
        return ac;
    }
    let mean = signal.iter().sum::<f64>() / (n as f64);
    let z: Vec<f64> = signal.iter().map(|&v| v - mean).collect();
    let e0: f64 = z.iter().map(|&v| v * v).sum();
    if e0 <= 1e-9 {
        return ac;
    }
    let ml = max_lag.min(n / 2);
    for lag in DP_MIN_LAG..=ml {
        let mut s = 0.0_f64;
        for i in 0..(n - lag) {
            s += z[i] * z[i + lag];
        }
        ac[lag] = s / e0;
    }
    ac
}

struct DpEnvelope {
    t_start: Seconds,
    env: Vec<f64>,
    coalesced: Vec<(Seconds, f64)>,
    use_flux: bool,
}

fn dp_build_envelope(
    onsets: &VecDeque<Onset>,
    flux_samples: &VecDeque<(Seconds, f32)>,
    t_end: Seconds,
) -> Option<DpEnvelope> {
    let earliest_data = onsets
        .front()
        .map(|o| o.at)
        .into_iter()
        .chain(flux_samples.front().map(|&(t, _)| t))
        .fold(f64::INFINITY, f64::min);
    if !earliest_data.is_finite() {
        return None;
    }
    let t_start = (t_end - DP_WINDOW_SECONDS).max(earliest_data.min(t_end));
    let span = t_end - t_start;
    if span < 3.5 {
        return None;
    }
    let n = (span * DP_GRID_HZ).round() as usize + 1;
    if n < DP_MIN_LAG * 4 {
        return None;
    }

    let mut disc = vec![0.0_f64; n];
    let mut win_ons: Vec<(Seconds, f64)> = Vec::with_capacity(onsets.len());
    for &o in onsets {
        if o.at >= t_start && o.at <= t_end {
            let s = f64::from(o.strength);
            win_ons.push((o.at, s));
            let pos = (o.at - t_start) * DP_GRID_HZ;
            let i0 = pos.round() as isize;
            let lw = DP_LANE_WEIGHTS[usize::from(o.lane).min(2)];
            let w = s.max(0.05) * lw;
            for di in -1_isize..=1_isize {
                let ii = i0 + di;
                if ii >= 0 && (ii as usize) < n {
                    let dist = (pos - ii as f64).abs();
                    let val = w * (1.0 - 0.65 * dist).max(0.0);
                    if val > disc[ii as usize] {
                        disc[ii as usize] = val;
                    }
                }
            }
        }
    }

    win_ons.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut coal: Vec<(Seconds, f64)> = Vec::with_capacity(win_ons.len());
    for (t, s) in win_ons {
        if let Some(last) = coal.last_mut() {
            if t - last.0 < ALL_LANE_MERGE_SECONDS {
                if s > last.1 {
                    last.1 = s;
                }
                continue;
            }
        }
        coal.push((t, s));
    }

    // Gate continuous spectral flux on genuine discrete onset density so
    // periodic vibrato/tremolo/drone probes without rhythmic attacks stay silent.
    let mut use_flux = false;
    let mut flx_hp = vec![0.0_f64; n];
    if !flux_samples.is_empty()
        && coal.len() >= DP_FLUX_MIN_ONSETS
        && (coal.len() as f64 / span) >= DP_FLUX_MIN_RATE
    {
        let mut raw = vec![0.0_f64; n];
        for &(t, flx) in flux_samples {
            if t >= t_start && t <= t_end && flx > 0.0 {
                let idx = ((t - t_start) * DP_GRID_HZ).round() as usize;
                let fv = f64::from(flx);
                if idx < n && fv > raw[idx] {
                    raw[idx] = fv;
                }
            }
        }
        let rad = 12_usize; // ±0.24 s local moving mean
        let mut ps = vec![0.0_f64; n + 1];
        for i in 0..n {
            ps[i + 1] = ps[i] + raw[i];
        }
        let mut exc = vec![0.0_f64; n];
        let mut pos_vals: Vec<f64> = Vec::new();
        for i in 0..n {
            let lo = i.saturating_sub(rad);
            let hi = (i + rad + 1).min(n);
            let mean = (ps[hi] - ps[lo]) / ((hi - lo) as f64);
            let v = raw[i] - mean;
            if v > 0.0 {
                exc[i] = v;
                pos_vals.push(v);
            }
        }
        if pos_vals.len() >= 10 {
            pos_vals.sort_by(|a, b| a.total_cmp(b));
            let p95 = pos_vals[(95 * (pos_vals.len() - 1)) / 100];
            if p95 > 1e-5 {
                use_flux = true;
                let inv = 1.0 / p95;
                for i in 0..n {
                    flx_hp[i] = (exc[i] * inv).min(1.5);
                }
            }
        }
    }

    let mut env = vec![0.0_f64; n];
    for i in 0..n {
        env[i] = if use_flux {
            let f = DP_FLUX_BLEND_WEIGHT * flx_hp[i];
            disc[i].max(f) + 0.20 * disc[i].min(f)
        } else {
            disc[i]
        };
    }

    let mut nz: Vec<f64> = env.iter().copied().filter(|&v| v > 0.02).collect();
    if nz.len() < MIN_ONSETS {
        return None;
    }
    nz.sort_by(|a, b| a.total_cmp(b));
    let r85 = nz[(85 * (nz.len() - 1)) / 100];
    if r85 <= 1e-6 {
        return None;
    }
    let inv = 1.0 / r85;
    for v in &mut env {
        *v = (*v * inv).min(1.6);
    }
    Some(DpEnvelope {
        t_start,
        env,
        coalesced: coal,
        use_flux,
    })
}

#[allow(clippy::too_many_arguments)]
fn dp_run_viterbi(
    env: &[f64],
    orphan_ps: &[f64],
    first_act: usize,
    last_act: usize,
    t_start: Seconds,
    coal: &[(Seconds, f64)],
    tau_f: f64,
    ln_tab: &[f64; DP_LN_TABLE_LEN],
) -> Option<DpPathEval> {
    let n = env.len();
    if last_act <= first_act + (2.0 * tau_f) as usize {
        return None;
    }
    let d_min = (0.65 * tau_f).round().max(4.0) as usize;
    let d_max = ((1.50 * tau_f).round() as usize)
        .min(n - 1)
        .min(DP_LN_TABLE_LEN - 1);
    let guard = (0.14 * tau_f).min(0.055 * DP_GRID_HZ).round().max(1.0) as usize;
    let start_lim = (first_act + (1.8 * tau_f).round() as usize).min(n);
    let ln_tau = tau_f.ln();

    let mut score = vec![-1e9_f64; n];
    let mut back = vec![-1_isize; n];
    let mut ln_prev_p = vec![ln_tau; n];

    for t in first_act..=last_act {
        let beat_r = env[t] - DP_GHOST_BEAT_PENALTY;
        let mut best_s = if t <= start_lim { beat_r } else { -1e9 };
        let mut best_u = -1_isize;
        let u_lo = t.saturating_sub(d_max).max(first_act);
        if t >= d_min {
            let u_hi = t - d_min;
            if u_hi >= u_lo {
                let t_in = t.saturating_sub(guard);
                for u in u_lo..=u_hi {
                    let su = score[u];
                    if su < -1e8 {
                        continue;
                    }
                    let d = t - u;
                    let ln_d = ln_tab[d];
                    let ln_nom = ln_d - ln_tau;
                    let ln_dr = ln_d - ln_prev_p[u];
                    let u_in = (u + guard + 1).min(n);
                    let orphan = if t_in > u_in {
                        orphan_ps[t_in] - orphan_ps[u_in]
                    } else {
                        0.0
                    };
                    let cand = su + beat_r
                        - DP_NOMINAL_PENALTY * ln_nom * ln_nom
                        - DP_DRIFT_PENALTY * ln_dr * ln_dr
                        - DP_ORPHAN_PENALTY * orphan;
                    if cand > best_s {
                        best_s = cand;
                        best_u = u as isize;
                    }
                }
            }
        }
        score[t] = best_s;
        back[t] = best_u;
        if best_u >= 0 {
            ln_prev_p[t] = ln_tab[(t as isize - best_u) as usize];
        }
    }

    let end_lo = last_act
        .saturating_sub((1.5 * tau_f).round() as usize)
        .max(first_act);
    let mut best_t = end_lo;
    for t in end_lo..=last_act {
        if score[t] > score[best_t] {
            best_t = t;
        }
    }
    if score[best_t] < -1e8 {
        return None;
    }

    let mut beats = Vec::with_capacity(64);
    let mut cur = best_t as isize;
    while cur >= 0 {
        beats.push(cur as usize);
        cur = back[cur as usize];
    }
    beats.reverse();
    if beats.len() < MIN_ONSETS {
        return None;
    }

    // Refine discrete beat indices to continuous sub-frame timestamps via
    // parabolic interpolation, snapping to the strongest discrete onset within
    // ±35 ms when present.
    let mut beat_times = Vec::with_capacity(beats.len());
    for &b in &beats {
        let approx_t = t_start + (b as f64) * DP_GRID_DT;
        let mut sub = b as f64;
        if b > 0 && b + 1 < n {
            let (l, c, r) = (env[b - 1], env[b], env[b + 1]);
            let denom = l - 2.0 * c + r;
            if denom < -1e-6 && c >= l && c >= r {
                sub += (0.5 * (l - r) / denom).clamp(-0.5, 0.5);
            }
        }
        let mut refined = t_start + sub * DP_GRID_DT;
        let mut best_o: Option<(Seconds, f64)> = None;
        for &(ot, os) in coal {
            if (ot - approx_t).abs() <= 0.035 && os >= 0.25 && best_o.is_none_or(|bo| os > bo.1) {
                best_o = Some((ot, os));
            }
        }
        if let Some((ot, _)) = best_o {
            refined = ot;
        }
        beat_times.push(refined);
    }

    let mut ibis = Vec::with_capacity(beat_times.len().saturating_sub(1));
    for k in 0..beat_times.len().saturating_sub(1) {
        let dt = beat_times[k + 1] - beat_times[k];
        if dt > 0.05 {
            ibis.push(dt);
        }
    }
    if ibis.len() < 3 {
        return None;
    }

    // Measure beat-to-beat smoothness (small on steady beats and smooth tempo
    // bends; large on irregular rubato jumps).
    let mut step_sum = 0.0_f64;
    for k in 0..ibis.len() - 1 {
        step_sum += (ibis[k + 1] / ibis[k]).ln().abs();
    }
    let mean_step = if ibis.len() > 1 {
        step_sum / ((ibis.len() - 1) as f64)
    } else {
        0.0
    };
    let stab = (-6.0 * mean_step).exp();

    // Trailing median of up to the last 10 intervals so slow tempo bends track
    // live while steady grooves stay sub-percent accurate.
    let tail_start = ibis.len().saturating_sub(10);
    let mut tail = ibis[tail_start..].to_vec();
    tail.sort_by(|a, b| a.total_cmp(b));
    let med_ibi = tail[tail.len() / 2];
    let bpm = 60.0 / med_ibi;
    if !(MIN_BPM..=MAX_BPM).contains(&bpm) {
        return None;
    }

    let (mut hit_b, mut ev_s, mut ev_n, mut od_s, mut od_n) = (0_usize, 0.0, 0.0, 0.0, 0.0);
    for (i, &b) in beats.iter().enumerate() {
        let v = env[b];
        if v >= 0.30 {
            hit_b += 1;
        }
        if i % 2 == 0 {
            ev_s += v;
            ev_n += 1.0;
        } else {
            od_s += v;
            od_n += 1.0;
        }
    }
    let occ = (hit_b as f64) / (beats.len() as f64);
    let ev_m = if ev_n > 0.0 { ev_s / ev_n } else { 0.0 };
    let od_m = if od_n > 0.0 { od_s / od_n } else { 0.0 };
    let eo = if ev_m.max(od_m) > 1e-6 {
        ev_m.min(od_m) / ev_m.max(od_m)
    } else {
        0.0
    };

    // Recall of strong envelope energy explained within ±min(12%, 50 ms) of beats.
    let tol_s = (0.12 * med_ibi).min(0.050);
    let (mut tot_strong, mut on_strong, mut bi) = (0.0_f64, 0.0_f64, 0_usize);
    for (i, &val) in env.iter().enumerate().take(last_act + 1).skip(first_act) {
        let e = (val - 0.15).max(0.0);
        if e <= 0.0 {
            continue;
        }
        tot_strong += e;
        let ti = t_start + (i as f64) * DP_GRID_DT;
        while bi + 1 < beat_times.len() && beat_times[bi + 1] < ti {
            bi += 1;
        }
        let d0 = (ti - beat_times[bi]).abs();
        let d1 = if bi + 1 < beat_times.len() {
            (beat_times[bi + 1] - ti).abs()
        } else {
            f64::INFINITY
        };
        let d = d0.min(d1);
        if d <= tol_s {
            on_strong += e * (1.0 - 0.5 * d / tol_s);
        }
    }
    let recall = if tot_strong > 1e-6 {
        on_strong / tot_strong
    } else {
        0.0
    };
    let geom = (recall * occ).sqrt();

    Some(DpPathEval {
        bpm,
        geom,
        stab,
        eo,
        ibis,
    })
}

fn dp_estimate_window(
    onsets: &VecDeque<Onset>,
    flux_samples: &VecDeque<(Seconds, f32)>,
    t_end: Seconds,
) -> Option<TempoEstimate> {
    let DpEnvelope {
        t_start,
        env,
        coalesced: coal,
        use_flux,
    } = dp_build_envelope(onsets, flux_samples, t_end)?;
    let n = env.len();
    let first_act = env.iter().position(|&v| v >= 0.25)?;
    let last_act = env.iter().rposition(|&v| v >= 0.25)?;
    if ((n - 1 - last_act) as f64) * DP_GRID_DT > DP_SILENCE_TIMEOUT {
        return None;
    }

    // 3-tap smoothed envelope for jitter-tolerant periodicity estimation.
    let mut sm = vec![0.0_f64; n];
    for i in 0..n {
        let l = if i > 0 { env[i - 1] } else { 0.0 };
        let r = if i + 1 < n { env[i + 1] } else { 0.0 };
        sm[i] = 0.25 * l + 0.50 * env[i] + 0.25 * r;
    }
    let max_lag = DP_MAX_LAG.min(n / 2);
    if max_lag <= DP_MIN_LAG + 1 {
        return None;
    }
    let ac = dp_autocorr(&sm, max_lag);
    let mid = (first_act + last_act) / 2;
    let ac_h1 = if mid > first_act + 100 {
        dp_autocorr(&sm[first_act..mid], max_lag)
    } else {
        ac.clone()
    };
    let ac_h2 = if last_act > mid + 100 {
        dp_autocorr(&sm[mid..=last_act], max_lag)
    } else {
        ac.clone()
    };

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for lag in (DP_MIN_LAG + 1)..max_lag {
        let v = ac[lag].max(0.5 * (ac_h1[lag] + ac_h2[lag]));
        let vl = ac[lag - 1].max(0.5 * (ac_h1[lag - 1] + ac_h2[lag - 1]));
        let vr = ac[lag + 1].max(0.5 * (ac_h1[lag + 1] + ac_h2[lag + 1]));
        if v > 0.05 && v >= vl && v >= vr {
            let d = vl - 2.0 * v + vr;
            let frac = if d.abs() > 1e-9 {
                (0.5 * (vl - vr) / d).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            peaks.push((lag as f64 + frac, v));
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.truncate(4);

    let mut cands: Vec<f64> = Vec::new();
    for (lag_f, _) in peaks {
        let base_bpm = 60.0 * DP_GRID_HZ / lag_f;
        for mult in [0.5, 2.0 / 3.0, 1.0, 1.5, 2.0] {
            let bpm = base_bpm * mult;
            if (MIN_BPM..=MAX_BPM).contains(&bpm)
                && !cands.iter().any(|&c| (bpm - c).abs() / c < 0.025)
            {
                cands.push(bpm);
            }
        }
    }
    if cands.is_empty() {
        return None;
    }

    let mut orphan_ps = vec![0.0_f64; n + 1];
    for i in 0..n {
        orphan_ps[i + 1] = orphan_ps[i] + (env[i] - DP_ORPHAN_THRESH).max(0.0);
    }

    let mut ln_tab = [0.0_f64; DP_LN_TABLE_LEN];
    for (d, slot) in ln_tab.iter_mut().enumerate().skip(1) {
        *slot = (d as f64).ln();
    }

    let mut best: Option<(f64, f64, f64, f64)> = None; // (rank, bpm, ac, stab)
    for bpm in cands {
        let tau_f = 60.0 * DP_GRID_HZ / bpm;
        let Some(eval) = dp_run_viterbi(
            &env, &orphan_ps, first_act, last_act, t_start, &coal, tau_f, &ln_tab,
        ) else {
            continue;
        };

        let mut all_ibis = eval.ibis.clone();
        all_ibis.sort_by(|a, b| a.total_cmp(b));
        let all_lag = (all_ibis[all_ibis.len() / 2] * DP_GRID_HZ).round() as usize;
        let g_ac = if all_lag <= max_lag { ac[all_lag] } else { 0.0 };

        let h_split = eval.ibis.len() / 2;
        let n1 = h_split.max(1);
        let n2 = (eval.ibis.len() - h_split).max(1);
        let l1 = (eval.ibis[..n1].iter().sum::<f64>() / (n1 as f64) * DP_GRID_HZ).round() as usize;
        let l2 = (eval.ibis[h_split..].iter().sum::<f64>() / (n2 as f64) * DP_GRID_HZ).round()
            as usize;
        let local_ac = 0.5
            * (if l1 <= max_lag { ac_h1[l1] } else { 0.0 }
                + if l2 <= max_lag { ac_h2[l2] } else { 0.0 });
        let ac_v = g_ac.max(local_ac);

        let prior = (-0.5 * ((eval.bpm / DP_PRIOR_CENTER_BPM).ln() / DP_PRIOR_SIGMA).powi(2)).exp();
        let mut rank = eval.geom
            * (0.55 + 0.45 * ac_v.max(0.0))
            * eval.stab
            * ((1.0 - DP_PRIOR_WEIGHT) + DP_PRIOR_WEIGHT * prior);
        if eval.bpm > DP_EO_PENALTY_MIN_BPM && eval.eo < DP_EO_MIN_SYMMETRY {
            rank *= DP_EO_PENALTY_FACTOR;
        }
        if best.is_none_or(|b| rank > b.0) {
            best = Some((rank, eval.bpm, ac_v, eval.stab));
        }
    }

    let (rank, mut bpm, ac_v, stab) = best?;
    let ac_ok = ac_v >= DP_MIN_AUTOCORR
        || (!use_flux
            && ac_v >= DP_SPARSE_DISCRETE_MIN_AC
            && rank >= DP_SPARSE_DISCRETE_MIN_RANK
            && stab >= DP_SPARSE_DISCRETE_MIN_STAB);
    if rank < DP_MIN_RANK || stab < DP_MIN_STABILITY || !ac_ok {
        return None;
    }

    // Mirror OnsetTempoTracker's compound/triplet bar guard: if the DP path
    // settled on a sub-heartland (<70 BPM) pulse whose onset stream carries
    // strong 1/3 and 2/3 triplet subdivisions (e.g. a 60 BPM 3/4 bar in a
    // 180/120 triplet march), lift it into the heartland (~120 BPM).
    let mut octave_corrected = false;
    if bpm < HEARTLAND_MIN_BPM && bpm * 2.0 <= MAX_BPM && track_has_triplet_subdivisions(onsets, bpm)
    {
        bpm *= 2.0;
        octave_corrected = true;
    }

    let norm = ((rank - DP_MIN_RANK) / 0.45).clamp(0.0, 1.0);
    let conf_f64 = (f64::from(MIN_CONFIDENCE) + 0.38 * norm * stab.clamp(0.5, 1.0))
        .clamp(f64::from(MIN_CONFIDENCE), 0.95);
    Some(TempoEstimate {
        bpm: bpm.clamp(MIN_BPM, MAX_BPM),
        confidence: Confidence::new(conf_f64 as f32),
        octave_corrected,
    })
}

/// True when `a` and `b` stand in any standard metrical-family relation
/// (`×1/3`, `×1/2`, `×2/3`, `×3/4`, `×4/3`, `×3/2`, `×2`, `×3`) within tolerance.
fn is_metrical_family_relation(a: f64, b: f64) -> bool {
    if b <= 0.0 {
        return false;
    }
    let ratio = a / b;
    const RELATIVES: [f64; 8] = [
        1.0 / 3.0,
        0.5,
        2.0 / 3.0,
        0.75,
        4.0 / 3.0,
        1.5,
        2.0,
        3.0,
    ];
    RELATIVES
        .iter()
        .any(|&r| (ratio - r).abs() / r <= METRICAL_REL_TOLERANCE)
}

/// Combine proposals from the sliding-window tracker and the DP beat tracker.
///
/// - When only the window path produces an estimate, it proposes directly.
/// - When only the DP path produces an estimate:
///   - If unlocked, DP proposes directly into the decision layer's vote,
///     consensus, and track-level arbitration gates.
///   - If already locked onto `cur_locked` and DP sits on a metrical-family
///     relative (`×1/2`, `×2`, `×3/2`, `×2/3`, etc.) of `cur_locked`, DP is
///     confirming the same pulse grid during a window dropout; hold the
///     established lock via hysteresis rather than letting dropout alternation
///     flip metrical level outside track-level level arbitration.
///   - Otherwise (same tempo / smooth drift or genuine non-metrical tempo
///     change), DP proposes into `update_locked`.
/// - When both paths produce estimates and agree within [`DP_AGREE_TOLERANCE`],
///   the window proposal passes with full confidence.
/// - When both paths lock onto the same pulse grid at different metrical levels,
///   confidence is mildly attenuated while track-level arbitration resolves level.
/// - When both paths lock onto unrelated (non-metrical) periods, disagreement
///   attenuates confidence by [`DP_DISAGREE_CONF_SCALE`] — dropping marginal
///   unlocked proposals below [`MIN_CONFIDENCE`] so two arguing estimators do
///   not force an unwarranted lock.
fn combine_path_proposals(
    win: Option<TempoEstimate>,
    dp: Option<TempoEstimate>,
    cur_locked: Option<TempoEstimate>,
) -> Option<TempoEstimate> {
    match (win, dp) {
        (Some(w), None) => Some(w),
        (None, Some(d)) => {
            if let Some(cur) = cur_locked {
                let rel = (d.bpm - cur.bpm).abs() / cur.bpm.max(1.0);
                if rel > DRIFT_TRACK_TOLERANCE && is_metrical_family_relation(d.bpm, cur.bpm) {
                    return None;
                }
            }
            Some(d)
        }
        (None, None) => None,
        (Some(w), Some(d)) => {
            let rel = (w.bpm - d.bpm).abs() / w.bpm.max(d.bpm).max(1.0);
            if rel <= DP_AGREE_TOLERANCE {
                Some(w)
            } else if is_metrical_family_relation(w.bpm, d.bpm) {
                let c = (w.confidence.score() * DP_METRICAL_CONF_SCALE).max(MIN_CONFIDENCE);
                Some(TempoEstimate {
                    bpm: w.bpm,
                    confidence: Confidence::new(c),
                    octave_corrected: w.octave_corrected,
                })
            } else {
                let lowered = w.confidence.score() * DP_DISAGREE_CONF_SCALE;
                if cur_locked.is_none() && lowered < MIN_CONFIDENCE {
                    None
                } else {
                    Some(TempoEstimate {
                        bpm: w.bpm,
                        confidence: Confidence::new(lowered),
                        octave_corrected: w.octave_corrected,
                    })
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Track-level TempoDecision layer
// ---------------------------------------------------------------------------

/// Default frame step (seconds) used for the very first frame before a delta
/// can be measured.
const DEFAULT_FRAME_DT: Seconds = 1024.0 / 44100.0;
/// Cap per-frame elapsed time so pauses/seeks cannot inject giant vote spikes.
const MAX_FRAME_DT: Seconds = 0.25;

/// Minimum confidence-weighted persistence (true confidence * seconds) required
/// before emitting the first track-level lock. Filters out brief rubato
/// coincidences while locking in ~2.0–2.4 s on steady beats.
const MIN_INITIAL_LOCK_VOTE: f64 = 1.65;

/// Minimum share of total accumulated track votes that the leading tempo
/// (together with its octave family) must hold before committing an initial
/// lock. Keeps the tracker uncommitted when rubato/grid-less material scatters
/// votes diffusely across unrelated BPM clusters.
const MIN_INITIAL_LOCK_SHARE: f64 = 0.50;

/// Cluster half-width (BPM) when aggregating votes around a candidate tempo.
const VOTE_CLUSTER_RADIUS_BPM: f64 = 2.5;

/// A faster octave (2x) must hold at least this multiple of the slower
/// period's track-level vote share to beat it.
const OCTAVE_DOUBLE_CLEAR_FACTOR: f64 = 1.5;

/// Non-octave metrical ratios checked when a challenger stands in a dotted or
/// triplet relation to the locked tempo (`×3/2`, `×2/3`, `×4/3`, `×3/4`).
const METRICAL_RATIOS: [f64; 4] = [3.0 / 2.0, 2.0 / 3.0, 4.0 / 3.0, 3.0 / 4.0];

/// Relative BPM tolerance when matching octave or metrical relations.
const METRICAL_REL_TOLERANCE: f64 = 0.05;

/// Decisive accent-grid multiplier required for a metrical-relation candidate
/// (`×3/2`, `×2/3`, `×4/3`, `×3/4`) to replace the locked incumbent.
const METRICAL_ACCENT_DECISIVE_RATIO: f64 = 1.25;

/// Minimum accumulated cluster vote (confidence-seconds) before a metrical
/// candidate may replace the incumbent on accent-grid evidence.
const METRICAL_REPLACE_MIN_VOTE: f64 = 2.0;

/// Minimum ratio of metrical candidate vote to incumbent vote before accent-grid
/// replacement is considered (guards against late tiny flukes).
const METRICAL_REPLACE_MIN_VOTE_RATIO: f64 = 0.35;

/// Minimum sustained challenger duration (seconds) required alongside decisive
/// accent-grid or cumulative-vote overthrow evidence.
const ACTIVE_OVERTHROW_MIN_SECONDS: Seconds = 1.0;

/// Cumulative track-level vote lead required for a non-octave, non-metrical
/// candidate that arrives in segmented bursts to overthrow a weaker early lock.
const VOTE_OVERTHROW_FACTOR: f64 = 1.5;
const VOTE_OVERTHROW_MIN_VOTE: f64 = 3.5;

/// Bounded coalesced onset history retained by [`TempoDecision`] for computing
/// track-level accent-grid and triplet-subdivision evidence.
const MAX_TRACK_ONSETS: usize = 1024;
/// Chunk duration (seconds) used when evaluating track-level accent-grid
/// alignment (absorbs section phase shifts and mild drift across long tracks).
const ACCENT_CHUNK_SECONDS: Seconds = 10.0;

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

/// Width (seconds) of each time bucket used to track recurring tempo agreement
/// across a track's span.
const AGREEMENT_BUCKET_SECONDS: Seconds = 2.0;

/// Sustained-agreement credit constants (see `docs/BENCHMARK-DIAGNOSIS-2026-12-19.md`):
/// on GTZAN, ~25% of strict abstentions are right-but-starved (e.g. hiphop.00000
/// at 10% locks, hiphop.00004 at 11%, classical.00001 at 11%) where the window
/// tracker finds the right period across multiple time slots but falls short of
/// `MIN_INITIAL_LOCK_VOTE = 1.65`, and ~33% are level-split across metrical
/// relatives. Weighting recurring windows (`+0.35` per extra distinct 2 s slot,
/// capped at +6 slots) and track-span duration (`+0.25` per 10 s span, capped at
/// 20 s) rewards intermittent agreement with the *same* period while refusing
/// scattered one-off windows.
const SUSTAINED_RECURRENCE_STEP: f64 = 0.35;
const SUSTAINED_RECURRENCE_MAX_EXTRA: f64 = 6.0;
const SUSTAINED_SPAN_STEP_PER_10S: f64 = 0.25;
const SUSTAINED_SPAN_MAX_UNITS: f64 = 2.0;

/// Minimum raw cluster vote (confidence-seconds) for an unlocked candidate that
/// recurs across >= 2 distinct 2-second track windows.
const BEST_EFFORT_MIN_RECURRING_VOTE: f64 = 0.30;
/// Minimum octave-family vote share for a recurring unlocked candidate (rejects
/// diffuse multi-basin scatter).
const BEST_EFFORT_MIN_FAMILY_SHARE: f64 = 0.30;
/// Minimum raw cluster vote for a single contiguous burst that just missed
/// `MIN_INITIAL_LOCK_VOTE`.
const BEST_EFFORT_MIN_SINGLE_BURST_VOTE: f64 = 0.85;
/// Minimum octave-family share for a single-burst unlocked candidate.
const BEST_EFFORT_MIN_SINGLE_BURST_SHARE: f64 = 0.45;

/// Sub-threshold best-effort tempo candidate produced when the strict decision
/// layer has not locked.
///
/// Intentionally a distinct type from [`TempoEstimate`] with **no** conversion
/// into `TempoEstimate`, so a best-effort estimate can never be represented as
/// a strict performer clock lock anywhere downstream at the type level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BestEffortEstimate {
    /// Leading candidate tempo in beats per minute.
    pub bpm: f64,
    /// Honest sub-lock confidence score (strictly `< MIN_CONFIDENCE`).
    pub confidence: Confidence,
    /// Whether octave bias/folding was applied to this candidate.
    pub octave_corrected: bool,
    /// Number of distinct 2-second track windows in which this tempo recurred.
    pub recurring_windows: u32,
    /// Elapsed span (seconds) between the earliest and latest agreeing window.
    pub agreement_span_s: Seconds,
}

/// Explicit readout mode returned by [`TempoDecision::best_effort`].
///
/// Enforces at the type level that callers distinguish a strict performer-grade
/// [`TempoReadout::Locked`] lock from an unlocked [`TempoReadout::BestEffort`]
/// candidate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TempoReadout {
    /// Strict decision layer locked onto this tempo (identical to
    /// [`TempoDecision::current`]).
    Locked(TempoEstimate),
    /// Strict decision layer abstained; leading sustained-agreement candidate.
    BestEffort(BestEffortEstimate),
}

impl TempoReadout {
    /// True iff this readout came from a strict lock (`TempoReadout::Locked`).
    pub fn is_locked(&self) -> bool {
        matches!(self, TempoReadout::Locked(_))
    }

    /// Estimated BPM regardless of readout mode.
    pub fn bpm(&self) -> f64 {
        match self {
            TempoReadout::Locked(est) => est.bpm,
            TempoReadout::BestEffort(be) => be.bpm,
        }
    }

    /// Confidence score associated with this readout.
    pub fn confidence(&self) -> Confidence {
        match self {
            TempoReadout::Locked(est) => est.confidence,
            TempoReadout::BestEffort(be) => be.confidence,
        }
    }

    /// Extract the strict [`TempoEstimate`] **only** if locked; returns `None`
    /// for [`TempoReadout::BestEffort`].
    pub fn locked(&self) -> Option<TempoEstimate> {
        match self {
            TempoReadout::Locked(est) => Some(*est),
            TempoReadout::BestEffort(_) => None,
        }
    }
}

/// Metrical-family ratios evaluated by track-level accent-grid arbitration.
const LEVEL_ARBITRATION_RATIOS: [f64; 7] = [1.0 / 3.0, 0.5, 2.0 / 3.0, 1.0, 1.5, 2.0, 3.0];

/// Decisive bar-aligned score multiplier required for a rival metrical level in
/// `{×1/3, ×1/2, ×2/3, ×3/2, ×2, ×3}` (phase-aligned to the incumbent grid) to
/// replace the incumbent period's level. Weak margins keep the incumbent to
/// prevent noisy mid-track level flips.
///
/// Tuning history (each change grounded in corpus evidence):
/// - Round 1 initial: harmonic F1 at `1.15`, `FAST_EO_MIN = 0.72`.
/// - Round 1 retune: geometric mean `sqrt(Recall * Occupancy)` (clutter-invariant
///   equal 50/50 elasticity) at `1.12`, shift-invariant `FAST_EO_MIN = 0.60`.
/// - Round 2 (downbeat / bar-phase scoring): multiplies `sqrt(Recall * Occupancy)`
///   by the best bar-aligned explanation at configured [`Meter`] (bar-phase
///   downbeat occupancy, bar-length vs half-bar pattern recurrence, transient
///   low-vs-mid attack contrast where meter math supports it, and double-bar
///   downbeat-in-crack penalty). Raising the decisive threshold `1.12 -> 1.16`
///   matches the wider bar-aligned score range so every synthetic (48/48) and
///   MacLeod (18/18, including canaries `Accralate` and `8bit Dungeon Level`)
///   rival stays safely below threshold (`<= 1.04×`, `+0.12` headroom) while
///   substantially improving GTZAN strict Acc1 with non-regressing Acc2.
const LEVEL_ARBITRATION_DECISIVE_RATIO: f64 = 1.16;

/// Weight on transient low-vs-mid attack contrast recurrence at the bar or
/// half-bar period (for meter-compatible candidate levels: binary levels
/// always; triplet levels when `3 | beats_per_bar`).
const LEVEL_ARBITRATION_BAR_SPEC_WEIGHT: f64 = 1.40;

/// Weight on scalar onset-strength pattern recurrence at bar length (`M`) over
/// half-bar length (`M/2` when `M >= 4` is even; pure bar length `M` otherwise).
const LEVEL_ARBITRATION_BAR_ONSET_WEIGHT: f64 = 0.40;

/// Weight on downbeat occupancy at the strongest recurring bar phase `b*` in
/// `0..M` (applies to every candidate level in the 7-ratio family).
const LEVEL_ARBITRATION_DOWNBEAT_OCC_WEIGHT: f64 = 0.20;

/// Penalty on double-bar (`2M`) excess onset recurrence over bar (`M`)
/// recurrence for non-triplet levels: penalizes `×2` grids whose phrase
/// downbeat only lands on every other candidate bar (putting half their
/// downbeats in musically empty cracks).
const LEVEL_ARBITRATION_DOUBLE_BAR_ONSET_PENALTY: f64 = 0.35;

/// Penalty on double-bar (`2M`) excess low-vs-mid attack recurrence over bar
/// (`M`) recurrence for meter-compatible levels.
const LEVEL_ARBITRATION_DOUBLE_BAR_SPEC_PENALTY: f64 = 0.25;

/// Minimum BPM allowed when arbitrating downward (`ratio < 1.0`). Prevents
/// folding sparse half-note tracks (e.g. 80/100 BPM) into bar-level sub-60 BPM.
const LEVEL_ARBITRATION_MIN_SLOW_BPM: f64 = 60.0;

/// Maximum BPM allowed when arbitrating upward (`ratio > 1.0`). Prevents
/// promoting dense eighth-note subdivisions (e.g. 180–240 BPM on 90–120 BPM
/// tracks) above the musical heartland ceiling.
const LEVEL_ARBITRATION_MAX_FAST_BPM: f64 = 178.0;

/// Minimum shift-invariant per-chunk even/odd beat accent symmetry
/// (`sum(min(even, odd)) / sum(max(even, odd))`, anchored directly at `phi_1`)
/// required before arbitrating upward (`ratio > 1.0`). Distinguishes genuine
/// alternating beat accents (e.g. kick + snare/skank at 2×) from weaker
/// eighth-note subdivisions (MacLeod `Accralate` = 0.48, `Achaidh Cheide` =
/// 0.44, synthetic `drums_050..100` = 0.51–0.58, `harp_085` = 0.57).
const LEVEL_ARBITRATION_FAST_EO_MIN: f64 = 0.60;

/// Anti-phase low/mid attack backup for binary doubling (`×2` only): real
/// half-time errors (boom-chick country, rock backbeat, reggae skank) often
/// have low onset-strength EO because the snare/skank triggers fewer/weaker
/// discrete onsets than the kick, yet shows strong transient low attack on
/// incumbent beats paired with strong transient mid attack and low drop on
/// odd half-beats (`anti_eo >= 0.20`) plus higher low-vs-mid bar recurrence
/// (`>= +0.08`). Sustained ringing plucks (`harp_085`: `anti_eo = 0.00`),
/// hi-hat subdivisions (`drums_050..100`: `0.06–0.08`), and `8bit Dungeon
/// Level` (`0.02`) all remain far below this floor.
const LEVEL_ARBITRATION_FAST_EO_FLOOR_WITH_ANTI: f64 = 0.10;
const LEVEL_ARBITRATION_FAST_ANTI_EO_MIN: f64 = 0.20;
const LEVEL_ARBITRATION_FAST_DLM_GAIN_MIN: f64 = 0.08;

/// Bounded coalesced onset history retained specifically for track-level
/// accent-grid arbitration (merges multi-lane sub-block onsets within ±60 ms
/// while keeping per-lane low/mid peak strengths for onset-only fallback,
/// without altering `track_onsets`).
const MAX_ARBITRATION_ONSETS: usize = 2048;

/// Bounded per-frame low/mid band energy history retained for transient attack
/// contrast in bar-phase level arbitration (8192 × 16 B = 128 KB, covering
/// ~190 s at 43 Hz — all of 30 s excerpts and the trailing 3+ min of long
/// tracks).
const MAX_ARBITRATION_FRAMES: usize = 8192;

/// Minimum track onset count and temporal span (seconds) required before
/// track-level accent-grid arbitration activates.
const LEVEL_ARBITRATION_MIN_ONSETS: usize = 16;
const LEVEL_ARBITRATION_MIN_SPAN_SECONDS: Seconds = 5.0;
/// Interval (seconds) between streaming arbitration refreshes as the track's
/// full onset record grows.
const LEVEL_ARBITRATION_REFRESH_SECONDS: Seconds = 1.0;

/// Phase matching tolerance for track-level accent-grid arbitration:
/// at most ±12% of a beat and ±55 ms (absorbs human micro-timing swing).
fn arbitration_tol_cycles(period: Seconds) -> f64 {
    0.12_f64.min(0.055 / period)
}

#[derive(Debug, Clone, Copy)]
struct ArbOnset {
    at: Seconds,
    strength: f32,
    low_lane: f32,
    mid_lane: f32,
}

#[derive(Debug, Clone, Copy)]
struct ArbBandFrame {
    at: Seconds,
    low: f32,
    mid: f32,
}

trait TimedStrength {
    fn at(&self) -> Seconds;
    fn strength(&self) -> f32;
}

impl TimedStrength for Onset {
    fn at(&self) -> Seconds {
        self.at
    }
    fn strength(&self) -> f32 {
        self.strength
    }
}

impl TimedStrength for ArbOnset {
    fn at(&self) -> Seconds {
        self.at
    }
    fn strength(&self) -> f32 {
        self.strength
    }
}

#[derive(Debug, Clone, Copy)]
struct ChallengerState {
    bpm: f64,
    duration: Seconds,
    vote: f64,
    octave_corrected: bool,
}

/// Track-level tempo decision layer wrapping [`OnsetTempoTracker`] (sliding
/// window) and [`DpBeatTracker`] (bounded trailing-window Viterbi DP path).
///
/// Accumulates confidence-and-duration-weighted votes across the track,
/// attenuates confidence when the two independent estimators disagree on
/// unrelated periods, requires non-diffuse vote consensus before committing an
/// initial lock, resolves half/double octave ties in favor of the slower period
/// unless the double holds at least 1.5x the vote share (without halving
/// compound/triplet grooves into bar-level sub-harmonics), guards
/// metrical-relation transitions (`×3/2`, `×2/3`, `×4/3`, `×3/4`) with decisive
/// track-level accent-grid evidence (`>= 1.25×`), holds the established tempo
/// across dropouts (hysteresis), and tracks both smooth tempo drift and
/// sustained real tempo changes.
#[derive(Debug, Clone)]
pub struct TempoDecision {
    tracker: OnsetTempoTracker,
    dp_tracker: DpBeatTracker,
    first_frame_at: Option<Seconds>,
    last_frame_at: Option<Seconds>,
    votes: [f64; HIST_BINS],
    total_votes: f64,
    // Per-bin temporal recurrence metadata for sustained-agreement evidence
    // (does not alter strict `votes` / `locked` behavior).
    seen_buckets: [u64; HIST_BINS],
    first_seen_at: [f32; HIST_BINS],
    last_seen_at: [f32; HIST_BINS],
    track_onsets: VecDeque<Onset>,
    arb_onsets: VecDeque<ArbOnset>,
    arb_frames: VecDeque<ArbBandFrame>,
    meter: Meter,
    locked: Option<TempoEstimate>,
    challenger: Option<ChallengerState>,
    // Track-level accent-grid + bar-phase level arbitration state (strictly
    // selects a ratio in LEVEL_ARBITRATION_RATIOS over `self.locked`, never
    // alters lock/abstain decisions or period tracking). Refreshed cleanly as
    // the track's full onset record grows.
    arbitrated_ratio: f64,
    last_arbitrated_at: Option<Seconds>,
    section_start_at: Seconds,
}

impl TempoDecision {
    /// Create a fresh track-level decision layer with no lock and the default
    /// meter (`Meter::default()`, 4 beats per bar).
    pub fn new() -> Self {
        Self::with_meter(Meter::default())
    }

    /// Create a fresh track-level decision layer configured for `meter` beats
    /// per bar (used for bar-phase / downbeat level arbitration).
    pub fn with_meter(meter: Meter) -> Self {
        Self {
            tracker: OnsetTempoTracker::new(),
            dp_tracker: DpBeatTracker::new(),
            first_frame_at: None,
            last_frame_at: None,
            votes: [0.0; HIST_BINS],
            total_votes: 0.0,
            seen_buckets: [0; HIST_BINS],
            first_seen_at: [f32::NAN; HIST_BINS],
            last_seen_at: [f32::NAN; HIST_BINS],
            track_onsets: VecDeque::with_capacity(MAX_TRACK_ONSETS),
            arb_onsets: VecDeque::with_capacity(MAX_ARBITRATION_ONSETS),
            arb_frames: VecDeque::with_capacity(MAX_ARBITRATION_FRAMES),
            meter,
            locked: None,
            challenger: None,
            arbitrated_ratio: 1.0,
            last_arbitrated_at: None,
            section_start_at: 0.0,
        }
    }

    /// Configured musical meter (beats per bar) used by bar-phase level
    /// arbitration.
    pub fn meter(&self) -> Meter {
        self.meter
    }

    /// Update the configured musical meter (beats per bar) and re-evaluate
    /// bar-phase level arbitration immediately if locked.
    pub fn set_meter(&mut self, meter: Meter) {
        if self.meter != meter {
            self.meter = meter;
            self.last_arbitrated_at = None;
            if let Some(base) = self.locked {
                self.arbitrated_ratio = self.arbitrate_level_ratio(base.bpm);
            }
        }
    }

    /// Current stable track tempo (with track-level accent-grid metrical level
    /// arbitration applied), or `None` before any confident lock has been
    /// established.
    pub fn current(&self) -> Option<TempoEstimate> {
        self.locked.map(|est| {
            let ratio = self.arbitrated_ratio;
            TempoEstimate {
                bpm: (est.bpm * ratio).clamp(MIN_BPM, MAX_BPM),
                confidence: est.confidence,
                octave_corrected: est.octave_corrected || (ratio - 1.0).abs() > 1e-6,
            }
        })
    }

    /// Underlying locked base-period estimate prior to track-level metrical
    /// level arbitration (`None` when unlocked).
    pub fn base_locked(&self) -> Option<TempoEstimate> {
        self.locked
    }

    /// Arbitrate the metrical level multiplier in `{×1/3, ×1/2, ×2/3, ×1,
    /// ×3/2, ×2, ×3}` for `base_bpm` against the full onset record accumulated
    /// in the current section. Returns `1.0` unless a rival beats the incumbent
    /// by at least `LEVEL_ARBITRATION_DECISIVE_RATIO`.
    pub fn arbitrate_level(&self, base_bpm: f64) -> f64 {
        self.arbitrate_level_ratio(base_bpm)
    }

    /// Best-effort tempo readout beside the strict [`Self::current`] API.
    ///
    /// - If the strict decision layer is locked, returns
    ///   `Some(TempoReadout::Locked(est))`.
    /// - If strict abstained, scores candidate clusters by **sustained-agreement
    ///   evidence** (raw confidence-seconds weighted by distinct recurring 2 s
    ///   windows and temporal span across the track) and returns
    ///   `Some(TempoReadout::BestEffort(_))` when a coherent candidate clears
    ///   the recurrence/share floor, or `None` when evidence is silent or
    ///   diffusely scattered across unrelated one-off windows.
    ///
    /// Never alters strict lock state (`self.current()` is untouched).
    pub fn best_effort(&self) -> Option<TempoReadout> {
        if let Some(est) = self.current() {
            return Some(TempoReadout::Locked(est));
        }
        if self.total_votes <= 1e-9 {
            return None;
        }

        let mut best_bpm = 0.0_f64;
        let mut best_raw = 0.0_f64;
        let mut best_sustained = 0.0_f64;
        let mut best_windows = 0_u32;
        let mut best_span = 0.0_f64;

        for idx in 0..HIST_BINS {
            if self.votes[idx] <= 0.0 {
                continue;
            }
            let center_bpm = MIN_BPM + (idx as f64) * HIST_STEP_BPM;
            let (raw_vote, mean_bpm, windows, span_s, sustained) =
                self.sustained_cluster_evidence(center_bpm);
            if sustained > best_sustained {
                best_bpm = mean_bpm;
                best_raw = raw_vote;
                best_sustained = sustained;
                best_windows = windows;
                best_span = span_s;
            }
        }

        if best_sustained <= 0.0 {
            return None;
        }

        // Apply the same slower-period octave bias as the strict layer when a
        // recurring half-tempo cluster exists and the double does not beat it
        // by at least 1.5x sustained score.
        let mut chosen_bpm = best_bpm;
        let mut chosen_raw = best_raw;
        let mut chosen_sustained = best_sustained;
        let mut chosen_windows = best_windows;
        let mut chosen_span = best_span;
        let mut octave_corrected = false;

        let half_bpm = best_bpm * 0.5;
        if half_bpm >= MIN_BPM {
            let (h_raw, h_mean, h_win, h_span, h_sust) = self.sustained_cluster_evidence(half_bpm);
            if h_raw > 0.0
                && best_sustained < OCTAVE_DOUBLE_CLEAR_FACTOR * h_sust
                && !(h_mean < HEARTLAND_MIN_BPM
                    && track_has_triplet_subdivisions(&self.track_onsets, h_mean))
            {
                chosen_bpm = h_mean;
                chosen_raw = h_raw;
                chosen_sustained = h_sust;
                chosen_windows = h_win;
                chosen_span = h_span;
                octave_corrected = true;
            }
        }

        let family_share = self.octave_family_vote(chosen_bpm) / self.total_votes;
        let recurring_ok = chosen_windows >= 2
            && chosen_raw >= BEST_EFFORT_MIN_RECURRING_VOTE
            && family_share >= BEST_EFFORT_MIN_FAMILY_SHARE;
        let burst_ok = chosen_raw >= BEST_EFFORT_MIN_SINGLE_BURST_VOTE
            && family_share >= BEST_EFFORT_MIN_SINGLE_BURST_SHARE;

        if !recurring_ok && !burst_ok {
            return None;
        }

        // Inherit track-level accent-grid metrical-level arbitration.
        let arb_ratio = self.arbitrate_level_ratio(chosen_bpm);
        let final_bpm = (chosen_bpm * arb_ratio).clamp(MIN_BPM, MAX_BPM);
        let final_oct = octave_corrected || (arb_ratio - 1.0).abs() > 1e-6;

        // Honest sub-lock confidence: strictly below MIN_CONFIDENCE (0.55).
        let strength = (chosen_sustained / (MIN_INITIAL_LOCK_VOTE * 2.0)).clamp(0.0, 1.0);
        let share_factor = family_share.clamp(0.30, 1.0);
        let conf_val = (0.15 + 0.39 * strength * share_factor) as f32;
        let confidence = Confidence::new(conf_val.min(MIN_CONFIDENCE - 0.01));

        Some(TempoReadout::BestEffort(BestEffortEstimate {
            bpm: final_bpm,
            confidence,
            octave_corrected: final_oct,
            recurring_windows: chosen_windows,
            agreement_span_s: chosen_span,
        }))
    }

    /// Raw estimate from the underlying sliding-window tracker.
    pub fn window_estimate(&self) -> Option<TempoEstimate> {
        self.tracker.estimate()
    }

    /// Raw estimate from the underlying dynamic-programming beat tracker.
    pub fn dp_estimate(&self) -> Option<TempoEstimate> {
        self.dp_tracker.estimate()
    }

    fn record_track_onset(&mut self, onset: Onset) {
        self.record_arb_onset(onset);
        if let Some(last) = self.track_onsets.back_mut() {
            if onset.at < last.at {
                return;
            }
            if onset.at - last.at < ALL_LANE_MERGE_SECONDS {
                if onset.strength > last.strength {
                    last.strength = onset.strength;
                }
                return;
            }
        }
        if self.track_onsets.len() == MAX_TRACK_ONSETS {
            self.track_onsets.pop_front();
        }
        self.track_onsets.push_back(onset);
    }

    fn record_arb_onset(&mut self, onset: Onset) {
        let low_lane = if onset.lane == 0 { onset.strength } else { 0.0 };
        let mid_lane = if onset.lane == 1 { onset.strength } else { 0.0 };
        if let Some(last) = self.arb_onsets.back_mut() {
            if (onset.at - last.at).abs() < ALL_LANE_MERGE_SECONDS {
                if onset.strength > last.strength {
                    last.strength = onset.strength;
                }
                if low_lane > last.low_lane {
                    last.low_lane = low_lane;
                }
                if mid_lane > last.mid_lane {
                    last.mid_lane = mid_lane;
                }
                return;
            }
            if onset.at < last.at {
                return;
            }
        }
        if self.arb_onsets.len() == MAX_ARBITRATION_ONSETS {
            self.arb_onsets.pop_front();
        }
        self.arb_onsets.push_back(ArbOnset {
            at: onset.at,
            strength: onset.strength,
            low_lane,
            mid_lane,
        });
    }

    fn record_arb_frame(&mut self, frame: &AnalysisFrame) {
        if let Some(last) = self.arb_frames.back_mut() {
            if frame.at < last.at {
                return;
            }
            if (frame.at - last.at).abs() <= 1e-9 {
                last.low = last.low.max(frame.bands[0]);
                last.mid = last.mid.max(frame.bands[1]);
                return;
            }
        }
        if self.arb_frames.len() == MAX_ARBITRATION_FRAMES {
            self.arb_frames.pop_front();
        }
        self.arb_frames.push_back(ArbBandFrame {
            at: frame.at,
            low: frame.bands[0],
            mid: frame.bands[1],
        });
    }

    /// Feed one analysis frame into the window tracker and update the
    /// track-level decision.
    pub fn push(&mut self, frame: &AnalysisFrame) {
        if self.first_frame_at.is_none() {
            self.first_frame_at = Some(frame.at);
        }
        let dt = match self.last_frame_at {
            Some(prev) if frame.at > prev => (frame.at - prev).min(MAX_FRAME_DT),
            Some(_) => DEFAULT_FRAME_DT,
            None => DEFAULT_FRAME_DT,
        };
        if self.last_frame_at.is_none_or(|prev| frame.at >= prev) {
            self.last_frame_at = Some(frame.at);
        }

        self.record_arb_frame(frame);
        for &onset in &frame.onsets {
            self.record_track_onset(onset);
        }

        self.tracker.push(frame);
        self.dp_tracker.push(frame);

        let proposal = combine_path_proposals(
            self.tracker.estimate(),
            self.dp_tracker.estimate(),
            self.locked,
        );
        let Some(est) = proposal else {
            // Breakdown / dropout hysteresis (or disputed sub-threshold window
            // proposal): hold the established track tempo and gently decay any
            // uncommitted challenger.
            if let Some(ch) = self.challenger.as_mut() {
                let decay = (-dt / 2.0).exp();
                ch.duration *= decay;
                ch.vote *= decay;
                if ch.duration < 0.05 {
                    self.challenger = None;
                }
            }
            self.maybe_refresh_level_arbitration(frame.at);
            return;
        };

        let vote_weight = f64::from(est.confidence.score()) * dt;
        self.deposit_vote(est.bpm, vote_weight);
        self.record_agreement_observation(est.bpm, frame.at);

        let prev_locked_bpm = self.locked.map(|l| l.bpm);
        match self.locked {
            None => self.try_initial_lock(est),
            Some(cur) => self.update_locked(cur, est, dt, vote_weight),
        }

        // Reset level arbitration whenever `self.locked` switches period by
        // more than drift tolerance (including octave or metrical switches, so
        // an old arbitration multiplier is never double-applied to a newly
        // switched lock).
        if let (Some(prev), Some(now_l)) = (prev_locked_bpm, self.locked) {
            let rel = (now_l.bpm - prev).abs() / prev.max(1.0);
            if rel > DRIFT_TRACK_TOLERANCE {
                let is_relation = is_metrical_relation(now_l.bpm, prev)
                    || (now_l.bpm - prev * 2.0).abs() / (prev * 2.0) <= METRICAL_REL_TOLERANCE
                    || (now_l.bpm - prev * 0.5).abs() / (prev * 0.5) <= METRICAL_REL_TOLERANCE;
                if !is_relation {
                    self.section_start_at = frame.at;
                }
                self.arbitrated_ratio = 1.0;
                self.last_arbitrated_at = None;
            }
        }
        self.maybe_refresh_level_arbitration(frame.at);
    }

    /// Reset all window, DP, and track-level state (new track).
    pub fn reset(&mut self) {
        self.tracker.reset();
        self.dp_tracker.reset();
        self.first_frame_at = None;
        self.last_frame_at = None;
        self.votes = [0.0; HIST_BINS];
        self.total_votes = 0.0;
        self.seen_buckets = [0; HIST_BINS];
        self.first_seen_at = [f32::NAN; HIST_BINS];
        self.last_seen_at = [f32::NAN; HIST_BINS];
        self.track_onsets.clear();
        self.arb_onsets.clear();
        self.arb_frames.clear();
        self.locked = None;
        self.challenger = None;
        self.arbitrated_ratio = 1.0;
        self.last_arbitrated_at = None;
        self.section_start_at = 0.0;
    }

    fn maybe_refresh_level_arbitration(&mut self, now: Seconds) {
        let Some(base) = self.locked else {
            return;
        };
        if let Some(last) = self.last_arbitrated_at {
            if now - last < LEVEL_ARBITRATION_REFRESH_SECONDS {
                return;
            }
        }
        self.last_arbitrated_at = Some(now);
        self.arbitrated_ratio = self.arbitrate_level_ratio(base.bpm);
    }

    /// Arbitrate metrical level within `{×1/3, ×1/2, ×2/3, ×1, ×3/2, ×2, ×3}`
    /// against the track's onset and band-attack record using shift-invariant,
    /// phase-aligned accent-grid fit multiplied by bar-phase / downbeat
    /// explanation at `self.meter`.
    ///
    /// Returns the winning multiplier (`1.0` when no rival beats the incumbent
    /// by at least `LEVEL_ARBITRATION_DECISIVE_RATIO`).
    fn arbitrate_level_ratio(&self, base_bpm: f64) -> f64 {
        let first_idx = self
            .arb_onsets
            .iter()
            .position(|o| o.at >= self.section_start_at)
            .unwrap_or(self.arb_onsets.len());
        let count = self.arb_onsets.len().saturating_sub(first_idx);
        if count < LEVEL_ARBITRATION_MIN_ONSETS {
            return 1.0;
        }
        let span = self.arb_onsets.back().unwrap().at - self.arb_onsets[first_idx].at;
        if span < LEVEL_ARBITRATION_MIN_SPAN_SECONDS {
            return 1.0;
        }

        let meter = self.meter.beats_per_bar as usize;
        let frames_slice: Vec<ArbBandFrame> = self
            .arb_frames
            .iter()
            .skip_while(|f| f.at < self.section_start_at - 0.25)
            .copied()
            .collect();
        let scores = track_metrical_family_scores_aligned(
            &self.arb_onsets,
            first_idx,
            &frames_slice,
            base_bpm,
            meter,
        );

        // Index 3 corresponds to ratio = 1.0 (the incumbent).
        let base_score = bar_aligned_level_score(&scores[3], 3, meter);
        if base_score <= 1e-6 {
            return 1.0;
        }

        let mut best_ratio = 1.0_f64;
        let mut best_score = base_score;

        for (idx, &ratio) in LEVEL_ARBITRATION_RATIOS.iter().enumerate() {
            if idx == 3 || !scores[idx].valid {
                continue;
            }
            let cand_bpm = base_bpm * ratio;
            if !(MIN_BPM..=MAX_BPM).contains(&cand_bpm) {
                continue;
            }
            if ratio < 1.0 && cand_bpm < LEVEL_ARBITRATION_MIN_SLOW_BPM {
                continue;
            }
            if ratio > 1.0 && cand_bpm > LEVEL_ARBITRATION_MAX_FAST_BPM {
                continue;
            }
            // Existing compound/triplet bar guard: do not halve into a
            // sub-heartland triplet bar (e.g. 6/8 at 120 -> 60 BPM).
            if (ratio - 0.5).abs() < 1e-6
                && cand_bpm < HEARTLAND_MIN_BPM
                && track_has_triplet_subdivisions(&self.arb_onsets, cand_bpm)
            {
                continue;
            }

            if ratio > 1.0 {
                let is_triplet = matches!(idx, 4 | 6);
                let dlm_gain = (scores[idx].dlm_r2_half - scores[3].dlm_r2_half)
                    .max(scores[idx].dlm_r2_bar - scores[3].dlm_r2_bar);
                let eo_ok = scores[idx].eo >= LEVEL_ARBITRATION_FAST_EO_MIN
                    || (!is_triplet
                        && scores[idx].eo >= LEVEL_ARBITRATION_FAST_EO_FLOOR_WITH_ANTI
                        && scores[idx].anti_eo >= LEVEL_ARBITRATION_FAST_ANTI_EO_MIN
                        && dlm_gain >= LEVEL_ARBITRATION_FAST_DLM_GAIN_MIN);
                if !eo_ok {
                    continue;
                }
            }

            let cand_score = bar_aligned_level_score(&scores[idx], idx, meter);
            if cand_score > best_score {
                best_score = cand_score;
                best_ratio = ratio;
            }
        }

        if (best_ratio - 1.0).abs() > 1e-6
            && best_score >= base_score * LEVEL_ARBITRATION_DECISIVE_RATIO
        {
            best_ratio
        } else {
            1.0
        }
    }

    fn record_agreement_observation(&mut self, bpm: f64, at: Seconds) {
        let bin = ((bpm.clamp(MIN_BPM, MAX_BPM) - MIN_BPM) / HIST_STEP_BPM).round() as usize;
        let bin = bin.min(HIST_BINS - 1);
        let origin = self.first_frame_at.unwrap_or(at);
        let elapsed = (at - origin).max(0.0);
        let bucket = ((elapsed / AGREEMENT_BUCKET_SECONDS).floor() as u32).min(63);
        self.seen_buckets[bin] |= 1_u64 << bucket;
        let at_f32 = at as f32;
        if self.first_seen_at[bin].is_nan() || at_f32 < self.first_seen_at[bin] {
            self.first_seen_at[bin] = at_f32;
        }
        if self.last_seen_at[bin].is_nan() || at_f32 > self.last_seen_at[bin] {
            self.last_seen_at[bin] = at_f32;
        }
    }

    /// Compute `(raw_vote, mean_bpm, recurring_windows, span_s, sustained_score)`
    /// for the cluster within `±VOTE_CLUSTER_RADIUS_BPM` of `center_bpm`.
    fn sustained_cluster_evidence(&self, center_bpm: f64) -> (f64, f64, u32, Seconds, f64) {
        let (raw_vote, mean_bpm) = self.cluster_vote(center_bpm);
        if raw_vote <= 0.0 || !(MIN_BPM..=MAX_BPM).contains(&center_bpm) {
            return (0.0, center_bpm, 0, 0.0, 0.0);
        }
        let lo = ((center_bpm - VOTE_CLUSTER_RADIUS_BPM - MIN_BPM) / HIST_STEP_BPM)
            .floor()
            .max(0.0) as usize;
        let hi = ((center_bpm + VOTE_CLUSTER_RADIUS_BPM - MIN_BPM) / HIST_STEP_BPM)
            .ceil()
            .min((HIST_BINS - 1) as f64) as usize;

        let mut mask = 0_u64;
        let mut min_first = f64::INFINITY;
        let mut max_last = f64::NEG_INFINITY;
        for idx in lo..=hi {
            mask |= self.seen_buckets[idx];
            let f = self.first_seen_at[idx];
            if !f.is_nan() {
                min_first = min_first.min(f64::from(f));
            }
            let l = self.last_seen_at[idx];
            if !l.is_nan() {
                max_last = max_last.max(f64::from(l));
            }
        }
        let recurring_windows = mask.count_ones();
        let span_s = if min_first.is_finite() && max_last.is_finite() && max_last >= min_first {
            max_last - min_first
        } else {
            0.0
        };
        let extra_windows = (recurring_windows.saturating_sub(1) as f64)
            .min(SUSTAINED_RECURRENCE_MAX_EXTRA);
        let recurrence_mult = 1.0 + SUSTAINED_RECURRENCE_STEP * extra_windows;
        let span_mult = 1.0 + SUSTAINED_SPAN_STEP_PER_10S * (span_s / 10.0).min(SUSTAINED_SPAN_MAX_UNITS);
        let sustained_score = raw_vote * recurrence_mult * span_mult;
        (raw_vote, mean_bpm, recurring_windows, span_s, sustained_score)
    }

    fn deposit_vote(&mut self, bpm: f64, weight: f64) {
        let center = (bpm.clamp(MIN_BPM, MAX_BPM) - MIN_BPM) / HIST_STEP_BPM;
        let base = center.round() as isize;
        let mut kernels = [(0_usize, 0.0_f64); 5];
        let mut count = 0_usize;
        let mut kernel_sum = 0.0_f64;
        for offset in -2_isize..=2_isize {
            let idx = base + offset;
            if (0..HIST_BINS as isize).contains(&idx) {
                let dist = (center - idx as f64).abs();
                let kernel = (1.0 - dist / 2.5).max(0.0);
                if kernel > 0.0 {
                    kernels[count] = (idx as usize, kernel);
                    count += 1;
                    kernel_sum += kernel;
                }
            }
        }
        if kernel_sum > 0.0 {
            let scale = weight / kernel_sum;
            for &(idx, k) in &kernels[..count] {
                self.votes[idx] += k * scale;
            }
            self.total_votes += weight;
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

    /// Total vote held by `center_bpm` plus its non-overlapping half/double
    /// octave clusters (used to distinguish genuine octave-split grooves from
    /// diffuse rubato scatter across unrelated BPMs).
    fn octave_family_vote(&self, center_bpm: f64) -> f64 {
        let mut sum = self.cluster_vote(center_bpm).0;
        let half = center_bpm * 0.5;
        if half >= MIN_BPM && (center_bpm - half) > 2.0 * VOTE_CLUSTER_RADIUS_BPM {
            sum += self.cluster_vote(half).0;
        }
        let double = center_bpm * 2.0;
        if double <= MAX_BPM && (double - center_bpm) > 2.0 * VOTE_CLUSTER_RADIUS_BPM {
            sum += self.cluster_vote(double).0;
        }
        sum
    }

    /// Track-level strength-weighted on-beat accent-grid score at `bpm`,
    /// aggregated across 10-second chunks of `self.track_onsets`.
    fn accent_grid_evidence(&self, bpm: f64) -> f64 {
        track_accent_grid_score(&self.track_onsets, bpm)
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
        // the double is not at least 1.5x stronger, prefer the slower period
        // (unless the slower period is a sub-heartland triplet bar).
        let half_bpm = mean_bpm * 0.5;
        if half_bpm >= MIN_BPM {
            let (half_vote, half_mean) = self.cluster_vote(half_bpm);
            if half_vote > 0.0
                && peak_vote < OCTAVE_DOUBLE_CLEAR_FACTOR * half_vote
                && !(half_mean < HEARTLAND_MIN_BPM
                    && track_has_triplet_subdivisions(&self.track_onsets, half_mean))
            {
                return Some((half_mean, half_vote, true));
            }
        }

        Some((mean_bpm, peak_vote, false))
    }

    fn try_initial_lock(&mut self, est: TempoEstimate) {
        let Some((cand_bpm, cand_vote, bias_folded)) = self.leading_vote_candidate() else {
            return;
        };
        if cand_vote < MIN_INITIAL_LOCK_VOTE {
            return;
        }
        let family_share = if self.total_votes > 1e-9 {
            self.octave_family_vote(cand_bpm) / self.total_votes
        } else {
            0.0
        };
        if family_share < MIN_INITIAL_LOCK_SHARE {
            return;
        }
        self.locked = Some(TempoEstimate {
            bpm: cand_bpm.clamp(MIN_BPM, MAX_BPM),
            confidence: est.confidence,
            octave_corrected: est.octave_corrected || bias_folded,
        });
        self.challenger = None;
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
        let is_double_of_locked =
            (ch.bpm - cur.bpm * 2.0).abs() / (cur.bpm * 2.0) <= METRICAL_REL_TOLERANCE;
        let is_half_of_locked =
            (ch.bpm - cur.bpm * 0.5).abs() / (cur.bpm * 0.5) <= METRICAL_REL_TOLERANCE;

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
            // Do not halve a heartland tempo into a sub-heartland triplet bar
            // (e.g. halving ~120 BPM into a 60 BPM 3-beat bar).
            if ch.bpm < HEARTLAND_MIN_BPM
                && track_has_triplet_subdivisions(&self.track_onsets, ch.bpm)
            {
                return;
            }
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

        // Metrical relation checks (×3/2, ×2/3, ×4/3, ×3/4): a candidate at a
        // dotted or triplet relation may ONLY replace the incumbent when its
        // track-level accent-grid evidence is decisively stronger
        // (>= METRICAL_ACCENT_DECISIVE_RATIO).
        if is_metrical_relation(ch.bpm, cur.bpm) {
            let (cur_vote, _) = self.cluster_vote(cur.bpm);
            let (cand_vote, cand_mean) = self.cluster_vote(ch.bpm);
            if ch.duration >= ACTIVE_OVERTHROW_MIN_SECONDS
                && cand_vote >= METRICAL_REPLACE_MIN_VOTE
                && cand_vote >= cur_vote * METRICAL_REPLACE_MIN_VOTE_RATIO
            {
                let cur_accent = self.accent_grid_evidence(cur.bpm);
                let cand_accent = self.accent_grid_evidence(cand_mean);
                if cur_accent > 1e-6 && cand_accent >= cur_accent * METRICAL_ACCENT_DECISIVE_RATIO {
                    let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
                    self.locked = Some(TempoEstimate {
                        bpm: cand_mean.clamp(MIN_BPM, MAX_BPM),
                        confidence: Confidence::new(mean_conf.max(MIN_CONFIDENCE)),
                        octave_corrected: ch.octave_corrected,
                    });
                    self.challenger = None;
                }
            }
            return;
        }

        // Cumulative vote-leader or accent-backed overthrow: when a non-octave,
        // non-metrical tempo arrives across multiple sections and either
        // decisively outvotes a weak early lock (1.5x) OR leads in cumulative
        // votes with decisively stronger track-level accent-grid alignment
        // (>= 1.25x), promote the track-level leader without requiring one
        // unbroken 4 s burst.
        let (cur_vote, _) = self.cluster_vote(cur.bpm);
        let (cand_vote, cand_mean) = self.cluster_vote(ch.bpm);
        if ch.duration >= ACTIVE_OVERTHROW_MIN_SECONDS {
            let vote_leader = cand_vote >= VOTE_OVERTHROW_MIN_VOTE
                && cand_vote >= cur_vote * VOTE_OVERTHROW_FACTOR;
            let accent_leader =
                cand_vote >= METRICAL_REPLACE_MIN_VOTE && cand_vote >= cur_vote && {
                    let cur_accent = self.accent_grid_evidence(cur.bpm);
                    let cand_accent = self.accent_grid_evidence(cand_mean);
                    cur_accent > 1e-6 && cand_accent >= cur_accent * METRICAL_ACCENT_DECISIVE_RATIO
                };
            if vote_leader || accent_leader {
                let mean_conf = (ch.vote / ch.duration.max(1e-6)) as f32;
                self.locked = Some(TempoEstimate {
                    bpm: cand_mean.clamp(MIN_BPM, MAX_BPM),
                    confidence: Confidence::new(mean_conf.max(MIN_CONFIDENCE)),
                    octave_corrected: ch.octave_corrected,
                });
                self.challenger = None;
                return;
            }
        }

        // Genuine mid-track tempo change (non-octave, non-metrical): switch
        // once sustained.
        let sustained_high_conf =
            ch.duration >= TEMPO_CHANGE_MIN_SECONDS && ch.vote >= TEMPO_CHANGE_MIN_VOTE;
        let sustained_long = ch.duration >= TEMPO_CHANGE_MIN_SECONDS * 1.5;

        if sustained_high_conf || sustained_long {
            // Decay stale section votes so the new tempo becomes the baseline.
            for v in &mut self.votes {
                *v *= 0.25;
            }
            self.total_votes *= 0.25;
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

/// True when `candidate_bpm` stands in a dotted or triplet metrical relation
/// (`×3/2`, `×2/3`, `×4/3`, `×3/4`) to `incumbent_bpm`.
fn is_metrical_relation(candidate_bpm: f64, incumbent_bpm: f64) -> bool {
    if incumbent_bpm <= 0.0 {
        return false;
    }
    let ratio = candidate_bpm / incumbent_bpm;
    METRICAL_RATIOS
        .iter()
        .any(|&r| (ratio - r).abs() / r <= METRICAL_REL_TOLERANCE)
}

/// Unbiased 1D Adjusted R² of `seq` explained by a repeating period-`p`
/// template anchored at beat indices `k_min..k_min + seq.len()`.
///
/// Requires `p >= 2` and at least two complete cycles (`seq.len() >= 2 * p`) so
/// small-sample variance cannot inflate short chunks. Has exact zero expected
/// value on white noise and is strictly invariant to cyclic beat shifts
/// (arbitrary time offsets).
fn adj_r2_1d(seq: &[f64], k_min: i64, p: usize) -> f64 {
    let n = seq.len();
    if p < 2 || n < p * 2 {
        return 0.0;
    }
    let mean = seq.iter().sum::<f64>() / (n as f64);
    let mut ss_tot = 0.0_f64;
    for &x in seq {
        let d = x - mean;
        ss_tot += d * d;
    }
    if ss_tot <= 1e-12 {
        return 0.0;
    }
    let mut g_sum = vec![0.0_f64; p];
    let mut g_cnt = vec![0.0_f64; p];
    for (si, &x) in seq.iter().enumerate() {
        let b = (k_min + si as i64).rem_euclid(p as i64) as usize;
        g_sum[b] += x - mean;
        g_cnt[b] += 1.0;
    }
    let mut ss_bet = 0.0_f64;
    for (&s, &c) in g_sum.iter().zip(g_cnt.iter()) {
        if c > 0.0 {
            let mu = s / c;
            ss_bet += c * mu * mu;
        }
    }
    let r2 = (ss_bet / ss_tot).clamp(0.0, 1.0);
    1.0 - (1.0 - r2) * ((n - 1) as f64 / (n - p) as f64)
}

#[derive(Debug, Clone, Copy, Default)]
struct LevelBarScore {
    valid: bool,
    /// Round 1 clutter-invariant accent-grid geometric mean `sqrt(Recall * Occupancy)`.
    r1: f64,
    /// Shift-invariant even/odd onset strength symmetry (`min / max`).
    eo: f64,
    /// Anti-phase low/mid attack signature (`mid_odd_share * low_drop_on_odd`).
    anti_eo: f64,
    /// Downbeat occupancy at the strongest bar phase `b*` in `0..M`.
    db_occ: f64,
    /// Scalar onset Adjusted R² at half-bar (`M/2`), bar (`M`), and double-bar (`2M`).
    on_r2_half: f64,
    on_r2_bar: f64,
    on_r2_double: f64,
    /// Transient low-vs-mid attack contrast Adjusted R² at `M/2`, `M`, and `2M`.
    dlm_r2_half: f64,
    dlm_r2_bar: f64,
    dlm_r2_double: f64,
}

/// Combine Round 1 accent-grid fit `r1` with Round 2 bar-phase / downbeat
/// evidence at configured `meter` (`beats_per_bar`).
///
/// Triplet-family meter-compatibility rule (`idx` in `{0, 2, 4, 6}` = `{×1/3,
/// ×2/3, ×3/2, ×3}`):
/// - Every ratio receives bar-phase downbeat occupancy (`db_occ`) and scalar
///   onset bar-vs-half-bar recurrence (`on_ex`).
/// - Spectral low-vs-mid bar contrast (`spec_bar` / `pen_spec_2b`) is credited
///   to triplet ratios **only when `3 | meter`** (e.g. 3/4, 6/8, 9/8, 12/8).
///   When `3 ∤ meter` (e.g. 4/4), a `×2/3` candidate (`1.5 × P`) mathematically
///   aliases a 2-beat kick-snare groove onto `[Kick, crack, Snare, crack]` over
///   4 beats (`4 × 1.5 P = 6 P`), yielding an artificial `R² = 1.0` with half
///   its beats empty. Suppressing spectral contrast where `3 ∤ meter` avoids
///   forcing false symmetry across incompatible meters.
fn bar_aligned_level_score(c: &LevelBarScore, idx: usize, meter: usize) -> f64 {
    if meter < 2 {
        return c.r1;
    }
    let is_triplet = matches!(idx, 0 | 2 | 4 | 6);
    let spec_ok = !is_triplet || meter.is_multiple_of(3);
    let has_half = meter >= 4 && meter.is_multiple_of(2);

    let spec_bar = if spec_ok {
        if has_half {
            c.dlm_r2_half.clamp(0.0, 1.0)
        } else {
            c.dlm_r2_bar.clamp(0.0, 1.0)
        }
    } else {
        0.0
    };
    let on_ex = if has_half {
        (c.on_r2_bar - c.on_r2_half).clamp(0.0, 1.0)
    } else {
        c.on_r2_bar.clamp(0.0, 1.0)
    };
    let pen_on_2b = if !is_triplet {
        (c.on_r2_double - c.on_r2_bar).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pen_spec_2b = if spec_ok {
        (c.dlm_r2_double - c.dlm_r2_bar).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let mult = (1.0
        + LEVEL_ARBITRATION_BAR_SPEC_WEIGHT * spec_bar
        + LEVEL_ARBITRATION_BAR_ONSET_WEIGHT * on_ex
        + LEVEL_ARBITRATION_DOWNBEAT_OCC_WEIGHT * c.db_occ
        - LEVEL_ARBITRATION_DOUBLE_BAR_ONSET_PENALTY * pen_on_2b
        - LEVEL_ARBITRATION_DOUBLE_BAR_SPEC_PENALTY * pen_spec_2b)
        .max(0.1);
    c.r1 * mult
}

struct ChunkGridEval {
    on_w: f64,
    hit_slots: f64,
    total_slots: f64,
    eo_min: f64,
    eo_max: f64,
    k_min: i64,
    slots: Vec<f64>,
    low_lanes: Vec<f64>,
    mid_lanes: Vec<f64>,
}

/// Evaluate one chunk of `onsets[chunk_start..chunk_end]` against a specific
/// `(period, phi_anchor)` beat grid, returning per-slot accent and lane peaks
/// alongside Round 1 totals.
///
/// Anchoring beat index `k = 0` directly at `phi_anchor` (without reducing
/// modulo `period`) and returning per-chunk `(min(even, odd), max(even, odd))`
/// guarantees exact time-shift invariance with no cross-chunk parity swaps.
fn eval_chunk_grid(
    onsets: &VecDeque<ArbOnset>,
    chunk_start: usize,
    chunk_end: usize,
    period: Seconds,
    phi_anchor: Seconds,
    ref_w: f64,
) -> ChunkGridEval {
    let t_start = onsets[chunk_start].at;
    let t_end = onsets[chunk_end - 1].at;
    let tol = arbitration_tol_cycles(period);
    let k_min = ((t_start - phi_anchor) / period).floor() as i64;
    let k_max = ((t_end - phi_anchor) / period).ceil() as i64;
    let n_slots = (k_max - k_min + 1).max(1) as usize;
    let mut slot_best = vec![0.0_f64; n_slots];
    let mut low_lanes = vec![0.0_f64; n_slots];
    let mut mid_lanes = vec![0.0_f64; n_slots];

    let mut on_w = 0.0_f64;
    let mut even_w = 0.0_f64;
    let mut odd_w = 0.0_f64;

    for &o in onsets.range(chunk_start..chunk_end) {
        let w = f64::from(o.strength).max(0.05);
        let rel = (o.at - phi_anchor) / period;
        let k = rel.round() as i64;
        let d = (rel - k as f64).abs();
        if d <= tol {
            let fade = 1.0 - 0.5 * d / tol;
            let contrib = w * fade;
            on_w += contrib;
            if k.rem_euclid(2) == 0 {
                even_w += contrib;
            } else {
                odd_w += contrib;
            }
            let si = (k - k_min) as isize;
            if si >= 0 && (si as usize) < n_slots {
                let s = si as usize;
                if contrib > slot_best[s] {
                    slot_best[s] = contrib;
                }
                let lo = f64::from(o.low_lane) * fade;
                let mi = f64::from(o.mid_lane) * fade;
                if lo > low_lanes[s] {
                    low_lanes[s] = lo;
                }
                if mi > mid_lanes[s] {
                    mid_lanes[s] = mi;
                }
            }
        }
    }

    let slot_thresh = ref_w * 0.25;
    let hit_slots = slot_best.iter().filter(|&&sb| sb >= slot_thresh).count() as f64;
    ChunkGridEval {
        on_w,
        hit_slots,
        total_slots: n_slots as f64,
        eo_min: even_w.min(odd_w),
        eo_max: even_w.max(odd_w),
        k_min,
        slots: slot_best,
        low_lanes,
        mid_lanes,
    }
}

/// Score all 7 metrical levels in [`LEVEL_ARBITRATION_RATIOS`] against
/// `onsets[first_idx..]` and `frames` in a single 10-second chunked pass, with
/// every rival grid **phase-aligned to the chunk's established incumbent grid
/// phase** `phi_1`:
///
/// - For `×2`, `×3`: anchored directly at `phi_1` (every incumbent beat sits on
///   an even/aligned beat of the faster grid).
/// - For `×1/2`, `×1/3`, `×3/2`, `×2/3`: selects the strongest phase-aligned
///   sub-grid anchored at `phi_1 + m * P_base` (`m = 0..2` or `0..3`) so rival
///   levels cannot slide off-grid onto random syncopations or fills.
/// - Round 1 base: `r1 = sqrt(Recall * Occupancy)` (clutter-invariant geometric
///   mean with equal 50/50 elasticity).
/// - Round 2 bar-phase terms at configured `meter`: best bar phase `b*`
///   downbeat occupancy, unbiased Adjusted R² recurrence of scalar onsets and
///   transient low-vs-mid attacks at half-bar (`M/2`), bar (`M`), and
///   double-bar (`2M`), plus shift-invariant anti-phase attack contrast.
///   Falls back cleanly to coalesced low/mid onset lanes when band frames are
///   absent (e.g. onset-only hosts or synthetic unit tests).
fn track_metrical_family_scores_aligned(
    onsets: &VecDeque<ArbOnset>,
    first_idx: usize,
    frames: &[ArbBandFrame],
    base_bpm: f64,
    meter: usize,
) -> [LevelBarScore; 7] {
    let mut out = [LevelBarScore::default(); 7];
    let len = onsets.len();
    if len.saturating_sub(first_idx) < MIN_ONSETS || !(MIN_BPM..=MAX_BPM).contains(&base_bpm) {
        return out;
    }

    let base_period = 60.0 / base_bpm;
    let half_p = if meter >= 4 && meter.is_multiple_of(2) {
        meter / 2
    } else {
        0
    };
    // Per-ratio Round 1 accumulators: [total_w, on_w, hit_slots, total_slots, eo_min, eo_max]
    let mut r1_acc = [[0.0_f64; 6]; 7];
    let mut bw_sum = [0.0_f64; 7];
    let mut fw_sum = [0.0_f64; 7];
    let mut bar_acc = [LevelBarScore::default(); 7];

    let mut chunk_start = first_idx;
    while chunk_start < len {
        let t0 = onsets[chunk_start].at;
        let mut chunk_end = chunk_start + 1;
        while chunk_end < len && onsets[chunk_end].at - t0 < ACCENT_CHUNK_SECONDS {
            chunk_end += 1;
        }
        let chunk_len = chunk_end - chunk_start;
        if chunk_len >= MIN_ONSETS {
            let mut ws = Vec::with_capacity(chunk_len);
            let mut chunk_total_w = 0.0_f64;
            for &o in onsets.range(chunk_start..chunk_end) {
                let w = f64::from(o.strength).max(0.05);
                ws.push(w);
                chunk_total_w += w;
            }
            ws.sort_by(|a, b| a.total_cmp(b));
            let ref_w = ws[(ws.len() * 3) / 4].max(0.10);

            // Establish the incumbent grid phase once per chunk.
            let phi1 = find_best_phase_range(onsets, chunk_start, chunk_end, base_period);
            let ts = onsets[chunk_start].at;
            let te = onsets[chunk_end - 1].at;

            let f_lo = frames.partition_point(|f| f.at < ts - 0.25);
            let f_hi = frames.partition_point(|f| f.at <= te + 0.25);
            let chunk_has_frames = f_hi > f_lo + 4
                && frames[f_lo].at <= ts + 0.5
                && frames[f_hi - 1].at >= te - 0.5
                && frames[f_lo..f_hi]
                    .iter()
                    .any(|f| f.low > 1e-6 || f.mid > 1e-6);

            for (r_idx, &ratio) in LEVEL_ARBITRATION_RATIOS.iter().enumerate() {
                let cand_bpm = base_bpm * ratio;
                if !(MIN_BPM..=MAX_BPM).contains(&cand_bpm) {
                    continue;
                }
                let cper = 60.0 / cand_bpm;
                // Number of phase-aligned sub-grids rooted at `phi1`:
                //   idx 0 (1/3): 3, idx 1 (1/2): 2, idx 2 (2/3): 3,
                //   idx 3 (1):   1, idx 4 (3/2): 2, idx 5 (2):   1, idx 6 (3): 1
                let sub_count: usize = match r_idx {
                    0 | 2 => 3,
                    1 | 4 => 2,
                    _ => 1,
                };
                let mut best: Option<(usize, ChunkGridEval)> = None;
                for m in 0..sub_count {
                    let ph_anchor = phi1 + (m as f64) * base_period;
                    let res =
                        eval_chunk_grid(onsets, chunk_start, chunk_end, cper, ph_anchor, ref_w);
                    if best.as_ref().is_none_or(|b| res.on_w > b.1.on_w) {
                        best = Some((m, res));
                    }
                }
                let Some((best_m, ev)) = best else {
                    continue;
                };

                r1_acc[r_idx][0] += chunk_total_w;
                r1_acc[r_idx][1] += ev.on_w;
                r1_acc[r_idx][2] += ev.hit_slots;
                r1_acc[r_idx][3] += ev.total_slots;
                r1_acc[r_idx][4] += ev.eo_min;
                r1_acc[r_idx][5] += ev.eo_max;

                // Restrict bar-phase analysis to beat slots inside the chunk's
                // active onset span `[ts - tol*cper, te + tol*cper]` so outer
                // chunk-edge padding cannot inject artificial empty beats.
                let tol = arbitration_tol_cycles(cper);
                let ph_best = phi1 + (best_m as f64) * base_period;
                let bk_min = ((ts - ph_best) / cper - tol).ceil() as i64;
                let bk_max = ((te - ph_best) / cper + tol).floor() as i64;
                let b_lo = (bk_min - ev.k_min).max(0) as usize;
                let b_hi = ((bk_max - ev.k_min + 1).max(0) as usize).min(ev.slots.len());
                let b_len = b_hi.saturating_sub(b_lo);
                if meter < 2 || b_len < meter * 2 {
                    continue;
                }
                let b_k_min = ev.k_min + b_lo as i64;
                let b_slots = &ev.slots[b_lo..b_hi];
                let b_lo_lanes = &ev.low_lanes[b_lo..b_hi];
                let b_mi_lanes = &ev.mid_lanes[b_lo..b_hi];

                // Find best bar phase `b*` in `0..meter` and accumulate
                // downbeat occupancy plus scalar onset recurrence at M/2, M, 2M.
                let slot_thresh = ref_w * 0.25;
                let mut prof_o = vec![0.0_f64; meter];
                let mut prof_hit = vec![0.0_f64; meter];
                let mut prof_cnt = vec![0.0_f64; meter];
                for (si, &val) in b_slots.iter().enumerate() {
                    let b = (b_k_min + si as i64).rem_euclid(meter as i64) as usize;
                    prof_o[b] += val;
                    if val >= slot_thresh {
                        prof_hit[b] += 1.0;
                    }
                    prof_cnt[b] += 1.0;
                }
                for b in 0..meter {
                    if prof_cnt[b] > 0.0 {
                        prof_o[b] /= prof_cnt[b];
                        prof_hit[b] /= prof_cnt[b];
                    }
                }
                let db_b = (0..meter)
                    .max_by(|&a, &b| prof_o[a].total_cmp(&prof_o[b]))
                    .unwrap_or(0);
                let acc = &mut bar_acc[r_idx];
                bw_sum[r_idx] += chunk_total_w;
                acc.db_occ += chunk_total_w * prof_hit[db_b];
                acc.on_r2_half += chunk_total_w * adj_r2_1d(b_slots, b_k_min, half_p);
                acc.on_r2_bar += chunk_total_w * adj_r2_1d(b_slots, b_k_min, meter);
                acc.on_r2_double += chunk_total_w * adj_r2_1d(b_slots, b_k_min, meter * 2);

                // Transient low-vs-mid attack contrast (band frames when
                // available; onset-lane fallback on onset-only streams).
                if chunk_has_frames {
                    let mut raw_dlm = Vec::with_capacity(b_len);
                    let mut f_cur = f_lo;
                    let mut dlm_sum = 0.0_f64;
                    let (mut dlo_e, mut dlo_o, mut dmi_e, mut dmi_o) =
                        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                    for si in 0..b_len {
                        let k = b_k_min + si as i64;
                        let tk = ph_best + (k as f64) * cper;
                        while f_cur < f_hi && frames[f_cur].at < tk - 0.12 {
                            f_cur += 1;
                        }
                        let mut j = f_cur;
                        let (mut plo, mut pmi, mut pn) = (0.0_f64, 0.0_f64, 0.0_f64);
                        let (mut alo, mut ami) = (0.0_f64, 0.0_f64);
                        while j < f_hi && frames[j].at <= tk + 0.08 {
                            let fr = &frames[j];
                            if fr.at < tk - 0.03 {
                                plo += f64::from(fr.low);
                                pmi += f64::from(fr.mid);
                                pn += 1.0;
                            } else {
                                alo = alo.max(f64::from(fr.low));
                                ami = ami.max(f64::from(fr.mid));
                            }
                            j += 1;
                        }
                        let dlo = (alo - if pn > 0.0 { plo / pn } else { 0.0 }).max(0.0);
                        let dmi = (ami - if pn > 0.0 { pmi / pn } else { 0.0 }).max(0.0);
                        raw_dlm.push((dlo, dmi));
                        dlm_sum += dlo + dmi;
                        if k.rem_euclid(2) == 0 {
                            dlo_e += dlo;
                            dmi_e += dmi;
                        } else {
                            dlo_o += dlo;
                            dmi_o += dmi;
                        }
                    }
                    let dlm_scale = (dlm_sum / (b_len as f64)).max(1e-4);
                    let beat_dlm: Vec<f64> = raw_dlm
                        .into_iter()
                        .map(|(dlo, dmi)| (dlo - dmi) / (dlo + dmi + 0.25 * dlm_scale))
                        .collect();
                    let mid_odd_ratio = if dmi_e.max(dmi_o) > 1e-9 {
                        dmi_o / dmi_e.max(dmi_o)
                    } else {
                        0.0
                    };
                    let low_drop_on_odd = if dlo_e > 1e-9 {
                        (1.0 - dlo_o / dlo_e).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    fw_sum[r_idx] += chunk_total_w;
                    acc.anti_eo += chunk_total_w * (mid_odd_ratio * low_drop_on_odd);
                    acc.dlm_r2_half += chunk_total_w * adj_r2_1d(&beat_dlm, b_k_min, half_p);
                    acc.dlm_r2_bar += chunk_total_w * adj_r2_1d(&beat_dlm, b_k_min, meter);
                    acc.dlm_r2_double += chunk_total_w * adj_r2_1d(&beat_dlm, b_k_min, meter * 2);
                } else {
                    let lo_tot: f64 = b_lo_lanes.iter().sum();
                    let mi_tot: f64 = b_mi_lanes.iter().sum();
                    if lo_tot > 1e-6 && mi_tot > 1e-6 {
                        let scale = ((lo_tot + mi_tot) / (b_len as f64)).max(1e-4);
                        let mut beat_dlm = Vec::with_capacity(b_len);
                        let (mut dlo_e, mut dlo_o, mut dmi_e, mut dmi_o) =
                            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
                        for (si, (&dlo, &dmi)) in
                            b_lo_lanes.iter().zip(b_mi_lanes.iter()).enumerate()
                        {
                            beat_dlm.push((dlo - dmi) / (dlo + dmi + 0.25 * scale));
                            if (b_k_min + si as i64).rem_euclid(2) == 0 {
                                dlo_e += dlo;
                                dmi_e += dmi;
                            } else {
                                dlo_o += dlo;
                                dmi_o += dmi;
                            }
                        }
                        let mid_odd_ratio = if dmi_e.max(dmi_o) > 1e-9 {
                            dmi_o / dmi_e.max(dmi_o)
                        } else {
                            0.0
                        };
                        let low_drop_on_odd = if dlo_e > 1e-9 {
                            (1.0 - dlo_o / dlo_e).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        fw_sum[r_idx] += chunk_total_w;
                        acc.anti_eo += chunk_total_w * (mid_odd_ratio * low_drop_on_odd);
                        acc.dlm_r2_half += chunk_total_w * adj_r2_1d(&beat_dlm, b_k_min, half_p);
                        acc.dlm_r2_bar += chunk_total_w * adj_r2_1d(&beat_dlm, b_k_min, meter);
                        acc.dlm_r2_double +=
                            chunk_total_w * adj_r2_1d(&beat_dlm, b_k_min, meter * 2);
                    }
                }
            }
        }
        chunk_start = chunk_end;
    }

    for r_idx in 0..7 {
        let cand_bpm = base_bpm * LEVEL_ARBITRATION_RATIOS[r_idx];
        let [tw, ow, hs, sl, eo_min, eo_max] = r1_acc[r_idx];
        let recall = if tw > 0.0 { ow / tw } else { 0.0 };
        let occ = if sl > 0.0 { hs / sl } else { 0.0 };
        let bw = bw_sum[r_idx].max(1e-9);
        let fw = fw_sum[r_idx].max(1e-9);
        let a = bar_acc[r_idx];
        out[r_idx] = LevelBarScore {
            valid: (MIN_BPM..=MAX_BPM).contains(&cand_bpm) && tw > 0.0,
            r1: (recall * occ).sqrt(),
            eo: if eo_max > 0.0 { eo_min / eo_max } else { 0.0 },
            anti_eo: if fw_sum[r_idx] > 0.0 {
                a.anti_eo / fw
            } else {
                0.0
            },
            db_occ: if bw_sum[r_idx] > 0.0 {
                a.db_occ / bw
            } else {
                0.0
            },
            on_r2_half: if bw_sum[r_idx] > 0.0 {
                a.on_r2_half / bw
            } else {
                0.0
            },
            on_r2_bar: if bw_sum[r_idx] > 0.0 {
                a.on_r2_bar / bw
            } else {
                0.0
            },
            on_r2_double: if bw_sum[r_idx] > 0.0 {
                a.on_r2_double / bw
            } else {
                0.0
            },
            dlm_r2_half: if fw_sum[r_idx] > 0.0 {
                a.dlm_r2_half / fw
            } else {
                0.0
            },
            dlm_r2_bar: if fw_sum[r_idx] > 0.0 {
                a.dlm_r2_bar / fw
            } else {
                0.0
            },
            dlm_r2_double: if fw_sum[r_idx] > 0.0 {
                a.dlm_r2_double / fw
            } else {
                0.0
            },
        };
    }
    out
}

/// Evaluate strength-weighted on-beat accent-grid alignment of `onsets` at
/// `bpm`, partitioned into 10-second chunks so section phase shifts do not wash
/// out real periodicity across long tracks.
fn track_accent_grid_score(onsets: &VecDeque<Onset>, bpm: f64) -> f64 {
    if onsets.len() < MIN_ONSETS || !(MIN_BPM..=MAX_BPM).contains(&bpm) {
        return 0.0;
    }
    let period = 60.0 / bpm;
    let tol = phase_tolerance_cycles(period);
    let mut chunk_start = 0_usize;
    let mut on_beat_sum = 0.0_f64;
    let mut total_sum = 0.0_f64;

    while chunk_start < onsets.len() {
        let t0 = onsets[chunk_start].at;
        let mut chunk_end = chunk_start + 1;
        while chunk_end < onsets.len() && onsets[chunk_end].at - t0 < ACCENT_CHUNK_SECONDS {
            chunk_end += 1;
        }
        if chunk_end - chunk_start >= MIN_ONSETS {
            let phi = find_best_phase_range(onsets, chunk_start, chunk_end, period);
            for &o in onsets.range(chunk_start..chunk_end) {
                let w = f64::from(o.strength).max(0.05);
                total_sum += w;
                let cyc = ((o.at - phi) / period).rem_euclid(1.0);
                let d = cyc.min(1.0 - cyc);
                if d <= tol {
                    on_beat_sum += w * (1.0 - d / tol);
                }
            }
        }
        chunk_start = chunk_end;
    }

    if total_sum > 0.0 {
        on_beat_sum / total_sum
    } else {
        0.0
    }
}

/// True when `onsets` exhibit substantial `1/3` and `2/3` triplet-subdivision
/// strength relative to the on-beat strength at `bpm` (exceeding straight `1/2`
/// offbeats), evaluated in 10-second chunks.
fn track_has_triplet_subdivisions<T: TimedStrength>(onsets: &VecDeque<T>, bpm: f64) -> bool {
    if onsets.len() < MIN_ONSETS || !(MIN_BPM..=MAX_BPM).contains(&bpm) {
        return false;
    }
    let period = 60.0 / bpm;
    let tol = 0.12_f64.min(0.045 / period);
    let mut chunk_start = 0_usize;
    let mut beat_sum = 0.0_f64;
    let mut half_sum = 0.0_f64;
    let mut trip_sum = 0.0_f64;

    while chunk_start < onsets.len() {
        let t0 = onsets[chunk_start].at();
        let mut chunk_end = chunk_start + 1;
        while chunk_end < onsets.len() && onsets[chunk_end].at() - t0 < ACCENT_CHUNK_SECONDS {
            chunk_end += 1;
        }
        if chunk_end - chunk_start >= MIN_ONSETS {
            let phi = find_best_phase_range(onsets, chunk_start, chunk_end, period);
            for o in onsets.range(chunk_start..chunk_end) {
                let w = f64::from(o.strength()).max(0.05);
                let cyc = ((o.at() - phi) / period).rem_euclid(1.0);
                let d_beat = cyc.min(1.0 - cyc);
                if d_beat <= tol {
                    beat_sum += w;
                } else if (cyc - 0.5).abs() <= tol {
                    half_sum += w;
                } else if (cyc - (1.0 / 3.0)).abs() <= tol || (cyc - (2.0 / 3.0)).abs() <= tol {
                    trip_sum += w;
                }
            }
        }
        chunk_start = chunk_end;
    }

    beat_sum > 1e-6 && trip_sum >= TRIPLET_SUB_RATIO_MIN * beat_sum && trip_sum > half_sum
}

/// 24-bin peak phase finder over `onsets[start..end]`.
fn find_best_phase_range<T: TimedStrength>(
    onsets: &VecDeque<T>,
    start: usize,
    end: usize,
    period: f64,
) -> Seconds {
    let mut bins = [0.0_f64; PHASE_BINS];
    for o in onsets.range(start..end) {
        let cyc = (o.at() / period).rem_euclid(1.0);
        let pos = cyc * (PHASE_BINS as f64);
        let center = (pos.round() as usize) % PHASE_BINS;
        let w = f64::from(o.strength()).max(0.05);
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

    let mut sum_sin = 0.0_f64;
    let mut sum_cos = 0.0_f64;
    let mut matched = false;
    for o in onsets.range(start..end) {
        let cyc = (o.at() / period).rem_euclid(1.0);
        let diff = (cyc - coarse_cyc).abs();
        let dist = diff.min(1.0 - diff);
        if dist <= tol {
            let angle = TAU * cyc;
            let w = f64::from(o.strength()).max(0.05);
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

// ---------------------------------------------------------------------------
// Offline full-track two-pass + full-record DP analysis
// ---------------------------------------------------------------------------

/// Self-consistency agreement tolerance (4%, matching Gouyon et al. Acc1).
const FULL_TRACK_AGREE_TOL: f64 = 0.04;

/// Maximum duration (seconds) fed into the full-record Viterbi DP buffer so
/// offline memory stays bounded even on multi-hour DJ recordings.
const DP_FULL_MAX_SECONDS: Seconds = 600.0;

/// Minimum full-record DP rank and autocorrelation floors. Slightly below the
/// 16-second trailing-window floors because evaluating a single continuous path
/// across an entire 30–300 s track naturally averages over quiet intros and
/// breakdowns while integrating 2×–10× more beat cycles.
const DP_FULL_MIN_RANK: f64 = 0.21;
const DP_FULL_MIN_AUTOCORR: f64 = 0.14;

/// Minimum full-record DP confidence required to lock when neither causal
/// streaming pass locked and neither best-effort pass corroborated it.
const DP_FULL_SOLO_MIN_CONF: f32 = 0.61;

/// Confidence excess compression factor applied when forward and backward
/// passes genuinely disagree and full-record DP forms a 2-of-3 majority
/// (strictly lowers confidence below the winning pass and below agreeing locks).
const FULL_TRACK_FWD_BWD_DISAGREE_EXCESS: f32 = 0.45;

/// Confidence downgrade multiplier when one causal pass locks and full-record
/// DP genuinely disagrees (while the opposite causal pass abstained).
const FULL_TRACK_SINGLE_DP_DISAGREE_SCALE: f32 = 0.68;

/// Confidence deduction when forward and backward agree while full-record DP
/// genuinely disagrees (visibly lowers confidence without discarding a verified
/// two-direction agreement).
const FULL_TRACK_DP_DISSENT_DEDUCTION: f32 = 0.04;

/// Confidence downgrade multiplier for an uncorroborated single-direction lock
/// (opposite direction abstained and full-record DP abstained).
const FULL_TRACK_UNCORROBORATED_SCALE: f32 = 0.78;

#[derive(Debug, Clone, Copy)]
struct StreamingPassSummary {
    bpm: f64,
    confidence: f32,
    coverage: f64,
    octave_corrected: bool,
}

fn full_track_bpms_agree(a: f64, b: f64) -> bool {
    let denom = a.max(b).max(1.0);
    (a - b).abs() / denom <= FULL_TRACK_AGREE_TOL
}

fn full_track_bpms_level_related(a: f64, b: f64) -> bool {
    if b <= 0.0 {
        return false;
    }
    let ratio = a / b;
    const RELATIVES: [f64; 8] = [
        1.0 / 3.0,
        0.5,
        2.0 / 3.0,
        0.75,
        4.0 / 3.0,
        1.5,
        2.0,
        3.0,
    ];
    RELATIVES
        .iter()
        .any(|&r| (ratio - r).abs() / r <= FULL_TRACK_AGREE_TOL)
}

fn full_track_bpms_compatible(a: f64, b: f64) -> bool {
    full_track_bpms_agree(a, b) || full_track_bpms_level_related(a, b)
}

fn run_streaming_pass(
    frames: &[AnalysisFrame],
    meter: Meter,
) -> (
    TempoDecision,
    Option<StreamingPassSummary>,
    Option<BestEffortEstimate>,
) {
    let mut decision = TempoDecision::with_meter(meter);
    let mut locked_bpms: Vec<f64> = Vec::new();
    let mut locked_confs: Vec<f32> = Vec::new();
    let mut any_octave_corrected = false;

    for frame in frames {
        decision.push(frame);
        if let Some(base) = decision.base_locked() {
            locked_bpms.push(base.bpm);
            locked_confs.push(base.confidence.score());
            any_octave_corrected |= base.octave_corrected;
        }
    }

    let summary = if locked_bpms.is_empty() {
        None
    } else {
        locked_bpms.sort_by(|a, b| a.total_cmp(b));
        locked_confs.sort_by(|a, b| a.total_cmp(b));
        let bpm = locked_bpms[locked_bpms.len() / 2];
        let confidence = locked_confs[locked_confs.len() / 2];
        let coverage = (locked_bpms.len() as f64) / (frames.len().max(1) as f64);
        Some(StreamingPassSummary {
            bpm,
            confidence,
            coverage,
            octave_corrected: any_octave_corrected,
        })
    };

    let best_effort = if summary.is_none() {
        match decision.best_effort() {
            Some(TempoReadout::BestEffort(be)) => Some(be),
            _ => None,
        }
    } else {
        None
    };

    (decision, summary, best_effort)
}

/// Time-reverse a complete track's [`AnalysisFrame`] sequence so the causal
/// tracker can cross-examine it backwards from outro to intro with exact
/// preservation of every inter-onset interval.
fn reverse_analysis_frames(frames: &[AnalysisFrame]) -> Vec<AnalysisFrame> {
    let mut t_max = 0.0_f64;
    for f in frames {
        if f.at > t_max {
            t_max = f.at;
        }
        for o in &f.onsets {
            if o.at > t_max {
                t_max = o.at;
            }
        }
    }

    let mut rev = Vec::with_capacity(frames.len());
    for f in frames.iter().rev() {
        let mut rev_onsets: Vec<Onset> = f
            .onsets
            .iter()
            .rev()
            .map(|o| Onset {
                at: (t_max - o.at).max(0.0),
                lane: o.lane,
                strength: o.strength,
            })
            .collect();
        rev_onsets.sort_by(|a, b| a.at.total_cmp(&b.at));
        rev.push(AnalysisFrame {
            at: (t_max - f.at).max(0.0),
            bands: f.bands,
            rms: f.rms,
            flux: f.flux,
            onsets: rev_onsets,
        });
    }
    rev
}

/// Build the full-record 50 Hz onset + spectral-flux envelope over all
/// `frames` (capped symmetrically to [`DP_FULL_MAX_SECONDS`] for multi-hour
/// recordings).
fn dp_build_full_envelope(frames: &[AnalysisFrame]) -> Option<(DpEnvelope, VecDeque<Onset>)> {
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for f in frames {
        t_min = t_min.min(f.at);
        t_max = t_max.max(f.at);
        for o in &f.onsets {
            t_min = t_min.min(o.at);
            t_max = t_max.max(o.at);
        }
    }
    if !t_min.is_finite() || !t_max.is_finite() {
        return None;
    }

    let (t_start, t_end) = if t_max - t_min > DP_FULL_MAX_SECONDS {
        let mid = 0.5 * (t_min + t_max);
        (
            mid - 0.5 * DP_FULL_MAX_SECONDS,
            mid + 0.5 * DP_FULL_MAX_SECONDS,
        )
    } else {
        (t_min, t_max)
    };
    let span = t_end - t_start;
    if span < 3.5 {
        return None;
    }
    let n = (span * DP_GRID_HZ).round() as usize + 1;
    if n < DP_MIN_LAG * 4 {
        return None;
    }

    let mut disc = vec![0.0_f64; n];
    let mut raw_onsets: Vec<Onset> = Vec::new();
    let mut any_flux = false;

    for f in frames {
        if f.at >= t_start && f.at <= t_end && f.flux > 0.0 {
            any_flux = true;
        }
        for &o in &f.onsets {
            if o.at >= t_start && o.at <= t_end {
                raw_onsets.push(o);
                let pos = (o.at - t_start) * DP_GRID_HZ;
                let i0 = pos.round() as isize;
                let lw = DP_LANE_WEIGHTS[usize::from(o.lane).min(2)];
                let w = f64::from(o.strength).max(0.05) * lw;
                for di in -1_isize..=1_isize {
                    let ii = i0 + di;
                    if ii >= 0 && (ii as usize) < n {
                        let dist = (pos - ii as f64).abs();
                        let val = w * (1.0 - 0.65 * dist).max(0.0);
                        if val > disc[ii as usize] {
                            disc[ii as usize] = val;
                        }
                    }
                }
            }
        }
    }

    raw_onsets.sort_by(|a, b| a.at.total_cmp(&b.at));
    let mut coal: Vec<(Seconds, f64)> = Vec::with_capacity(raw_onsets.len());
    let mut coal_deque: VecDeque<Onset> = VecDeque::with_capacity(raw_onsets.len().min(4096));
    for o in &raw_onsets {
        let s = f64::from(o.strength);
        if let Some(last) = coal.last_mut() {
            if o.at - last.0 < ALL_LANE_MERGE_SECONDS {
                if s > last.1 {
                    last.1 = s;
                    if let Some(ld) = coal_deque.back_mut() {
                        ld.strength = o.strength;
                    }
                }
                continue;
            }
        }
        coal.push((o.at, s));
        if coal_deque.len() < 4096 {
            coal_deque.push_back(*o);
        }
    }

    // Same discrete onset-density safety gate as the live DP path so periodic
    // vibrato/tremolo/drone probes without transient attacks stay silent.
    let mut use_flux = false;
    let mut flx_hp = vec![0.0_f64; n];
    if any_flux
        && coal.len() >= DP_FLUX_MIN_ONSETS
        && (coal.len() as f64 / span) >= DP_FLUX_MIN_RATE
    {
        let mut raw = vec![0.0_f64; n];
        for f in frames {
            if f.at >= t_start && f.at <= t_end && f.flux > 0.0 {
                let idx = ((f.at - t_start) * DP_GRID_HZ).round() as usize;
                let fv = f64::from(f.flux);
                if idx < n && fv > raw[idx] {
                    raw[idx] = fv;
                }
            }
        }
        let rad = 12_usize; // ±0.24 s local moving mean
        let mut ps = vec![0.0_f64; n + 1];
        for i in 0..n {
            ps[i + 1] = ps[i] + raw[i];
        }
        let mut exc = vec![0.0_f64; n];
        let mut pos_vals: Vec<f64> = Vec::new();
        for i in 0..n {
            let lo = i.saturating_sub(rad);
            let hi = (i + rad + 1).min(n);
            let mean = (ps[hi] - ps[lo]) / ((hi - lo) as f64);
            let v = raw[i] - mean;
            if v > 0.0 {
                exc[i] = v;
                pos_vals.push(v);
            }
        }
        if pos_vals.len() >= 10 {
            pos_vals.sort_by(|a, b| a.total_cmp(b));
            let p95 = pos_vals[(95 * (pos_vals.len() - 1)) / 100];
            if p95 > 1e-5 {
                use_flux = true;
                let inv = 1.0 / p95;
                for i in 0..n {
                    flx_hp[i] = (exc[i] * inv).min(1.5);
                }
            }
        }
    }

    let mut env = vec![0.0_f64; n];
    for i in 0..n {
        env[i] = if use_flux {
            let f = DP_FLUX_BLEND_WEIGHT * flx_hp[i];
            disc[i].max(f) + 0.20 * disc[i].min(f)
        } else {
            disc[i]
        };
    }

    let mut nz: Vec<f64> = env.iter().copied().filter(|&v| v > 0.02).collect();
    if nz.len() < MIN_ONSETS {
        return None;
    }
    nz.sort_by(|a, b| a.total_cmp(b));
    let r85 = nz[(85 * (nz.len() - 1)) / 100];
    if r85 <= 1e-6 {
        return None;
    }
    let inv = 1.0 / r85;
    for v in &mut env {
        *v = (*v * inv).min(1.6);
    }

    Some((
        DpEnvelope {
            t_start,
            env,
            coalesced: coal,
            use_flux,
        },
        coal_deque,
    ))
}

#[allow(clippy::too_many_arguments)]
fn dp_run_viterbi_full(
    env: &[f64],
    orphan_ps: &[f64],
    first_act: usize,
    last_act: usize,
    t_start: Seconds,
    coal: &[(Seconds, f64)],
    tau_f: f64,
    ln_tab: &[f64; DP_LN_TABLE_LEN],
) -> Option<DpPathEval> {
    let n = env.len();
    if last_act <= first_act + (2.0 * tau_f) as usize {
        return None;
    }
    let d_min = (0.65 * tau_f).round().max(4.0) as usize;
    let d_max = ((1.50 * tau_f).round() as usize)
        .min(n - 1)
        .min(DP_LN_TABLE_LEN - 1);
    let guard = (0.14 * tau_f).min(0.055 * DP_GRID_HZ).round().max(1.0) as usize;
    let start_lim = (first_act + (1.8 * tau_f).round() as usize).min(n);
    let ln_tau = tau_f.ln();

    let mut score = vec![-1e9_f64; n];
    let mut back = vec![-1_isize; n];
    let mut ln_prev_p = vec![ln_tau; n];

    for t in first_act..=last_act {
        let beat_r = env[t] - DP_GHOST_BEAT_PENALTY;
        let mut best_s = if t <= start_lim { beat_r } else { -1e9 };
        let mut best_u = -1_isize;
        let u_lo = t.saturating_sub(d_max).max(first_act);
        if t >= d_min {
            let u_hi = t - d_min;
            if u_hi >= u_lo {
                let t_in = t.saturating_sub(guard);
                for u in u_lo..=u_hi {
                    let su = score[u];
                    if su < -1e8 {
                        continue;
                    }
                    let d = t - u;
                    let ln_d = ln_tab[d];
                    let ln_nom = ln_d - ln_tau;
                    let ln_dr = ln_d - ln_prev_p[u];
                    let u_in = (u + guard + 1).min(n);
                    let orphan = if t_in > u_in {
                        orphan_ps[t_in] - orphan_ps[u_in]
                    } else {
                        0.0
                    };
                    let cand = su + beat_r
                        - DP_NOMINAL_PENALTY * ln_nom * ln_nom
                        - DP_DRIFT_PENALTY * ln_dr * ln_dr
                        - DP_ORPHAN_PENALTY * orphan;
                    if cand > best_s {
                        best_s = cand;
                        best_u = u as isize;
                    }
                }
            }
        }
        score[t] = best_s;
        back[t] = best_u;
        if best_u >= 0 {
            ln_prev_p[t] = ln_tab[(t as isize - best_u) as usize];
        }
    }

    let end_lo = last_act
        .saturating_sub((1.5 * tau_f).round() as usize)
        .max(first_act);
    let mut best_t = end_lo;
    for t in end_lo..=last_act {
        if score[t] > score[best_t] {
            best_t = t;
        }
    }
    if score[best_t] < -1e8 {
        return None;
    }

    let mut beats = Vec::with_capacity(256);
    let mut cur = best_t as isize;
    while cur >= 0 {
        beats.push(cur as usize);
        cur = back[cur as usize];
    }
    beats.reverse();
    if beats.len() < MIN_ONSETS {
        return None;
    }

    // O(log M) binary-searched sub-frame beat refinement across the full track.
    let mut beat_times = Vec::with_capacity(beats.len());
    for &b in &beats {
        let approx_t = t_start + (b as f64) * DP_GRID_DT;
        let mut sub = b as f64;
        if b > 0 && b + 1 < n {
            let (l, c, r) = (env[b - 1], env[b], env[b + 1]);
            let denom = l - 2.0 * c + r;
            if denom < -1e-6 && c >= l && c >= r {
                sub += (0.5 * (l - r) / denom).clamp(-0.5, 0.5);
            }
        }
        let mut refined = t_start + sub * DP_GRID_DT;
        let start_idx = coal.partition_point(|&(ot, _)| ot < approx_t - 0.035);
        let mut best_o: Option<(Seconds, f64)> = None;
        for &(ot, os) in &coal[start_idx..] {
            if ot > approx_t + 0.035 {
                break;
            }
            if os >= 0.25 && best_o.is_none_or(|bo| os > bo.1) {
                best_o = Some((ot, os));
            }
        }
        if let Some((ot, _)) = best_o {
            refined = ot;
        }
        beat_times.push(refined);
    }

    let mut ibis = Vec::with_capacity(beat_times.len().saturating_sub(1));
    let mut active_ibis = Vec::with_capacity(beat_times.len().saturating_sub(1));
    for k in 0..beat_times.len().saturating_sub(1) {
        let dt = beat_times[k + 1] - beat_times[k];
        if dt > 0.05 {
            ibis.push(dt);
            if env[beats[k]] >= 0.20 || env[beats[k + 1]] >= 0.20 {
                active_ibis.push(dt);
            }
        }
    }
    if ibis.len() < 3 {
        return None;
    }

    let mut step_sum = 0.0_f64;
    for k in 0..ibis.len() - 1 {
        step_sum += (ibis[k + 1] / ibis[k]).ln().abs();
    }
    let mean_step = if ibis.len() > 1 {
        step_sum / ((ibis.len() - 1) as f64)
    } else {
        0.0
    };
    let stab = (-6.0 * mean_step).exp();

    // Full-track median of active IBIs (immune to fade-out ritardandos and
    // silent mid-song breakdowns).
    let mut med_src = if active_ibis.len() >= 3 {
        active_ibis
    } else {
        ibis.clone()
    };
    med_src.sort_by(|a, b| a.total_cmp(b));
    let med_ibi = med_src[med_src.len() / 2];
    let bpm = 60.0 / med_ibi;
    if !(MIN_BPM..=MAX_BPM).contains(&bpm) {
        return None;
    }

    let (mut hit_b, mut ev_s, mut ev_n, mut od_s, mut od_n) = (0_usize, 0.0, 0.0, 0.0, 0.0);
    for (i, &b) in beats.iter().enumerate() {
        let v = env[b];
        if v >= 0.30 {
            hit_b += 1;
        }
        if i % 2 == 0 {
            ev_s += v;
            ev_n += 1.0;
        } else {
            od_s += v;
            od_n += 1.0;
        }
    }
    let occ = (hit_b as f64) / (beats.len() as f64);
    let ev_m = if ev_n > 0.0 { ev_s / ev_n } else { 0.0 };
    let od_m = if od_n > 0.0 { od_s / od_n } else { 0.0 };
    let eo = if ev_m.max(od_m) > 1e-6 {
        ev_m.min(od_m) / ev_m.max(od_m)
    } else {
        0.0
    };

    let tol_s = (0.12 * med_ibi).min(0.050);
    let (mut tot_strong, mut on_strong, mut bi) = (0.0_f64, 0.0_f64, 0_usize);
    for (i, &val) in env.iter().enumerate().take(last_act + 1).skip(first_act) {
        let e = (val - 0.15).max(0.0);
        if e <= 0.0 {
            continue;
        }
        tot_strong += e;
        let ti = t_start + (i as f64) * DP_GRID_DT;
        while bi + 1 < beat_times.len() && beat_times[bi + 1] < ti {
            bi += 1;
        }
        let d0 = (ti - beat_times[bi]).abs();
        let d1 = if bi + 1 < beat_times.len() {
            (beat_times[bi + 1] - ti).abs()
        } else {
            f64::INFINITY
        };
        let d = d0.min(d1);
        if d <= tol_s {
            on_strong += e * (1.0 - 0.5 * d / tol_s);
        }
    }
    let recall = if tot_strong > 1e-6 {
        on_strong / tot_strong
    } else {
        0.0
    };
    let geom = (recall * occ).sqrt();

    Some(DpPathEval {
        bpm,
        geom,
        stab,
        eo,
        ibis,
    })
}

/// Global Viterbi DP beat-path estimate over the complete track record (no
/// trailing-window truncation and no trailing-silence cutoff).
fn dp_estimate_full_track(frames: &[AnalysisFrame]) -> Option<TempoEstimate> {
    let (
        DpEnvelope {
            t_start,
            env,
            coalesced: coal,
            use_flux,
        },
        coal_deque,
    ) = dp_build_full_envelope(frames)?;
    let n = env.len();
    let first_act = env.iter().position(|&v| v >= 0.25)?;
    let last_act = env.iter().rposition(|&v| v >= 0.25)?;
    let act_len = last_act.saturating_sub(first_act) + 1;
    if act_len < DP_MIN_LAG * 4 {
        return None;
    }

    let mut sm = vec![0.0_f64; n];
    for i in 0..n {
        let l = if i > 0 { env[i - 1] } else { 0.0 };
        let r = if i + 1 < n { env[i + 1] } else { 0.0 };
        sm[i] = 0.25 * l + 0.50 * env[i] + 0.25 * r;
    }
    let max_lag = DP_MAX_LAG.min(act_len / 2);
    if max_lag <= DP_MIN_LAG + 1 {
        return None;
    }
    let ac = dp_autocorr(&sm[first_act..=last_act], max_lag);

    // Chunked local autocorrelation (~15 s chunks, 2..=16 chunks) preserves
    // periodicity across mid-song breakdowns, phase resets, and smooth drift.
    let num_chunks = ((act_len as f64) / (15.0 * DP_GRID_HZ))
        .round()
        .clamp(2.0, 16.0) as usize;
    let chunk_size = act_len / num_chunks;
    let mut ac_local = vec![0.0_f64; max_lag + 1];
    if chunk_size >= 150 {
        let mut used_chunks = 0_usize;
        for c in 0..num_chunks {
            let cs = first_act + c * chunk_size;
            let ce = if c + 1 == num_chunks {
                last_act + 1
            } else {
                (cs + chunk_size).min(last_act + 1)
            };
            let slice = &sm[cs..ce];
            let energy: f64 = slice.iter().map(|&v| v * v).sum();
            if energy > 1.0 {
                let cac = dp_autocorr(slice, max_lag);
                for lag in DP_MIN_LAG..=max_lag {
                    ac_local[lag] += cac[lag];
                }
                used_chunks += 1;
            }
        }
        if used_chunks > 0 {
            let inv = 1.0 / (used_chunks as f64);
            for slot in &mut ac_local[DP_MIN_LAG..=max_lag] {
                *slot *= inv;
            }
        } else {
            ac_local = ac.clone();
        }
    } else {
        ac_local = ac.clone();
    }

    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for lag in (DP_MIN_LAG + 1)..max_lag {
        let v = ac[lag].max(ac_local[lag]);
        let vl = ac[lag - 1].max(ac_local[lag - 1]);
        let vr = ac[lag + 1].max(ac_local[lag + 1]);
        if v > 0.05 && v >= vl && v >= vr {
            let d = vl - 2.0 * v + vr;
            let frac = if d.abs() > 1e-9 {
                (0.5 * (vl - vr) / d).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            peaks.push((lag as f64 + frac, v));
        }
    }
    peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
    peaks.truncate(5);

    let mut cands: Vec<f64> = Vec::new();
    for (lag_f, _) in peaks {
        let base_bpm = 60.0 * DP_GRID_HZ / lag_f;
        for mult in [0.5, 2.0 / 3.0, 1.0, 1.5, 2.0] {
            let bpm = base_bpm * mult;
            if (MIN_BPM..=MAX_BPM).contains(&bpm)
                && !cands.iter().any(|&c| (bpm - c).abs() / c < 0.025)
            {
                cands.push(bpm);
            }
        }
    }
    if cands.is_empty() {
        return None;
    }

    let mut orphan_ps = vec![0.0_f64; n + 1];
    for i in 0..n {
        orphan_ps[i + 1] = orphan_ps[i] + (env[i] - DP_ORPHAN_THRESH).max(0.0);
    }

    let mut ln_tab = [0.0_f64; DP_LN_TABLE_LEN];
    for (d, slot) in ln_tab.iter_mut().enumerate().skip(1) {
        *slot = (d as f64).ln();
    }

    let mut best: Option<(f64, f64, f64, f64)> = None;
    for bpm in cands {
        let tau_f = 60.0 * DP_GRID_HZ / bpm;
        let Some(eval) = dp_run_viterbi_full(
            &env, &orphan_ps, first_act, last_act, t_start, &coal, tau_f, &ln_tab,
        ) else {
            continue;
        };

        let lag = (60.0 * DP_GRID_HZ / eval.bpm).round() as usize;
        let ac_v = if lag <= max_lag {
            ac[lag].max(ac_local[lag])
        } else {
            0.0
        };

        let prior = (-0.5 * ((eval.bpm / DP_PRIOR_CENTER_BPM).ln() / DP_PRIOR_SIGMA).powi(2)).exp();
        let mut rank = eval.geom
            * (0.55 + 0.45 * ac_v.max(0.0))
            * eval.stab
            * ((1.0 - DP_PRIOR_WEIGHT) + DP_PRIOR_WEIGHT * prior);
        if eval.bpm > DP_EO_PENALTY_MIN_BPM && eval.eo < DP_EO_MIN_SYMMETRY {
            rank *= DP_EO_PENALTY_FACTOR;
        }
        if best.is_none_or(|b| rank > b.0) {
            best = Some((rank, eval.bpm, ac_v, eval.stab));
        }
    }

    let (rank, mut bpm, ac_v, stab) = best?;
    let ac_ok = ac_v >= DP_FULL_MIN_AUTOCORR
        || (!use_flux
            && ac_v >= DP_SPARSE_DISCRETE_MIN_AC
            && rank >= DP_SPARSE_DISCRETE_MIN_RANK
            && stab >= DP_SPARSE_DISCRETE_MIN_STAB);
    if rank < DP_FULL_MIN_RANK || stab < DP_MIN_STABILITY || !ac_ok {
        return None;
    }

    let mut octave_corrected = false;
    if bpm < HEARTLAND_MIN_BPM
        && bpm * 2.0 <= MAX_BPM
        && track_has_triplet_subdivisions(&coal_deque, bpm)
    {
        bpm *= 2.0;
        octave_corrected = true;
    }

    let norm = ((rank - DP_FULL_MIN_RANK) / 0.45).clamp(0.0, 1.0);
    let conf_f64 = (f64::from(MIN_CONFIDENCE) + 0.35 * norm * stab.clamp(0.5, 1.0))
        .clamp(f64::from(MIN_CONFIDENCE), 0.95);
    Some(TempoEstimate {
        bpm: bpm.clamp(MIN_BPM, MAX_BPM),
        confidence: Confidence::new(conf_f64 as f32),
        octave_corrected,
    })
}

/// Reconcile the forward streaming pass, backward streaming pass, and
/// full-record DP pass under the full-track self-consistency rule.
///
/// Returns `(base_bpm, confidence, octave_corrected)` prior to track-level
/// accent-grid level arbitration, or `None` when the passes fail
/// self-consistency or fall below [`MIN_CONFIDENCE`].
fn reconcile_full_track_passes(
    fwd: Option<StreamingPassSummary>,
    bwd: Option<StreamingPassSummary>,
    dp_full: Option<TempoEstimate>,
    fwd_be: Option<BestEffortEstimate>,
    bwd_be: Option<BestEffortEstimate>,
) -> Option<(f64, Confidence, bool)> {
    let make_out = |bpm: f64, conf: f32, oct: bool| -> Option<(f64, Confidence, bool)> {
        if conf < MIN_CONFIDENCE {
            None
        } else {
            Some((bpm.clamp(MIN_BPM, MAX_BPM), Confidence::new(conf.min(0.99)), oct))
        }
    };

    match (fwd, bwd) {
        // Case 1: Both forward and backward streaming passes locked.
        (Some(f), Some(b)) => {
            if full_track_bpms_agree(f.bpm, b.bpm) {
                // Forward & backward agree within 4% (Acc1 tolerance).
                let wf = f.coverage * f64::from(f.confidence);
                let wb = b.coverage * f64::from(b.confidence);
                let w_sum = (wf + wb).max(1e-6);
                let mid_bpm = (f.bpm * wf + b.bpm * wb) / w_sum;
                let base_conf = f.confidence.max(b.confidence);
                let oct = f.octave_corrected || b.octave_corrected;

                match dp_full {
                    Some(d) if full_track_bpms_agree(d.bpm, mid_bpm) => {
                        // Triple exact agreement: boost confidence above streaming.
                        let mut vals = [f.bpm, b.bpm, d.bpm];
                        vals.sort_by(|x, y| x.total_cmp(y));
                        let conf = (base_conf.max(d.confidence.score()) + 0.05).min(0.99);
                        make_out(vals[1], conf, oct || d.octave_corrected)
                    }
                    Some(d) if full_track_bpms_level_related(d.bpm, mid_bpm) => {
                        let conf = (base_conf + 0.03).min(0.98);
                        make_out(mid_bpm, conf, oct)
                    }
                    None => {
                        let conf = (base_conf + 0.03).min(0.98);
                        make_out(mid_bpm, conf, oct)
                    }
                    Some(_) => {
                        // Full-record DP genuinely disagrees with the agreeing
                        // fwd/bwd pair: downgrade confidence without throwing
                        // away a two-direction agreement.
                        let conf = (f.confidence.min(b.confidence) - FULL_TRACK_DP_DISSENT_DEDUCTION)
                            .max(MIN_CONFIDENCE);
                        make_out(mid_bpm, conf, oct)
                    }
                }
            } else if full_track_bpms_level_related(f.bpm, b.bpm) {
                // Forward & backward agree on the same pulse grid at a metrical
                // level relation (×2, ×1/2, ×3/2, ×2/3...); pick the stronger
                // causal pass as incumbent and defer final level choice to
                // track-level accent-grid arbitration as today.
                let base_conf = f.confidence.max(b.confidence);
                let pick = if f.coverage * f64::from(f.confidence)
                    >= b.coverage * f64::from(b.confidence)
                {
                    f
                } else {
                    b
                };
                match dp_full {
                    Some(d)
                        if !full_track_bpms_compatible(d.bpm, f.bpm)
                            && !full_track_bpms_compatible(d.bpm, b.bpm) =>
                    {
                        let conf = (f.confidence.min(b.confidence) - FULL_TRACK_DP_DISSENT_DEDUCTION)
                            .max(MIN_CONFIDENCE);
                        make_out(pick.bpm, conf, true)
                    }
                    Some(d) => {
                        let conf = (base_conf.max(d.confidence.score()) + 0.03).min(0.98);
                        make_out(pick.bpm, conf, true)
                    }
                    None => {
                        let conf = (base_conf + 0.02).min(0.97);
                        make_out(pick.bpm, conf, true)
                    }
                }
            } else {
                // Genuine forward/backward disagreement on unrelated periods!
                // Abstain unless full-record DP bridges both (gentle drift just
                // over 4%) or forms a 2-of-3 majority, and strictly downgrade
                // confidence relative to agreeing locks.
                let d = dp_full?;
                let d_matches_f = full_track_bpms_compatible(d.bpm, f.bpm);
                let d_matches_b = full_track_bpms_compatible(d.bpm, b.bpm);
                if d_matches_f && d_matches_b {
                    // Full-record DP bridges mild drift between fwd and bwd.
                    let bpm = if full_track_bpms_agree(d.bpm, f.bpm)
                        && full_track_bpms_agree(d.bpm, b.bpm)
                    {
                        d.bpm
                    } else if full_track_bpms_agree(d.bpm, f.bpm) {
                        0.5 * (f.bpm + d.bpm)
                    } else if full_track_bpms_agree(d.bpm, b.bpm) {
                        0.5 * (b.bpm + d.bpm)
                    } else {
                        0.5 * (f.bpm + b.bpm)
                    };
                    let raw = f.confidence.min(b.confidence).min(d.confidence.score());
                    let conf = (raw - 0.02).max(MIN_CONFIDENCE);
                    make_out(bpm, conf, f.octave_corrected || b.octave_corrected)
                } else if d_matches_f || d_matches_b {
                    // 2-of-3 majority with 1 genuine causal dissenter: compress
                    // excess confidence above MIN_CONFIDENCE so the readout is
                    // strictly downgraded below streaming/agreement confidence.
                    let winner = if d_matches_f { f } else { b };
                    let bpm = if full_track_bpms_agree(d.bpm, winner.bpm) {
                        0.5 * (winner.bpm + d.bpm)
                    } else {
                        winner.bpm
                    };
                    let raw = winner.confidence.min(d.confidence.score());
                    let conf =
                        MIN_CONFIDENCE + FULL_TRACK_FWD_BWD_DISAGREE_EXCESS * (raw - MIN_CONFIDENCE).max(0.0);
                    make_out(bpm, conf, winner.octave_corrected)
                } else {
                    None
                }
            }
        }

        // Case 2: Exactly one causal direction locked, the other abstained.
        (Some(one), None) | (None, Some(one)) => {
            let other_be = if fwd.is_some() { bwd_be } else { fwd_be };
            match dp_full {
                Some(d) if full_track_bpms_agree(one.bpm, d.bpm) => {
                    let conf = 0.5 * (one.confidence + d.confidence.score());
                    make_out(
                        0.5 * (one.bpm + d.bpm),
                        conf,
                        one.octave_corrected || d.octave_corrected,
                    )
                }
                Some(d) if full_track_bpms_level_related(one.bpm, d.bpm) => {
                    let bpm = if other_be.is_some_and(|be| full_track_bpms_agree(be.bpm, d.bpm)) {
                        d.bpm
                    } else {
                        one.bpm
                    };
                    let conf = 0.5 * (one.confidence + d.confidence.score());
                    make_out(bpm, conf, true)
                }
                Some(d) => {
                    // Single causal lock genuinely disagrees with full-record DP.
                    // If the opposite direction's best-effort corroborates DP,
                    // DP + best-effort form a 2-pass majority at downgraded
                    // confidence; otherwise downgrade the single causal lock.
                    if other_be.is_some_and(|be| full_track_bpms_compatible(d.bpm, be.bpm)) {
                        let conf = MIN_CONFIDENCE
                            + 0.40 * (d.confidence.score() - MIN_CONFIDENCE).max(0.0);
                        make_out(d.bpm, conf, d.octave_corrected)
                    } else {
                        let conf = one.confidence * FULL_TRACK_SINGLE_DP_DISAGREE_SCALE;
                        make_out(one.bpm, conf, one.octave_corrected)
                    }
                }
                None => {
                    if other_be.is_some_and(|be| full_track_bpms_compatible(one.bpm, be.bpm)) {
                        let conf = (one.confidence * 0.92).max(MIN_CONFIDENCE);
                        make_out(one.bpm, conf, one.octave_corrected)
                    } else {
                        let conf = one.confidence * FULL_TRACK_UNCORROBORATED_SCALE;
                        make_out(one.bpm, conf, one.octave_corrected)
                    }
                }
            }
        }

        // Case 3: Neither causal streaming direction strict-locked.
        (None, None) => {
            if let Some(d) = dp_full {
                let be_corroborates = fwd_be
                    .is_some_and(|be| full_track_bpms_compatible(d.bpm, be.bpm))
                    || bwd_be.is_some_and(|be| full_track_bpms_compatible(d.bpm, be.bpm));
                if be_corroborates {
                    make_out(d.bpm, d.confidence.score(), d.octave_corrected)
                } else if d.confidence.score() >= DP_FULL_SOLO_MIN_CONF {
                    make_out(
                        d.bpm,
                        (d.confidence.score() * 0.92).max(MIN_CONFIDENCE),
                        d.octave_corrected,
                    )
                } else {
                    None
                }
            } else if let (Some(fb), Some(bb)) = (fwd_be, bwd_be) {
                // Both causal directions independently found recurring evidence
                // for the same pulse grid across the track.
                if full_track_bpms_compatible(fb.bpm, bb.bpm)
                    && fb.recurring_windows.min(bb.recurring_windows) >= 2
                {
                    let bpm = if full_track_bpms_agree(fb.bpm, bb.bpm) {
                        0.5 * (fb.bpm + bb.bpm)
                    } else if fb.confidence.score() >= bb.confidence.score() {
                        fb.bpm
                    } else {
                        bb.bpm
                    };
                    make_out(bpm, MIN_CONFIDENCE, fb.octave_corrected || bb.octave_corrected)
                } else {
                    None
                }
            } else {
                None
            }
        }
    }
}

impl TempoDecision {
    /// Offline full-track tempo analysis for file-based consumers (library
    /// scans, DJ beatmatch planning).
    ///
    /// Unlike the causal live path ([`Self::push`] / [`Self::current`]), this
    /// inspects the entire track record via three cross-examined passes:
    /// 1. Forward pass over `frames`.
    /// 2. Backward pass over time-reversed `frames` (preserving all IOIs).
    /// 3. Global Viterbi DP beat-path search over the complete onset and
    ///    spectral-flux record rather than a 16-second trailing window.
    ///
    /// Enforces self-consistency across passes: agreement within 4% boosts
    /// confidence; agreement at a metrical level relation (`×2`, `×1/2`,
    /// `×3/2`, `×2/3`, etc.) delegates level selection to track-level
    /// accent-grid arbitration; genuine non-metrical disagreement downgrades
    /// confidence or abstains (`None`).
    ///
    /// Leaves the live streaming path completely untouched.
    pub fn analyze_track(frames: &[AnalysisFrame]) -> Option<TempoEstimate> {
        Self::analyze_track_with_meter(frames, Meter::default())
    }

    /// Offline full-track tempo analysis parameterized by musical `meter`
    /// (beats per bar) for bar-phase / downbeat level arbitration.
    pub fn analyze_track_with_meter(
        frames: &[AnalysisFrame],
        meter: Meter,
    ) -> Option<TempoEstimate> {
        if frames.is_empty() {
            return None;
        }

        let (mut fwd_dec, fwd_sum, fwd_be) = run_streaming_pass(frames, meter);
        let rev_frames = reverse_analysis_frames(frames);
        let (_bwd_dec, bwd_sum, bwd_be) = run_streaming_pass(&rev_frames, meter);
        let dp_full = dp_estimate_full_track(frames);

        let (base_bpm, confidence, oct) =
            reconcile_full_track_passes(fwd_sum, bwd_sum, dp_full, fwd_be, bwd_be)?;

        // Evaluate track-level bar-phase metrical-level arbitration across the
        // complete accumulated onset and band-frame record of the track.
        fwd_dec.section_start_at = 0.0;
        let arb_ratio = fwd_dec.arbitrate_level(base_bpm);
        let final_bpm = (base_bpm * arb_ratio).clamp(MIN_BPM, MAX_BPM);
        let final_oct = oct || (arb_ratio - 1.0).abs() > 1e-6;

        Some(TempoEstimate {
            bpm: final_bpm,
            confidence,
            octave_corrected: final_oct,
        })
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

    #[test]
    fn metrical_relation_replacement_requires_decisive_accent_evidence() {
        // Case 1: Lock onto a genuine 105 BPM pulse, then present a weaker
        // 140 BPM (×4/3) metrical challenger — must stay on 105 BPM.
        let mut guard = TempoDecision::new();
        let period_105 = 60.0 / 105.0;
        for i in 0..40 {
            let t = 0.5 + i as f64 * period_105;
            guard.record_track_onset(Onset {
                at: t,
                lane: 1,
                strength: 0.8,
            });
        }
        guard.deposit_vote(105.0, 6.0);
        guard.locked = Some(TempoEstimate {
            bpm: 105.0,
            confidence: Confidence::new(0.75),
            octave_corrected: false,
        });
        assert!(
            guard.accent_grid_evidence(140.0)
                < guard.accent_grid_evidence(105.0) * METRICAL_ACCENT_DECISIVE_RATIO
        );
        let est_140 = TempoEstimate {
            bpm: 140.0,
            confidence: Confidence::new(0.72),
            octave_corrected: false,
        };
        for _ in 0..240 {
            let dt = 0.025;
            let vw = f64::from(est_140.confidence.score()) * dt;
            guard.deposit_vote(est_140.bpm, vw);
            let cur = guard.locked.unwrap();
            guard.update_locked(cur, est_140, dt, vw);
        }
        assert!(
            (guard.current().unwrap().bpm - 105.0).abs() < 1.0,
            "weaker ×4/3 metrical challenger must not replace 105, got {:.2}",
            guard.current().unwrap().bpm
        );

        // Case 2: Incumbent locked on 90 BPM (×2/3) while the actual track
        // onset grid is 135 BPM (×3/2) — once 135 accumulates window support,
        // decisive accent-grid evidence (>= METRICAL_ACCENT_DECISIVE_RATIO)
        // must replace 90 with 135.
        let mut promote = TempoDecision::new();
        let period_135 = 60.0 / 135.0;
        for i in 0..45 {
            let t = 0.5 + i as f64 * period_135;
            promote.record_track_onset(Onset {
                at: t,
                lane: 1,
                strength: 0.8,
            });
        }
        let acc_90 = promote.accent_grid_evidence(90.0);
        let acc_135 = promote.accent_grid_evidence(135.0);
        assert!(
            acc_135 >= acc_90 * METRICAL_ACCENT_DECISIVE_RATIO,
            "expected decisive accent advantage at 135 ({acc_135:.3}) vs 90 ({acc_90:.3})"
        );
        promote.deposit_vote(90.0, 4.0);
        promote.locked = Some(TempoEstimate {
            bpm: 90.0,
            confidence: Confidence::new(0.70),
            octave_corrected: false,
        });
        let est_135 = TempoEstimate {
            bpm: 135.0,
            confidence: Confidence::new(0.75),
            octave_corrected: false,
        };
        for _ in 0..140 {
            let dt = 0.025;
            let vw = f64::from(est_135.confidence.score()) * dt;
            promote.deposit_vote(est_135.bpm, vw);
            let cur = promote.locked.unwrap();
            promote.update_locked(cur, est_135, dt, vw);
        }
        assert!(
            (promote.current().unwrap().bpm - 135.0).abs() < 1.5,
            "decisively stronger ×3/2 challenger must replace 90 with 135, got {:.2}",
            promote.current().unwrap().bpm
        );
    }

    #[test]
    fn triplet_bar_pulse_lifts_out_of_sub_heartland_and_resists_halving() {
        // 3/4 / compound triplet march: 1.0 s bar (60 BPM) with strong beat-1
        // kicks and triplet beats at 1/3 (0.333 s) and 2/3 (0.667 s).
        let mut tracker = OnsetTempoTracker::new();
        let mut decision = TempoDecision::new();
        for bar in 0..14 {
            let base = 0.5 + bar as f64;
            let f1 = frame_with_onset(base, 0, 0.85);
            let f2 = frame_with_onset(base + 1.0 / 3.0, 1, 0.40);
            let f3 = frame_with_onset(base + 2.0 / 3.0, 1, 0.55);
            tracker.push(&f1);
            tracker.push(&f2);
            tracker.push(&f3);
            decision.push(&f1);
            decision.push(&f2);
            decision.push(&f3);
        }
        let est = tracker.estimate().expect("expected window lock");
        assert!(
            est.bpm > HEARTLAND_MIN_BPM,
            "triplet bar must not remain at 60 BPM sub-harmonic, got {:.2}",
            est.bpm
        );
        // Verify TempoDecision refuses to halve a locked 120 BPM reading down
        // to 60 BPM when the track onset stream carries triplet subdivisions.
        assert!(track_has_triplet_subdivisions(&decision.track_onsets, 60.0));
        decision.locked = Some(TempoEstimate {
            bpm: 120.0,
            confidence: Confidence::new(0.75),
            octave_corrected: false,
        });
        decision.deposit_vote(120.0, 4.0);
        let est_60 = TempoEstimate {
            bpm: 60.0,
            confidence: Confidence::new(0.75),
            octave_corrected: false,
        };
        for _ in 0..200 {
            let dt = 0.025;
            let vw = f64::from(est_60.confidence.score()) * dt;
            decision.deposit_vote(est_60.bpm, vw);
            let cur = decision.locked.unwrap();
            decision.update_locked(cur, est_60, dt, vw);
        }
        assert!(
            (decision.current().unwrap().bpm - 120.0).abs() < 2.0,
            "triplet-backed 120 BPM lock must not halve to 60, got {:.2}",
            decision.current().unwrap().bpm
        );
    }

    #[test]
    fn diffuse_votes_across_unrelated_clusters_stay_uncommitted() {
        let mut decision = TempoDecision::new();
        // Mirror a rubato track whose votes scatter across five unrelated BPMs;
        // even when the top cluster exceeds MIN_INITIAL_LOCK_VOTE, its share
        // (3.2 / 9.0 = 36% < 50%) is diffuse and must stay uncommitted.
        decision.deposit_vote(93.0, 1.25);
        decision.deposit_vote(127.0, 1.60);
        decision.deposit_vote(85.0, 1.55);
        decision.deposit_vote(70.5, 1.40);
        decision.deposit_vote(102.0, 3.20);
        decision.try_initial_lock(TempoEstimate {
            bpm: 102.0,
            confidence: Confidence::new(0.67),
            octave_corrected: false,
        });
        assert!(
            decision.current().is_none(),
            "diffuse rubato votes must abstain, got {:?}",
            decision.current()
        );
    }

    #[test]
    fn starved_recurring_agreement_strict_abstains_and_best_effort_answers() {
        let mut decision = TempoDecision::new();
        decision.first_frame_at = Some(0.0);
        // Starved-but-true case (mirrors hiphop.00000: right period recurring
        // in short bursts across the track, total vote = 1.05 < MIN_INITIAL_LOCK_VOTE = 1.65).
        for &(t, bpm) in &[(2.5, 119.1), (10.5, 119.3), (20.5, 119.0)] {
            decision.deposit_vote(bpm, 0.35);
            decision.record_agreement_observation(bpm, t);
        }
        decision.try_initial_lock(TempoEstimate {
            bpm: 119.1,
            confidence: Confidence::new(0.65),
            octave_corrected: false,
        });

        // Strict path MUST abstain.
        assert!(decision.current().is_none());

        // Best-effort readout answers with explicit unlocked BestEffort variant.
        let readout = decision
            .best_effort()
            .expect("recurring starved candidate must answer in best_effort");
        assert!(!readout.is_locked());
        assert!(readout.locked().is_none());
        assert!(
            (readout.bpm() - 119.1).abs() < 1.0,
            "expected ~119.1 BPM, got {:.2}",
            readout.bpm()
        );
        assert!(readout.confidence().score() < MIN_CONFIDENCE);
        match readout {
            TempoReadout::BestEffort(be) => {
                assert!(be.recurring_windows >= 3);
                assert!(be.agreement_span_s >= 17.0);
            }
            TempoReadout::Locked(_) => panic!("must not be representable as Locked"),
        }
    }

    #[test]
    fn scattered_unrelated_windows_refused_by_best_effort() {
        let mut decision = TempoDecision::new();
        decision.first_frame_at = Some(0.0);
        // Five unrelated one-off windows scattered across the track: each
        // cluster has only 1 window and 20% share -> best_effort must refuse.
        for &(t, bpm) in &[
            (2.0, 74.0),
            (6.0, 91.0),
            (12.0, 113.0),
            (18.0, 136.0),
            (24.0, 158.0),
        ] {
            decision.deposit_vote(bpm, 0.30);
            decision.record_agreement_observation(bpm, t);
        }
        assert!(decision.current().is_none());
        assert!(
            decision.best_effort().is_none(),
            "scattered one-off windows must be refused, got {:?}",
            decision.best_effort()
        );
    }

    #[test]
    fn sustained_recurrence_outscores_isolated_burst_and_locked_readout_labels_locked() {
        let mut decision = TempoDecision::new();
        decision.first_frame_at = Some(0.0);
        // One-off early fluke at 142 BPM (0.65 conf*s in a single 2s bucket)
        decision.deposit_vote(142.0, 0.65);
        decision.record_agreement_observation(142.0, 1.0);
        // Recurring true period at 100 BPM across 4 distinct windows spanning 22s (0.52 raw)
        for &t in &[2.5, 8.5, 16.5, 24.5] {
            decision.deposit_vote(100.0, 0.13);
            decision.record_agreement_observation(100.0, t);
        }
        assert!(decision.current().is_none());
        let be = decision.best_effort().expect("recurring 100 BPM should win");
        assert!(!be.is_locked());
        assert!(
            (be.bpm() - 100.0).abs() < 1.5,
            "recurring 100 BPM must outscore isolated 142 BPM fluke, got {:.2}",
            be.bpm()
        );

        // Once strictly locked, best_effort() returns TempoReadout::Locked.
        let lock_est = TempoEstimate {
            bpm: 100.0,
            confidence: Confidence::new(0.80),
            octave_corrected: false,
        };
        decision.locked = Some(lock_est);
        let locked_ro = decision.best_effort().expect("locked readout");
        assert!(locked_ro.is_locked());
        assert_eq!(locked_ro.locked(), Some(lock_est));
    }

    #[test]
    fn level_arbitration_promotes_half_locked_to_2x_when_accents_are_balanced() {
        // Constructed 2x-ambiguous case (true tempo = 150 BPM: strong balanced
        // alternating kick/snare accents every 0.40s; incumbent locked at 75 BPM
        // leaves half of all strong accents as unexplained orphans!).
        let mut decision = TempoDecision::new();
        for k in 0..40 {
            let t = 0.2 + k as f64 * 0.40;
            let strength = if k % 2 == 0 { 0.92 } else { 0.86 };
            decision.record_track_onset(Onset {
                at: t,
                lane: 0,
                strength,
            });
        }
        decision.locked = Some(TempoEstimate {
            bpm: 75.0,
            confidence: Confidence::new(0.80),
            octave_corrected: false,
        });
        decision.maybe_refresh_level_arbitration(16.0);
        let est = decision.current().expect("locked");
        assert!(
            (est.bpm - 150.0).abs() < 1.0,
            "balanced 150 BPM accents should arbitrate 75 -> 150, got {:.2}",
            est.bpm
        );
        assert!(est.octave_corrected);
    }

    #[test]
    fn level_arbitration_folds_double_locked_to_half_when_odd_beats_are_empty() {
        // Constructed 2x-ambiguous case (opposite direction: true tempo = 68 BPM,
        // strong accents every 0.882s; incumbent locked at 136 BPM predicts empty
        // ghost beats on every odd slot!).
        let mut decision = TempoDecision::new();
        let period_68 = 60.0 / 68.0;
        for k in 0..24 {
            let t = 0.2 + k as f64 * period_68;
            decision.record_track_onset(Onset {
                at: t,
                lane: 0,
                strength: 0.90,
            });
        }
        decision.locked = Some(TempoEstimate {
            bpm: 136.0,
            confidence: Confidence::new(0.80),
            octave_corrected: false,
        });
        decision.maybe_refresh_level_arbitration(20.0);
        let est = decision.current().expect("locked");
        assert!(
            (est.bpm - 68.0).abs() < 1.0,
            "empty odd beats at 136 BPM should arbitrate 136 -> 68, got {:.2}",
            est.bpm
        );
        assert!(est.octave_corrected);
    }

    #[test]
    fn level_arbitration_keeps_incumbent_when_subdivisions_are_weak_asymmetric() {
        // Constructed weak-subdivision case (true tempo = 80 BPM with weak
        // eighth-note hi-hats at 0.35x strength on the '&' offbeats): must NOT
        // double to 160 BPM.
        let mut decision = TempoDecision::new();
        let period_80 = 60.0 / 80.0;
        for k in 0..40 {
            let t = 0.2 + k as f64 * (period_80 * 0.5);
            let strength = if k % 2 == 0 { 0.95 } else { 0.32 };
            decision.record_track_onset(Onset {
                at: t,
                lane: 0,
                strength,
            });
        }
        decision.locked = Some(TempoEstimate {
            bpm: 80.0,
            confidence: Confidence::new(0.80),
            octave_corrected: false,
        });
        decision.maybe_refresh_level_arbitration(16.0);
        let est = decision.current().expect("locked");
        assert!(
            (est.bpm - 80.0).abs() < 1.0,
            "weak asymmetric offbeats must keep 80 BPM incumbent, got {:.2}",
            est.bpm
        );
    }

    #[test]
    fn level_arbitration_resolves_dotted_3_2_lock_down_to_true_2_3_grid() {
        // Constructed 1.5x-locked case: true tempo = 96 BPM (period 0.625s),
        // incumbent locked at 1.5x = 144 BPM (hits only every 3rd beat of 144).
        // Phase-aligned arbitration must fold 144 -> 96 BPM cleanly.
        let mut decision = TempoDecision::new();
        let period_96 = 60.0 / 96.0;
        for k in 0..24 {
            decision.record_track_onset(Onset {
                at: 0.2 + k as f64 * period_96,
                lane: 0,
                strength: 0.90,
            });
        }
        decision.locked = Some(TempoEstimate {
            bpm: 144.0,
            confidence: Confidence::new(0.80),
            octave_corrected: false,
        });
        decision.maybe_refresh_level_arbitration(16.0);
        let est = decision.current().expect("locked");
        assert!(
            (est.bpm - 96.0).abs() < 1.0,
            "1.5x lock over 96 BPM grid should arbitrate 144 -> 96, got {:.2}",
            est.bpm
        );
    }

    #[test]
    fn level_arbitration_is_invariant_to_arbitrary_time_shift() {
        // Shifting every onset by an arbitrary offset (including crossing
        // half-period boundaries across 10s chunks) must never alter the
        // arbitrated ratio or even/odd symmetry guard.
        let period_80 = 60.0 / 80.0;
        for &shift in &[0.0_f64, 0.137, 0.419, 0.683] {
            let mut weak_sub = TempoDecision::new();
            for k in 0..64 {
                let t = 0.2 + shift + k as f64 * (period_80 * 0.5);
                let strength = if k % 2 == 0 { 0.92 } else { 0.45 };
                weak_sub.record_track_onset(Onset {
                    at: t,
                    lane: 0,
                    strength,
                });
            }
            assert!(
                (weak_sub.arbitrate_level(80.0) - 1.0).abs() < 1e-6,
                "shift={shift}: weak 0.45 offbeats must stay at 1.0x, got {}",
                weak_sub.arbitrate_level(80.0)
            );
        }
    }

    #[test]
    fn level_arbitration_downbeat_placement_beats_raw_onset_coverage() {
        // Case 1 (pure scalar onsets, single lane, zero band frames):
        // True tempo = 90 BPM in 4/4 with strong bar downbeat on beat 1,
        // medium accents on beats 2 & 4, empty beat 3, and 0.45 offbeat pickups.
        // Round 1 onset coverage (`r1`) strictly favors 2x (180 BPM) because
        // 180 covers all offbeat pickups, yet 180 puts half of its candidate
        // downbeats in the empty beat-3 crack. Bar-phase scoring must flip
        // 180 -> 90 BPM (`0.5x`).
        let period_90 = 60.0 / 90.0;
        let beat_pat = [1.0_f32, 0.55, 0.0, 0.55];
        let mut scalar_dec = TempoDecision::new();
        for bar in 0..8 {
            for (b, &s) in beat_pat.iter().enumerate() {
                let t = 0.5 + ((bar * 4 + b) as f64) * period_90;
                if s > 0.0 {
                    scalar_dec.record_track_onset(Onset {
                        at: t,
                        lane: 0,
                        strength: s,
                    });
                }
                scalar_dec.record_track_onset(Onset {
                    at: t + 0.5 * period_90,
                    lane: 0,
                    strength: 0.45,
                });
            }
        }
        let raw_scores =
            track_metrical_family_scores_aligned(&scalar_dec.arb_onsets, 0, &[], 180.0, 4);
        assert!(
            raw_scores[3].r1 > raw_scores[1].r1 + 0.15,
            "constructed case must have Round 1 onset coverage favor wrong 2x level (180 r1={:.3}, 90 r1={:.3})",
            raw_scores[3].r1,
            raw_scores[1].r1
        );
        assert!(
            (scalar_dec.arbitrate_level(180.0) - 0.5).abs() < 1e-6,
            "bar-phase downbeat placement must beat raw onset coverage and fold 180 -> 90 BPM, got {:.3}x",
            scalar_dec.arbitrate_level(180.0)
        );

        // Case 2 (multi-lane 4/4 kick/snare/hat groove, zero band frames):
        // All 4 beats plus all 4 eighth-note hats present: 180 BPM covers 100%
        // of onsets (r1 = 1.00), while 90 BPM leaves hats off-grid (r1 < 0.80).
        // Because kick/snare alternates cleanly on the 90 BPM bar grid while
        // 180 BPM puts half its downbeats on offbeat hats, bar-phase scoring
        // must still choose 90 BPM (`0.5x`).
        let groove_pat = [(0_u8, 1.0_f32), (1, 0.70), (0, 0.85), (1, 0.70)];
        let mut groove_dec = TempoDecision::new();
        for bar in 0..8 {
            for (b, &(lane, s)) in groove_pat.iter().enumerate() {
                let t = 0.5 + ((bar * 4 + b) as f64) * period_90;
                groove_dec.record_track_onset(Onset {
                    at: t,
                    lane,
                    strength: s,
                });
                groove_dec.record_track_onset(Onset {
                    at: t + 0.5 * period_90,
                    lane: 2,
                    strength: 0.55,
                });
            }
        }
        let groove_scores =
            track_metrical_family_scores_aligned(&groove_dec.arb_onsets, 0, &[], 180.0, 4);
        assert!(
            groove_scores[3].r1 > groove_scores[1].r1 + 0.15,
            "multi-lane case must have Round 1 coverage favor 180 BPM ({:.3} vs {:.3})",
            groove_scores[3].r1,
            groove_scores[1].r1
        );
        assert!(
            (groove_dec.arbitrate_level(180.0) - 0.5).abs() < 1e-6,
            "bar-phase kick/snare structure must fold 180 -> 90 BPM, got {:.3}x",
            groove_dec.arbitrate_level(180.0)
        );
    }

    #[test]
    fn level_arbitration_respects_configured_meter_in_3_4_waltz() {
        // Constructed 3/4 waltz at 90 BPM: oom-pah-pah [kick, mid, mid] plus
        // eighth-note pickups (0.48). Round 1 coverage favors 180 BPM (r1 = 1.0),
        // while bar-phase scoring at `Meter::new(3)` detects the 3-beat bar
        // cycle and folds 180 -> 90 BPM. Switching meter to `Meter::new(1)`
        // cleanly disables bar-phase multipliers and falls back to Round 1.
        let period_90 = 60.0 / 90.0;
        let waltz_pat = [(0_u8, 1.0_f32), (1, 0.55), (1, 0.55)];
        let mut decision = TempoDecision::with_meter(Meter::new(3));
        assert_eq!(decision.meter(), Meter::new(3));
        for bar in 0..10 {
            for (b, &(lane, s)) in waltz_pat.iter().enumerate() {
                let t = 0.5 + ((bar * 3 + b) as f64) * period_90;
                decision.record_track_onset(Onset {
                    at: t,
                    lane,
                    strength: s,
                });
                decision.record_track_onset(Onset {
                    at: t + 0.5 * period_90,
                    lane: 2,
                    strength: 0.48,
                });
            }
        }
        let scores_m3 =
            track_metrical_family_scores_aligned(&decision.arb_onsets, 0, &[], 180.0, 3);
        assert!(
            scores_m3[3].r1 > scores_m3[1].r1 + 0.15,
            "waltz Round 1 coverage must favor wrong 2x level ({:.3} vs {:.3})",
            scores_m3[3].r1,
            scores_m3[1].r1
        );
        decision.locked = Some(TempoEstimate {
            bpm: 180.0,
            confidence: Confidence::new(0.85),
            octave_corrected: false,
        });
        decision.maybe_refresh_level_arbitration(20.0);
        let est_m3 = decision.current().expect("locked in 3/4");
        assert!(
            (est_m3.bpm - 90.0).abs() < 1.0,
            "Meter::new(3) bar-phase scoring must fold 180 -> 90 BPM, got {:.2}",
            est_m3.bpm
        );

        // Changing meter via `set_meter` immediately updates `current()`.
        decision.set_meter(Meter::new(1));
        assert_eq!(decision.meter(), Meter::new(1));
        let est_m1 = decision.current().expect("locked in 1/4 fallback");
        assert!(
            (est_m1.bpm - 180.0).abs() < 1.0,
            "Meter::new(1) must fall back to Round 1 (keeping 180 BPM), got {:.2}",
            est_m1.bpm
        );

        // `reset()` preserves the configured meter setting.
        decision.set_meter(Meter::new(3));
        decision.reset();
        assert_eq!(decision.meter(), Meter::new(3));
    }

    #[test]
    fn level_arbitration_antiphase_backbeat_promotes_half_locked_without_false_hat_doubling() {
        // Real half-time lock at 65 BPM over a 130 BPM boom-chick groove:
        // kicks on beats 1 & 3 (strong onset 0.95 + low-band attack),
        // snares on beats 2 & 4 (weaker discrete onset 0.42 < 0.60 EO floor,
        // but strong transient mid-band attack with low drop).
        let dt = 1024.0 / 44100.0;
        let period_130 = 60.0 / 130.0;
        let mut backbeat = TempoDecision::new();
        let mut t = 0.0_f64;
        let mut next_beat = 0.5_f64;
        let mut beat_k = 0_usize;
        while t <= 18.0 {
            let mut onsets = Vec::new();
            let mut low = 0.02_f32;
            let mut mid = 0.02_f32;
            if t >= next_beat && t < next_beat + dt {
                if beat_k.is_multiple_of(2) {
                    onsets.push(Onset {
                        at: next_beat,
                        lane: 0,
                        strength: 0.95,
                    });
                } else {
                    onsets.push(Onset {
                        at: next_beat,
                        lane: 1,
                        strength: 0.42,
                    });
                }
                beat_k += 1;
                next_beat += period_130;
            }
            // Synthesize 50 ms transient attack pulses at each beat.
            let prev_k = beat_k.saturating_sub(1);
            let prev_t = 0.5 + (prev_k as f64) * period_130;
            if beat_k > 0 && t >= prev_t && t <= prev_t + 0.055 {
                if prev_k.is_multiple_of(2) {
                    low = 0.90;
                } else {
                    mid = 0.85;
                }
            }
            backbeat.record_arb_frame(&AnalysisFrame {
                at: t,
                bands: [low, mid, 0.05],
                rms: 0.2,
                flux: 0.1,
                onsets: Vec::new(),
            });
            for o in onsets {
                backbeat.record_track_onset(o);
            }
            t += dt;
        }
        assert!(
            (backbeat.arbitrate_level(65.0) - 2.0).abs() < 1e-6,
            "anti-phase kick/snare attack must promote half-locked 65 -> 130 BPM, got {:.3}x",
            backbeat.arbitrate_level(65.0)
        );

        // Sustained ringing bass + weak eighth-note hats at 85 BPM (no
        // alternating low-drop / mid-attack backbeat) must NOT double to 170!
        let period_85 = 60.0 / 85.0;
        let mut sustained = TempoDecision::new();
        let mut t = 0.0_f64;
        let mut next_sub = 0.5_f64;
        let mut sub_k = 0_usize;
        while t <= 18.0 {
            let mut onsets = Vec::new();
            if t >= next_sub && t < next_sub + dt {
                onsets.push(Onset {
                    at: next_sub,
                    lane: if sub_k.is_multiple_of(2) { 0 } else { 2 },
                    strength: if sub_k.is_multiple_of(2) { 0.90 } else { 0.42 },
                });
                sub_k += 1;
                next_sub += 0.5 * period_85;
            }
            // Sustained low energy across beats + tiny non-alternating mid bleed.
            sustained.record_arb_frame(&AnalysisFrame {
                at: t,
                bands: [0.65, 0.18, 0.10],
                rms: 0.2,
                flux: 0.05,
                onsets: Vec::new(),
            });
            for o in onsets {
                sustained.record_track_onset(o);
            }
            t += dt;
        }
        assert!(
            (sustained.arbitrate_level(85.0) - 1.0).abs() < 1e-6,
            "sustained bass with weak offbeat hats must stay at 85 BPM, got {:.3}x",
            sustained.arbitrate_level(85.0)
        );
    }

    #[test]
    fn level_arbitration_bar_phase_is_invariant_to_arbitrary_time_shift() {
        let dt = 1024.0 / 44100.0;
        let period_120 = 60.0 / 120.0;
        for &shift in &[0.0_f64, 0.137, 0.419, 0.683, 1.371] {
            let mut dec = TempoDecision::new();
            let mut t = shift;
            let mut k = 0_usize;
            let mut next_b = shift + 0.5;
            while t <= shift + 18.0 {
                let mut low = 0.02_f32;
                let mut mid = 0.02_f32;
                if t >= next_b && t < next_b + dt {
                    dec.record_track_onset(Onset {
                        at: next_b,
                        lane: if k.is_multiple_of(2) { 0 } else { 1 },
                        strength: if k.is_multiple_of(2) { 0.92 } else { 0.45 },
                    });
                    k += 1;
                    next_b += period_120;
                }
                if k > 0 {
                    let prev_k = k - 1;
                    let prev_t = shift + 0.5 + (prev_k as f64) * period_120;
                    if t >= prev_t && t <= prev_t + 0.055 {
                        if prev_k.is_multiple_of(2) {
                            low = 0.88;
                        } else {
                            mid = 0.82;
                        }
                    }
                }
                dec.record_arb_frame(&AnalysisFrame {
                    at: t,
                    bands: [low, mid, 0.04],
                    rms: 0.2,
                    flux: 0.1,
                    onsets: Vec::new(),
                });
                t += dt;
            }
            assert!(
                (dec.arbitrate_level(60.0) - 2.0).abs() < 1e-6,
                "shift={shift}: bar-phase anti-phase promotion must be shift-invariant, got {:.3}x",
                dec.arbitrate_level(60.0)
            );
        }
    }

    #[test]
    fn dp_locks_constructed_silent_quarter_when_window_tracker_abstains() {
        // Kickless sparse 110 BPM beat path (~65% of beats sounded on lane 1
        // with strength 0.92) accompanied by aperiodic non-repeating lane-2
        // chatter (golden-ratio Weyl phases across [0.16, 0.84], so clutter
        // never forms a competing periodic grid or consistent subdivision).
        // Every 10-second sliding window in `OnsetTempoTracker` falls below
        // `MIN_CONFIDENCE` (abstains), while the global DP path follows the
        // strong beat chain cleanly across the bounded trailing window and
        // proposes it into `TempoDecision`.
        let period = 60.0 / 110.0;
        let keep = [
            true, false, true, true, false, true, true, false, true, true, false, true, true,
            false, true, true,
        ];
        let mut events: Vec<(Seconds, u8, f32)> = Vec::new();
        for k in 0..48_usize {
            let bt = 0.5 + (k as f64) * period;
            if keep[k % keep.len()] {
                events.push((bt, 1, 0.92));
            }
            let p1 = 0.16 + 0.68 * ((k as f64 + 1.0) * 0.618_033_988_7).fract();
            let p2 = 0.16 + 0.68 * ((k as f64 + 17.0) * 0.754_877_666_2).fract();
            events.push((bt + p1 * period, 2, 0.62));
            events.push((bt + p2 * period, 2, 0.58));
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut window_only = OnsetTempoTracker::new();
        let mut dp_only = DpBeatTracker::new();
        let mut decision = TempoDecision::new();

        let dt = 0.025;
        let mut t = 0.0_f64;
        let mut idx = 0_usize;
        let mut window_ever_locked = false;

        while t <= 26.5 {
            let mut frame_onsets = Vec::new();
            while idx < events.len() && events[idx].0 <= t {
                let (at, lane, strength) = events[idx];
                frame_onsets.push(Onset { at, lane, strength });
                idx += 1;
            }
            let frame = AnalysisFrame {
                at: t,
                bands: [0.0; 3],
                rms: 0.0,
                flux: 0.0,
                onsets: frame_onsets,
            };
            window_only.push(&frame);
            dp_only.push(&frame);
            decision.push(&frame);
            if window_only.estimate().is_some() {
                window_ever_locked = true;
            }
            t += dt;
        }

        assert!(
            !window_ever_locked,
            "constructed silent-quarter stream must abstain in every window of OnsetTempoTracker"
        );
        let dp_est = dp_only
            .estimate()
            .expect("DpBeatTracker must lock onto the sparse 110 BPM beat path");
        assert!(
            (dp_est.bpm - 110.0).abs() <= 1.5,
            "DP path expected ~110 BPM, got {:.2}",
            dp_est.bpm
        );
        let decided = decision
            .current()
            .expect("TempoDecision must lock via DP proposal when window path abstains");
        assert!(
            (decided.bpm - 110.0).abs() <= 1.5,
            "TempoDecision expected ~110 BPM, got {:.2}",
            decided.bpm
        );
    }

    #[test]
    fn dp_tracks_slow_tempo_drift_without_level_flip() {
        // Smooth linear tempo bend from 100 BPM -> 124 BPM across 26 seconds.
        // The Viterbi drift penalty permits gradual tempo bending while
        // preventing octave/triple level flips.
        let mut beats: Vec<Seconds> = Vec::new();
        let mut bt = 0.5_f64;
        while bt <= 26.0 {
            beats.push(bt);
            let bpm = 100.0 + 24.0 * (bt / 26.0);
            bt += 60.0 / bpm;
        }

        let mut dp = DpBeatTracker::new();
        let mut decision = TempoDecision::new();
        let dt = 0.025;
        let mut t = 0.0_f64;
        let mut idx = 0_usize;
        let mut early_dp: Option<f64> = None;
        let mut late_dp: Option<f64> = None;

        while t <= 26.0 {
            let mut frame_onsets = Vec::new();
            while idx < beats.len() && beats[idx] <= t {
                frame_onsets.push(Onset {
                    at: beats[idx],
                    lane: 0,
                    strength: 0.85,
                });
                idx += 1;
            }
            let frame = AnalysisFrame {
                at: t,
                bands: [0.0; 3],
                rms: 0.0,
                flux: 0.0,
                onsets: frame_onsets,
            };
            dp.push(&frame);
            decision.push(&frame);

            if let Some(est) = dp.estimate() {
                assert!(
                    (96.0..=128.0).contains(&est.bpm),
                    "DP level-flipped during slow drift at t={t:.2}s: {:.2} BPM",
                    est.bpm
                );
                if t >= 9.0 && early_dp.is_none() {
                    early_dp = Some(est.bpm);
                }
                if t >= 24.0 {
                    late_dp = Some(est.bpm);
                }
            }
            if let Some(est) = decision.current() {
                assert!(
                    (96.0..=128.0).contains(&est.bpm),
                    "TempoDecision level-flipped during slow drift at t={t:.2}s: {:.2} BPM",
                    est.bpm
                );
            }
            t += dt;
        }

        let early = early_dp.expect("expected early DP estimate during drift");
        let late = late_dp.expect("expected late DP estimate during drift");
        assert!(
            late > early + 8.0,
            "DP must track upward drift smoothly (early={early:.2}, late={late:.2})"
        );
        let final_dec = decision.current().expect("expected final decision lock");
        assert!(
            final_dec.bpm > 116.0 && final_dec.bpm <= 126.0,
            "TempoDecision final lock should follow ramp near 124 BPM, got {:.2}",
            final_dec.bpm
        );
    }

    #[test]
    fn dual_path_disagreement_lowers_confidence_and_blocks_marginal_lock() {
        let win_strong = TempoEstimate {
            bpm: 120.0,
            confidence: Confidence::new(0.85),
            octave_corrected: false,
        };
        let dp_agree = TempoEstimate {
            bpm: 120.4,
            confidence: Confidence::new(0.80),
            octave_corrected: false,
        };
        let dp_disagree = TempoEstimate {
            bpm: 95.0,
            confidence: Confidence::new(0.75),
            octave_corrected: false,
        };

        let agreed = combine_path_proposals(Some(win_strong), Some(dp_agree), Some(win_strong))
            .expect("agreeing paths must produce proposal");
        let disagreed =
            combine_path_proposals(Some(win_strong), Some(dp_disagree), Some(win_strong))
                .expect("strong locked window proposal stays active with lower confidence");
        assert!(
            disagreed.confidence.score() < agreed.confidence.score() - 0.15,
            "non-metrical disagreement must substantially lower confidence ({:.3} vs {:.3})",
            disagreed.confidence.score(),
            agreed.confidence.score()
        );

        // A marginal unlocked window estimate (0.68 * 0.70 = 0.476 < MIN_CONFIDENCE)
        // argued against by DP must be withheld rather than forcing a disputed lock.
        let win_marginal = TempoEstimate {
            bpm: 120.0,
            confidence: Confidence::new(0.68),
            octave_corrected: false,
        };
        assert!(
            combine_path_proposals(Some(win_marginal), Some(dp_disagree), None).is_none(),
            "marginal unlocked proposal disputed by DP must not pass confidence gate"
        );

        // End-to-end TempoDecision check: locked confidence under non-metrical
        // disagreement decays strictly below the agreeing baseline.
        let mut agreed_dec = TempoDecision::new();
        let mut disagreed_dec = TempoDecision::new();
        let dt = 0.025;
        let mut t = 0.0_f64;
        let mut next_beat = 0.5_f64;
        while t <= 12.0 {
            let frame = if t >= next_beat {
                next_beat += 0.5;
                frame_with_onset(t, 0, 0.90)
            } else {
                empty_frame(t)
            };
            agreed_dec.push(&frame);
            disagreed_dec.push(&frame);
            t += dt;
        }
        // Inject sustained non-metrical DP disagreement on `disagreed_dec` while
        // keeping the exact same window stream on both trackers.
        for _ in 0..80 {
            let frame = if t >= next_beat {
                next_beat += 0.5;
                frame_with_onset(t, 0, 0.90)
            } else {
                empty_frame(t)
            };
            agreed_dec.push(&frame);
            // Force DP disagreement on the second instance for each frame.
            disagreed_dec.dp_tracker.last_compute_at = Some(t + 10.0);
            disagreed_dec.dp_tracker.current = Some(dp_disagree);
            disagreed_dec.push(&frame);
            t += dt;
        }
        let c_agree = agreed_dec.current().unwrap().confidence.score();
        let c_disagree = disagreed_dec.current().unwrap().confidence.score();
        assert!(
            c_disagree < c_agree - 0.10,
            "TempoDecision confidence must drop under DP disagreement ({c_disagree:.3} vs {c_agree:.3})"
        );
    }

    #[test]
    fn dp_abstains_on_irregular_onsets_and_clears_on_silence() {
        let mut dp = DpBeatTracker::new();
        let irregular = [
            0.31, 0.89, 1.94, 2.41, 3.77, 4.18, 5.83, 6.42, 7.11, 8.95, 9.63, 11.42, 12.09, 13.88,
            14.71, 16.54,
        ];
        for &t in &irregular {
            dp.push(&frame_with_onset(t, 0, 0.75));
        }
        assert!(
            dp.estimate().is_none(),
            "irregular onsets must abstain in DpBeatTracker, got {:?}",
            dp.estimate()
        );

        // Steady stream locks, then >DP_SILENCE_TIMEOUT silence clears proposal.
        dp.reset();
        for i in 0..24 {
            dp.push(&frame_with_onset(0.5 + (i as f64) * 0.5, 0, 0.90));
        }
        assert!(
            dp.estimate().is_some(),
            "steady 120 BPM stream must lock in DpBeatTracker"
        );
        dp.push(&empty_frame(16.5));
        assert!(
            dp.estimate().is_none(),
            "DP proposal must clear after trailing silence exceeds DP_SILENCE_TIMEOUT"
        );
    }

    #[test]
    fn full_track_agreement_locks_with_confidence_at_least_streaming() {
        // Steady 120 BPM kick track across 24 seconds: forward, backward, and
        // full-record DP all agree within 4%, so `analyze_track` must lock at
        // 120 BPM with confidence >= the streaming equivalent.
        let mut frames = Vec::new();
        let dt = 0.025;
        let mut t = 0.0_f64;
        let mut next_beat = 0.5_f64;
        while t <= 24.0 {
            if t >= next_beat {
                frames.push(frame_with_onset(t, 0, 0.85));
                next_beat += 0.5;
            } else {
                frames.push(empty_frame(t));
            }
            t += dt;
        }

        let mut streaming = TempoDecision::new();
        let mut stream_confs = Vec::new();
        for f in &frames {
            streaming.push(f);
            if let Some(est) = streaming.current() {
                stream_confs.push(est.confidence.score());
            }
        }
        let stream_final = streaming.current().expect("streaming must lock at 120 BPM");
        stream_confs.sort_by(|a, b| a.total_cmp(b));
        let stream_median_conf = stream_confs[stream_confs.len() / 2];

        let full = TempoDecision::analyze_track(&frames)
            .expect("full-track analysis must lock on agreeing 120 BPM track");
        assert!(
            (full.bpm - 120.0).abs() <= 0.5,
            "expected ~120 BPM, got {:.2}",
            full.bpm
        );
        assert!(
            full.confidence.score() >= stream_median_conf
                && full.confidence.score() >= stream_final.confidence.score(),
            "agreeing full-track confidence ({:.3}) must be >= streaming equivalent (median={:.3}, final={:.3})",
            full.confidence.score(),
            stream_median_conf,
            stream_final.confidence.score()
        );
    }

    #[test]
    fn full_track_forward_backward_disagreement_downgrades_or_abstains() {
        // 1. Direct self-consistency checks on `reconcile_full_track_passes`.
        let fwd = StreamingPassSummary {
            bpm: 96.0,
            confidence: 0.86,
            coverage: 0.85,
            octave_corrected: false,
        };
        let bwd_agree = StreamingPassSummary {
            bpm: 96.4,
            confidence: 0.85,
            coverage: 0.85,
            octave_corrected: false,
        };
        let bwd_disagree = StreamingPassSummary {
            bpm: 138.0,
            confidence: 0.85,
            coverage: 0.85,
            octave_corrected: false,
        };
        let dp_96 = TempoEstimate {
            bpm: 96.2,
            confidence: Confidence::new(0.84),
            octave_corrected: false,
        };

        let (_, agreed_conf, _) =
            reconcile_full_track_passes(Some(fwd), Some(bwd_agree), Some(dp_96), None, None)
                .expect("agreeing passes must lock");

        // Forward/backward disagreement with no DP tie-break must abstain.
        assert!(
            reconcile_full_track_passes(Some(fwd), Some(bwd_disagree), None, None, None).is_none(),
            "unresolved forward/backward disagreement must abstain"
        );

        // Forward/backward disagreement even with DP tie-break must downgrade
        // confidence strictly below both the winning pass and agreeing baseline.
        let (_, tied_conf, _) =
            reconcile_full_track_passes(Some(fwd), Some(bwd_disagree), Some(dp_96), None, None)
                .expect("strong 2-of-3 tie-break may emit at downgraded confidence");
        assert!(
            tied_conf.score() < fwd.confidence && tied_conf.score() < agreed_conf.score() - 0.12,
            "forward/backward disagreement must downgrade confidence ({:.3} vs fwd={:.3}, agreed={:.3})",
            tied_conf.score(),
            fwd.confidence,
            agreed_conf.score()
        );

        // 2. End-to-end two-tempo split track (14 s at 96 BPM followed by 14 s
        //    at 138 BPM): forward and backward lock onto unrelated tempi, so
        //    `analyze_track` must either abstain or report strictly lower
        //    confidence than the steady streaming baseline.
        let mut split_frames = Vec::new();
        let dt = 0.025;
        let mut t = 0.0_f64;
        let mut next_beat = 0.5_f64;
        while t <= 28.0 {
            if t >= next_beat {
                split_frames.push(frame_with_onset(t, 0, 0.85));
                next_beat += if t < 14.0 { 60.0 / 96.0 } else { 60.0 / 138.0 };
            } else {
                split_frames.push(empty_frame(t));
            }
            t += dt;
        }
        let mut stream_dec = TempoDecision::new();
        let mut stream_confs = Vec::new();
        for f in &split_frames {
            stream_dec.push(f);
            if let Some(est) = stream_dec.current() {
                stream_confs.push(est.confidence.score());
            }
        }
        stream_confs.sort_by(|a, b| a.total_cmp(b));
        let stream_med_conf = stream_confs[stream_confs.len() / 2];

        if let Some(ft_est) = TempoDecision::analyze_track(&split_frames) {
            assert!(
                ft_est.confidence.score() < stream_med_conf - 0.05,
                "end-to-end split-tempo disagreement must downgrade confidence ({:.3} vs stream {:.3})",
                ft_est.confidence.score(),
                stream_med_conf
            );
        }
    }

    #[test]
    fn full_track_abstains_on_empty_and_irregular_onsets() {
        assert!(TempoDecision::analyze_track(&[]).is_none());
        let irregular = [
            0.31, 0.89, 1.94, 2.41, 3.77, 4.18, 5.83, 6.42, 7.11, 8.95, 9.63, 11.42, 12.09, 13.88,
            14.71, 16.54,
        ];
        let frames: Vec<AnalysisFrame> = irregular
            .iter()
            .map(|&t| frame_with_onset(t, 0, 0.75))
            .collect();
        assert!(
            TempoDecision::analyze_track(&frames).is_none(),
            "irregular onsets must abstain in full-track mode"
        );
    }
}
