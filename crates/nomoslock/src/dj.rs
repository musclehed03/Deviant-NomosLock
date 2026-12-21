//! The DJ mix planner: beatmatched transitions, planned by the brain,
//! executed by the hands (host player + Deviant Multimedia Engine).
//!
//! Scope (locked 2026-12-19): endless play AND user-built playlists AND
//! music videos. A built playlist keeps the user's order — the planner
//! only smooths the joins. A music video is planned exactly like an audio
//! track (its audio channel drives tempo/key) and the plan additionally
//! carries the video transition, so the picture dissolves on the same
//! bars the audio beatmatches on.
//!
//! The planner never forces a mix: when tempos are too far apart for a
//! clean tempo match, the plan falls back to a bar-aligned cut or an
//! echo-out instead of a car crash.

use crate::key::MusicalKey;

/// Everything the planner needs to know about one track (audio or the
/// audio channel of a music video).
#[derive(Debug, Clone, Copy)]
pub struct TrackProfile {
    /// Beats per minute.
    pub bpm: f64,
    /// Musical key, when confidently detected.
    pub key: Option<MusicalKey>,
    /// Media time of the first downbeat, seconds.
    pub first_downbeat: f64,
    /// True when this item is a music video (plan includes a video
    /// transition on the same musical grid).
    pub is_music_video: bool,
}

/// How a transition should be executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionKind {
    /// Tempo-match and blend over whole bars — the real DJ mix.
    Beatmatch,
    /// Cut exactly on a bar line (tempos too far apart to blend).
    BarCut,
    /// Echo/reverb tail out of the old track, new track starts clean.
    EchoOut,
}

/// The largest tempo adjustment (fraction) a beatmatch may apply,
/// e.g. 0.06 = ±6%. Beyond this, forcing a match sounds worse than
/// a clean cut — real DJ gear lives in this range.
pub const MAX_TEMPO_ADJUST: f64 = 0.06;

/// A transition plan for the host player / Multimedia Engine to execute.
#[derive(Debug, Clone, Copy)]
pub struct MixPlan {
    /// How to execute this transition.
    pub kind: TransitionKind,
    /// Playback-rate multiplier for the incoming track during the blend
    /// (1.0 = unadjusted). After the blend the host may ease it back.
    pub incoming_rate: f64,
    /// Fade length in whole bars (>= 1 for a beatmatch).
    pub fade_bars: u32,
    /// Media time in the incoming track to start from (its downbeat).
    pub incoming_start: f64,
    /// Video transition length in bars for music videos (0 = audio only).
    pub video_fade_bars: u32,
    /// Harmonic compatibility of the two keys, when both are known.
    pub keys_compatible: Option<bool>,
}

/// Plan a transition from an outgoing track to an incoming one.
pub fn plan_transition(outgoing: &TrackProfile, incoming: &TrackProfile) -> MixPlan {
    let ratio = incoming.bpm / outgoing.bpm;
    // Consider the half/double interpretations too: 70 -> 140 is a match.
    let candidates = [ratio, ratio * 2.0, ratio / 2.0];
    let best = candidates
        .iter()
        .copied()
        .min_by(|a, b| {
            (a - 1.0)
                .abs()
                .partial_cmp(&(b - 1.0).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(1.0);

    let keys_compatible = match (outgoing.key, incoming.key) {
        (Some(a), Some(b)) => Some(a.compatible_with(&b)),
        _ => None,
    };

    let video_fade_bars = if incoming.is_music_video || outgoing.is_music_video {
        2
    } else {
        0
    };

    if (best - 1.0).abs() <= MAX_TEMPO_ADJUST {
        MixPlan {
            kind: TransitionKind::Beatmatch,
            incoming_rate: best,
            fade_bars: 4,
            incoming_start: incoming.first_downbeat,
            video_fade_bars,
            keys_compatible,
        }
    } else {
        // Too far apart to force: land a clean cut on the bar instead.
        MixPlan {
            kind: TransitionKind::BarCut,
            incoming_rate: 1.0,
            fade_bars: 0,
            incoming_start: incoming.first_downbeat,
            video_fade_bars,
            keys_compatible,
        }
    }
}

/// Score how well `candidate` would follow `current` in endless play,
/// 0.0 (car crash) to 1.0 (seamless). Used to pick the next track, not
/// to reorder a user-built playlist.
pub fn compatibility_score(current: &TrackProfile, candidate: &TrackProfile) -> f32 {
    let plan = plan_transition(current, candidate);
    let mut score = match plan.kind {
        TransitionKind::Beatmatch => 0.8,
        TransitionKind::BarCut => 0.4,
        TransitionKind::EchoOut => 0.5,
    };
    // The closer the required tempo adjustment, the smoother the blend
    // (beatmatches only — a bar cut has no adjustment to judge).
    if plan.kind == TransitionKind::Beatmatch {
        score += (1.0 - (plan.incoming_rate - 1.0).abs() / MAX_TEMPO_ADJUST.max(1e-9)) as f32 * 0.2;
    }
    if plan.keys_compatible == Some(false) {
        score -= 0.2;
    }
    score.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key::{Mode, PitchClass};
    use crate::types::Confidence;

    fn track(bpm: f64, video: bool) -> TrackProfile {
        TrackProfile {
            bpm,
            key: None,
            first_downbeat: 0.25,
            is_music_video: video,
        }
    }

    #[test]
    fn close_tempos_beatmatch() {
        let plan = plan_transition(&track(120.0, false), &track(124.0, false));
        assert_eq!(plan.kind, TransitionKind::Beatmatch);
        assert!((plan.incoming_rate - 124.0 / 120.0).abs() < 1e-9);
        assert_eq!(plan.fade_bars, 4);
    }

    #[test]
    fn double_time_counts_as_match() {
        let plan = plan_transition(&track(70.0, false), &track(140.0, false));
        assert_eq!(plan.kind, TransitionKind::Beatmatch);
    }

    #[test]
    fn far_tempos_fall_back_to_bar_cut_not_car_crash() {
        let plan = plan_transition(&track(90.0, false), &track(140.0, false));
        assert_eq!(plan.kind, TransitionKind::BarCut);
        assert_eq!(plan.incoming_rate, 1.0);
    }

    #[test]
    fn music_video_gets_video_transition_on_same_grid() {
        let plan = plan_transition(&track(120.0, true), &track(122.0, true));
        assert_eq!(plan.kind, TransitionKind::Beatmatch);
        assert_eq!(plan.video_fade_bars, 2);
    }

    #[test]
    fn clashing_keys_lower_the_score() {
        let mut a = track(120.0, false);
        let mut b = track(120.0, false);
        a.key = Some(MusicalKey {
            tonic: PitchClass::A,
            mode: Mode::Minor,
            confidence: Confidence::new(1.0),
        });
        b.key = Some(MusicalKey {
            tonic: PitchClass::DSharp,
            mode: Mode::Major,
            confidence: Confidence::new(1.0),
        });
        assert!(
            compatibility_score(&a, &b)
                < compatibility_score(&track(120.0, false), &track(120.0, false))
        );
    }
}
