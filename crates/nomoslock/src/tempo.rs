//! Tempo tracking: from onsets to a BPM the performer can trust.
//!
//! Hard rule (locked, 2026-12-19): **confidence gating.** When the
//! tracker is not confident, hosts get `None` — never a forced wrong
//! grid. A missing grid falls back to manual tempo; a wrong grid ruins
//! a performance.

use crate::analyzer::AnalysisFrame;
use crate::types::Confidence;

/// A tempo estimate at a point in a track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TempoEstimate {
    /// Beats per minute, in the engine range 40..=240.
    pub bpm: f64,
    /// How much to trust this estimate.
    pub confidence: Confidence,
    /// True when the tracker chose between half/double interpretations
    /// (e.g. 70 vs 140) — hosts may surface this; performers can flip it.
    pub octave_corrected: bool,
}

/// Minimum confidence for an estimate to be handed to hosts.
pub const MIN_CONFIDENCE: f32 = 0.6;

/// The tempo tracker contract: feed it analysis frames, ask it what it
/// currently believes. Implementations track drift over time; a single
/// estimate is a snapshot, not a lock.
pub trait TempoTracker {
    /// Feed one analysis frame.
    fn push(&mut self, frame: &AnalysisFrame);

    /// Current best estimate, or `None` when confidence is too low.
    fn estimate(&self) -> Option<TempoEstimate>;

    /// Forget everything (new track).
    fn reset(&mut self);
}
