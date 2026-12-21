//! Onset and energy analysis: turns PCM blocks into the events the tempo
//! tracker and modulation bus consume.
//!
//! The design generalizes NomosLock-Dancer's Kotlin `BandMusicAnalyzer`
//! (Sonja's own code): low/mid/high bands, RMS, and transient lanes
//! (kick/snare/hat-style) from band onsets. Detection quality here is
//! proven against the real-track corpus, not assumed.

use crate::input::PcmBlock;
use crate::types::Seconds;

/// A detected onset (a note/drum hit beginning) in one transient lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Onset {
    /// Media time of the onset.
    pub at: Seconds,
    /// Lane index: 0 = low (kick-like), 1 = mid (snare-like),
    /// 2 = high (hat-like).
    pub lane: u8,
    /// Onset strength, 0.0..=1.0.
    pub strength: f32,
}

/// Per-block analysis output.
#[derive(Debug, Clone)]
pub struct AnalysisFrame {
    /// Media time of the block analyzed.
    pub at: Seconds,
    /// Low / mid / high band energies, 0.0..=1.0.
    pub bands: [f32; 3],
    /// Overall RMS level.
    pub rms: f32,
    /// Spectral flux (positive spectral change) — the raw tempo signal.
    pub flux: f32,
    /// Onsets detected in this block.
    pub onsets: Vec<Onset>,
}

/// The analyzer contract. Implementations must process a block in bounded
/// time and never block; hosts drop blocks rather than stall playback.
pub trait Analyzer {
    /// Analyze one PCM block.
    fn analyze(&mut self, block: &PcmBlock) -> AnalysisFrame;
}
