//! Full-band spectrum analysis and true-quality measurement.
//!
//! Two jobs:
//! 1. **EQ-band data** — far more than low/mid/high: the band levels a
//!    real equalizer reads, plus loudness and dynamics. The engine also
//!    *computes* auto-EQ curves; applying them is the Deviant Multimedia
//!    Engine's job (brain/hands split).
//! 2. **True-quality measurement** — what a track actually is, from the
//!    audio itself: effective bitrate evidence, sample rate, and the
//!    spectral cutoff that exposes a lossy file dressed up as lossless.
//!    This feeds Flow's wax-seal quality badges, which must show ACTUAL
//!    quality, never selected quality — and it proves whether the
//!    Multimedia Engine's upgrade processing is really running.

use crate::types::Confidence;

/// Number of EQ bands in a full-band reading (third-octave-ish, 20 Hz–20 kHz).
pub const EQ_BANDS: usize = 31;

/// One full-band reading.
#[derive(Debug, Clone)]
pub struct SpectrumReading {
    /// Per-band level in dBFS (negative or zero), `EQ_BANDS` entries.
    pub bands_db: [f32; EQ_BANDS],
    /// Integrated loudness, LUFS (negative).
    pub loudness_lufs: f32,
    /// Peak level in dBFS.
    pub peak_db: f32,
    /// Crest factor (peak minus RMS), dB — a dynamics indicator.
    pub crest_db: f32,
}

/// What the audio itself says about its own quality.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityReport {
    /// Highest frequency with real content, Hz. A lowpass ceiling far
    /// below the format's capability is the fake-lossless tell.
    pub spectral_ceiling_hz: u32,
    /// Sample rate of the source, Hz.
    pub sample_rate: u32,
    /// True when the evidence says this source is lossy-origin,
    /// regardless of the container it arrived in.
    pub lossy_origin: bool,
    /// True when an "upgrade" claim checks out: processing measurably
    /// present in the signal vs. the raw source.
    pub upgrade_verified: bool,
    /// Confidence in this report.
    pub confidence: Confidence,
}

/// An auto-EQ curve computed by the engine for the Multimedia Engine to
/// apply: per-band gains in dB, `EQ_BANDS` entries.
#[derive(Debug, Clone)]
pub struct EqCurve {
    /// Per-band gain in dB (positive boosts, negative cuts).
    pub gains_db: [f32; EQ_BANDS],
}

impl Default for EqCurve {
    fn default() -> Self {
        Self {
            gains_db: [0.0; EQ_BANDS],
        }
    }
}
