//! Shared types used across every Deviant NomosLock module and by the Deviant
//! Multimedia Engine (the "hands" to this crate's "brain").

/// Seconds in the host's media-time domain. All timestamps in the engine
/// are `Seconds` on a single monotonic clock per input adapter.
pub type Seconds = f64;

/// A 0.0..=1.0 confidence score. Modules return `Option` results gated on
/// confidence: below a module's threshold the answer is `None`, never a
/// forced guess.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Confidence(f32);

impl Confidence {
    /// Clamp an arbitrary score into the valid range.
    pub fn new(score: f32) -> Self {
        Self(score.clamp(0.0, 1.0))
    }

    /// The raw score, 0.0 (no confidence) to 1.0 (certain).
    pub fn score(self) -> f32 {
        self.0
    }

    /// Whether this score meets a threshold.
    pub fn meets(self, threshold: f32) -> bool {
        self.0 >= threshold
    }
}

impl Default for Confidence {
    fn default() -> Self {
        Self(0.0)
    }
}

/// Musical meter: beats per bar. Default is 4 (most music is 4/4) but the
/// value is a setting everywhere — 3, 6, and other timings must remain
/// possible (Sonja, 2026-12-19: "don't lock out other timings").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meter {
    /// Beats in one bar. Must be >= 1.
    pub beats_per_bar: u32,
}

impl Meter {
    /// Create a meter; `beats_per_bar` is clamped to at least 1.
    pub fn new(beats_per_bar: u32) -> Self {
        Self {
            beats_per_bar: beats_per_bar.max(1),
        }
    }
}

impl Default for Meter {
    fn default() -> Self {
        Self { beats_per_bar: 4 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confidence_clamps() {
        assert_eq!(Confidence::new(1.7).score(), 1.0);
        assert_eq!(Confidence::new(-0.2).score(), 0.0);
        assert!(Confidence::new(0.9).meets(0.8));
        assert!(!Confidence::new(0.5).meets(0.8));
    }

    #[test]
    fn meter_defaults_to_four_but_allows_others() {
        assert_eq!(Meter::default().beats_per_bar, 4);
        assert_eq!(Meter::new(3).beats_per_bar, 3);
        assert_eq!(Meter::new(6).beats_per_bar, 6);
        assert_eq!(Meter::new(0).beats_per_bar, 1);
    }
}
