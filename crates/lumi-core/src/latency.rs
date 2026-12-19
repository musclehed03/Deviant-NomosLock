//! Latency calibration (in v1, locked 2026-12-19).
//!
//! Two delays matter: the analysis path (sound in → engine knows) and the
//! output path (host renders → sound/pixels out). The calibrator measures
//! what it can automatically and produces one offset, applied by the song
//! clock, so a beat the engine schedules is the beat the audience sees
//! and hears. Manual offset remains the performer's override.

/// A latency profile for one device/configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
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

impl Default for LatencyProfile {
    fn default() -> Self {
        Self {
            analysis_ms: 0.0,
            output_ms: 0.0,
        }
    }
}

/// The calibrator contract. Implementations run a short measurement
/// routine (e.g. click/response or loopback timestamps) and return the
/// resulting profile; hosts persist it per device.
pub trait LatencyCalibrator {
    /// Run calibration and return the measured profile.
    fn calibrate(&mut self) -> LatencyProfile;
}
