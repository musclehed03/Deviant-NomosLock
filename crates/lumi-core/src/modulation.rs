//! The modulation bus: engine signals hosts route to visual parameters.
//!
//! Beat, bar, phase, energy, and key flow out as named signals; a host
//! maps any signal to any visual parameter with smoothing and bounds.
//! The bus enforces the accessibility caps defined for Lumi-Dancer:
//! Reduced Motion and Reduced Flash hosts can cap signal rates and
//! amplitudes here, in one place, instead of in every visual.

/// A named modulation signal at a moment in time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModSignal {
    /// Signal value, normalized 0.0..=1.0 unless the signal defines
    /// otherwise (phase signals are 0.0..1.0 across their cycle).
    pub value: f32,
}

/// The standard signals every host can rely on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalKind {
    /// 0→1 ramp across each beat.
    BeatPhase,
    /// 0→1 ramp across each bar.
    BarPhase,
    /// Pulse on the beat (1.0 on the beat, decaying).
    BeatPulse,
    /// Low-band energy.
    EnergyLow,
    /// Mid-band energy.
    EnergyMid,
    /// High-band energy.
    EnergyHigh,
    /// Overall loudness.
    Loudness,
}

/// Accessibility caps a host can apply to the whole bus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModCaps {
    /// Cap flash rate (flashes per second); `None` = uncapped.
    pub max_flash_per_second: Option<f32>,
    /// Scale all amplitudes (1.0 = full, lower = gentler).
    pub amplitude_scale: f32,
}

impl Default for ModCaps {
    fn default() -> Self {
        Self {
            max_flash_per_second: None,
            amplitude_scale: 1.0,
        }
    }
}
