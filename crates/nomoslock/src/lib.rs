//! Deviant NomosLock Engine — the shared beat and audio-intelligence core.
//!
//! One Rust core that every Dollhouse Deviants host binds to:
//! Le'DeviantScope, NomosLock-Dancer, Flow (desktop + Android).
//!
//! The engine is a *brain*: it reads audio and decides. Audio execution
//! (EQ/gain application, crossfade execution, upscaling, bit-perfect
//! output) belongs to the Deviant Multimedia Engine. See
//! `docs/ARCHITECTURE.md` in the repository for the locked v1 decisions.
//!
//! Design rules baked in from the start:
//! - Confidence gating: no confident tempo or key -> report none, never
//!   force a wrong grid on a performer.
//! - Meter is a setting (default 4 beats per bar), never hard-coded.
//! - Hosts must work fully without the engine; manual tempo is the
//!   permanent fallback.
//! - Std-only, bounded queues, no work that can stall a render path.

pub mod analyzer;
pub mod band_analyzer;
pub mod clock;
pub mod cue;
pub mod dj;
pub mod input;
pub mod key;
pub mod key_detector;
pub mod latency;
pub mod modulation;
pub mod onset_tempo;
pub mod spectrum;
pub mod tempo;
pub mod types;

pub use band_analyzer::BandAnalyzer;
pub use clock::{MusicalPosition, SongClock};
pub use cue::{Cue, CueId, CueScheduler, FiredCue, LatePolicy, MusicalCueScheduler};
pub use key::{KeyTracker, Mode, MusicalKey, PitchClass};
pub use key_detector::{ChromaFrame, ChromaKeyTracker, KeyDecision};
pub use latency::{
    CalibrationFailure, CalibrationState, HostCalibrationSession, LatencyCalibrator,
    LatencyProfile, OffsetEstimate,
};
pub use modulation::{
    EnvelopeFollower, LfoWaveform, ModCaps, ModOutput, ModRoute, ModSignal, ModSource,
    ModulationBus, MusicalLfo, MusicalRate, ParamId, Polarity, SignalKind,
};
pub use onset_tempo::{
    BestEffortEstimate, DpBeatTracker, OnsetTempoTracker, TempoDecision, TempoReadout,
};
pub use spectrum::{
    BandDef, EqCurve, OriginClass, QualityReport, SpectrumAnalyzer, SpectrumReading,
    UpgradeVerification,
};
pub use tempo::TempoEstimate;
pub use types::{Confidence, Meter, Seconds};
