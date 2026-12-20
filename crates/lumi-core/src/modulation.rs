//! The modulation bus: beat-synced engine signals hosts route to visual
//! parameters.
//!
//! Beat, bar, phase, musical LFOs, and band envelope followers flow out as
//! deterministic normalized signals; a host maps any source to any target
//! parameter with depth and polarity. The bus enforces accessibility caps
//! ([`ModCaps`]) for Reduced Motion and Reduced Flash in one central place.
//!
//! ## Determinism & musical-phase lock
//!
//! - Every LFO and phase signal is computed purely from [`SongClock`]'s
//!   continuous musical beat position (`pos.beat`) and meter — never wall-clock
//!   time and never RNG state.
//! - Across tempo changes (`SongClock::set_bpm_preserving_phase`) and tempo
//!   drift, musical phase stays continuous and LFOs stay locked to the music.

use std::f64::consts::TAU;

use crate::clock::{MusicalPosition, SongClock};
use crate::input::EnergyFrame;
use crate::types::{Meter, Seconds};

/// A named modulation signal at a moment in time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModSignal {
    /// Signal value, normalized `0.0..=1.0` unless the signal defines
    /// otherwise (phase signals are `0.0..1.0` across their cycle).
    pub value: f32,
}

/// The standard signals every host can rely on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SignalKind {
    /// 0→1 ramp across each beat.
    BeatPhase,
    /// 0→1 ramp across each bar.
    BarPhase,
    /// Pulse on the beat (1.0 on the beat, decaying exponentially).
    BeatPulse,
    /// Low-band energy (envelope-followed).
    EnergyLow,
    /// Mid-band energy (envelope-followed).
    EnergyMid,
    /// High-band energy (envelope-followed).
    EnergyHigh,
    /// Overall loudness/RMS (envelope-followed).
    Loudness,
}

/// Accessibility caps a host can apply to the whole bus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModCaps {
    /// Cap flash rate (flashes per second); `None` = uncapped.
    pub max_flash_per_second: Option<f32>,
    /// Scale all amplitudes (`1.0` = full, lower = gentler).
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

/// Host-chosen opaque identifier for a modulated target parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParamId(pub u32);

/// Waveform shape for a beat-synced [`MusicalLfo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LfoWaveform {
    /// Smooth cosine/sine wave (`0.5 - 0.5 * cos(2π·φ)`): starts at 0, peaks at 0.5 cycle.
    Sine,
    /// Linear triangle wave (`0 -> 1 -> 0`).
    Triangle,
    /// Rising ramp (`0 -> 1`).
    SawUp,
    /// Falling ramp (`1 -> 0`).
    SawDown,
    /// 50% duty square (`1.0` for `φ < 0.5`, else `0.0`).
    Square,
}

/// Musical rate of a [`MusicalLfo`], locked to [`SongClock`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MusicalRate {
    /// Cycles per beat (e.g. `1.0` = 1 cycle/beat, `2.0` = eighth-note, `0.5` = half-note,
    /// `3.0` = triplets, `0.25` = 4-beat cycle).
    PerBeat(f64),
    /// Cycles per bar using the clock's [`Meter`] (e.g. `1.0` = 1 cycle/bar,
    /// `0.5` = 1 cycle every 2 bars, `2.0` = 2 cycles/bar).
    PerBar(f64),
}

/// Beat/bar-synced LFO source driven purely by [`SongClock`] musical phase.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicalLfo {
    /// Waveform shape.
    pub waveform: LfoWaveform,
    /// Musical cycle rate.
    pub rate: MusicalRate,
    /// Phase offset in cycles (`0.0..1.0`).
    pub phase_offset: f64,
}

impl MusicalLfo {
    /// Construct a new LFO with zero phase offset.
    pub fn new(waveform: LfoWaveform, rate: MusicalRate) -> Self {
        Self {
            waveform,
            rate,
            phase_offset: 0.0,
        }
    }

    /// Construct a new LFO with an explicit phase offset (in cycles).
    pub fn with_phase(waveform: LfoWaveform, rate: MusicalRate, phase_offset: f64) -> Self {
        Self {
            waveform,
            rate,
            phase_offset,
        }
    }

    /// Normalized cycle phase `0.0..1.0` at musical position `pos` and `meter`.
    pub fn phase_at(&self, pos: MusicalPosition, meter: Meter) -> f64 {
        let cycles = match self.rate {
            MusicalRate::PerBeat(r) => pos.beat * r + self.phase_offset,
            MusicalRate::PerBar(r) => {
                (pos.beat / f64::from(meter.beats_per_bar.max(1))) * r + self.phase_offset
            }
        };
        cycles.rem_euclid(1.0)
    }

    /// Deterministic unipolar value (`0.0..=1.0`) at musical position `pos` and
    /// `meter`.
    pub fn eval_at(&self, pos: MusicalPosition, meter: Meter) -> f32 {
        let p = self.phase_at(pos, meter);
        let v = match self.waveform {
            LfoWaveform::Sine => 0.5 - 0.5 * (TAU * p).cos(),
            LfoWaveform::Triangle => {
                if p < 0.5 {
                    2.0 * p
                } else {
                    2.0 * (1.0 - p)
                }
            }
            LfoWaveform::SawUp => p,
            LfoWaveform::SawDown => 1.0 - p,
            LfoWaveform::Square => {
                if p < 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
        };
        (v as f32).clamp(0.0, 1.0)
    }
}

/// Deterministic exponential attack/release envelope follower for band energy
/// and loudness inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvelopeFollower {
    attack_s: Seconds,
    release_s: Seconds,
    value: f32,
}

impl EnvelopeFollower {
    /// Create a new follower initialized at `0.0` with exponential attack and
    /// release time constants (seconds).
    pub fn new(attack_s: Seconds, release_s: Seconds) -> Self {
        Self {
            attack_s: attack_s.max(1e-4),
            release_s: release_s.max(1e-4),
            value: 0.0,
        }
    }

    /// Current smoothed value (`0.0..=1.0`).
    pub fn value(&self) -> f32 {
        self.value
    }

    /// Reset envelope state to `0.0`.
    pub fn reset(&mut self) {
        self.value = 0.0;
    }

    /// Advance the follower by `dt` seconds toward `input` (clamped `0.0..=1.0`).
    pub fn update(&mut self, input: f32, dt: Seconds) -> f32 {
        let target = input.clamp(0.0, 1.0);
        if dt <= 0.0 || !dt.is_finite() {
            return self.value;
        }
        let tau = if target >= self.value {
            self.attack_s
        } else {
            self.release_s
        };
        let alpha = (1.0 - (-dt / tau).exp()).clamp(0.0, 1.0) as f32;
        self.value = (self.value + alpha * (target - self.value)).clamp(0.0, 1.0);
        self.value
    }
}

/// Polarity of a modulation route output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Polarity {
    /// Maps normalized source `v in [0, 1]` to `v * depth`.
    Unipolar,
    /// Maps normalized source `v in [0, 1]` to `(2 * v - 1) * depth`.
    Bipolar,
}

/// Source feeding a [`ModRoute`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModSource {
    /// One of the standard bus signals.
    Signal(SignalKind),
    /// A registered [`MusicalLfo`] by index returned from [`ModulationBus::add_lfo`].
    Lfo(usize),
}

/// Mapping from a modulation source to a host parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModRoute {
    /// Input modulation source.
    pub source: ModSource,
    /// Target visual/audio parameter ID.
    pub target: ParamId,
    /// Modulation depth (scaled by [`ModCaps::amplitude_scale`]).
    pub depth: f32,
    /// Unipolar (`0..depth`) or bipolar (`-depth..+depth`).
    pub polarity: Polarity,
}

/// One evaluated parameter modulation output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModOutput {
    /// Target parameter ID.
    pub target: ParamId,
    /// Computed modulation value (after polarity, depth, and [`ModCaps`]).
    pub value: f32,
}

/// Deterministic beat-synced modulation bus.
///
/// Hosts register [`MusicalLfo`]s and [`ModRoute`]s, feed optional
/// [`EnergyFrame`]s, and evaluate outputs against the current [`SongClock`] at
/// `media_now`.
#[derive(Debug, Clone)]
pub struct ModulationBus {
    caps: ModCaps,
    lfos: Vec<MusicalLfo>,
    routes: Vec<ModRoute>,
    env_low: EnvelopeFollower,
    env_mid: EnvelopeFollower,
    env_high: EnvelopeFollower,
    env_loudness: EnvelopeFollower,
    last_energy_at: Option<Seconds>,
    // Deterministic flash-cap state for BeatPulse (media-time domain only).
    last_pulse_beat: Option<i64>,
    last_pulse_media: Option<Seconds>,
    pulse_allowed: bool,
}

impl ModulationBus {
    /// Create a fresh modulation bus with default [`ModCaps`] and responsive
    /// band envelope followers (15 ms attack, 140 ms release).
    pub fn new() -> Self {
        Self::with_caps(ModCaps::default())
    }

    /// Create a bus with explicit accessibility [`ModCaps`].
    pub fn with_caps(caps: ModCaps) -> Self {
        Self {
            caps,
            lfos: Vec::new(),
            routes: Vec::new(),
            env_low: EnvelopeFollower::new(0.015, 0.140),
            env_mid: EnvelopeFollower::new(0.015, 0.140),
            env_high: EnvelopeFollower::new(0.012, 0.120),
            env_loudness: EnvelopeFollower::new(0.025, 0.180),
            last_energy_at: None,
            last_pulse_beat: None,
            last_pulse_media: None,
            pulse_allowed: true,
        }
    }

    /// Current accessibility caps.
    pub fn caps(&self) -> ModCaps {
        self.caps
    }

    /// Update accessibility caps.
    pub fn set_caps(&mut self, caps: ModCaps) {
        self.caps = caps;
    }

    /// Customize attack/release times (seconds) for the band envelope followers.
    pub fn set_envelope_times(&mut self, attack_s: Seconds, release_s: Seconds) {
        self.env_low = EnvelopeFollower::new(attack_s, release_s);
        self.env_mid = EnvelopeFollower::new(attack_s, release_s);
        self.env_high = EnvelopeFollower::new(attack_s, release_s);
        self.env_loudness = EnvelopeFollower::new(attack_s, release_s);
    }

    /// Register a [`MusicalLfo`] and return its handle index for [`ModSource::Lfo`].
    pub fn add_lfo(&mut self, lfo: MusicalLfo) -> usize {
        let idx = self.lfos.len();
        self.lfos.push(lfo);
        idx
    }

    /// Register a [`ModRoute`].
    pub fn add_route(&mut self, route: ModRoute) {
        self.routes.push(route);
    }

    /// Remove all routes targeting `target`.
    pub fn remove_routes_for(&mut self, target: ParamId) {
        self.routes.retain(|r| r.target != target);
    }

    /// Reset envelope followers and beat-pulse flash limiter state.
    pub fn reset_state(&mut self) {
        self.env_low.reset();
        self.env_mid.reset();
        self.env_high.reset();
        self.env_loudness.reset();
        self.last_energy_at = None;
        self.last_pulse_beat = None;
        self.last_pulse_media = None;
        self.pulse_allowed = true;
    }

    /// Advance the band envelope followers with a new [`EnergyFrame`].
    pub fn push_energy(&mut self, frame: &EnergyFrame) {
        let dt = match self.last_energy_at {
            Some(prev) => (frame.at - prev).clamp(0.0, 0.5),
            None => 0.020,
        };
        self.last_energy_at = Some(frame.at);
        self.env_low.update(frame.bands[0], dt);
        self.env_mid.update(frame.bands[1], dt);
        self.env_high.update(frame.bands[2], dt);
        self.env_loudness.update(frame.rms, dt);
    }

    /// Evaluate a single standard [`SignalKind`] at `media_now` on `clock`.
    pub fn signal(&mut self, kind: SignalKind, clock: &SongClock, media_now: Seconds) -> ModSignal {
        let pos = clock.position_at(media_now);
        let raw = match kind {
            SignalKind::BeatPhase => pos.phase_in_beat as f32,
            SignalKind::BarPhase => pos.phase_in_bar as f32,
            SignalKind::BeatPulse => self.eval_beat_pulse(pos, media_now),
            SignalKind::EnergyLow => self.env_low.value(),
            SignalKind::EnergyMid => self.env_mid.value(),
            SignalKind::EnergyHigh => self.env_high.value(),
            SignalKind::Loudness => self.env_loudness.value(),
        };
        let scale = self.caps.amplitude_scale.clamp(0.0, 1.0);
        let val = match kind {
            // Phase ramps stay normalized 0..1; amplitude-scaled on routed output.
            SignalKind::BeatPhase | SignalKind::BarPhase => raw.clamp(0.0, 1.0),
            _ => (raw * scale).clamp(0.0, 1.0),
        };
        ModSignal { value: val }
    }

    /// Evaluate a registered [`MusicalLfo`] at `media_now` on `clock`.
    pub fn lfo_value(&self, index: usize, clock: &SongClock, media_now: Seconds) -> Option<f32> {
        let lfo = self.lfos.get(index)?;
        let pos = clock.position_at(media_now);
        let meter = clock_meter(clock);
        Some(lfo.eval_at(pos, meter))
    }

    /// Evaluate all registered routes at `media_now` on `clock`, appending
    /// results into `out` (zero-allocation realtime path when `out` is reused).
    pub fn evaluate_into(
        &mut self,
        clock: &SongClock,
        media_now: Seconds,
        out: &mut Vec<ModOutput>,
    ) {
        out.clear();
        let pos = clock.position_at(media_now);
        let meter = clock_meter(clock);
        let scale = self.caps.amplitude_scale.clamp(0.0, 1.0);
        let pulse = self.eval_beat_pulse(pos, media_now);

        for route in &self.routes {
            let norm = match route.source {
                ModSource::Signal(SignalKind::BeatPhase) => pos.phase_in_beat as f32,
                ModSource::Signal(SignalKind::BarPhase) => pos.phase_in_bar as f32,
                ModSource::Signal(SignalKind::BeatPulse) => pulse,
                ModSource::Signal(SignalKind::EnergyLow) => self.env_low.value(),
                ModSource::Signal(SignalKind::EnergyMid) => self.env_mid.value(),
                ModSource::Signal(SignalKind::EnergyHigh) => self.env_high.value(),
                ModSource::Signal(SignalKind::Loudness) => self.env_loudness.value(),
                ModSource::Lfo(idx) => self
                    .lfos
                    .get(idx)
                    .map(|lfo| lfo.eval_at(pos, meter))
                    .unwrap_or(0.0),
            };
            let shaped = match route.polarity {
                Polarity::Unipolar => norm,
                Polarity::Bipolar => 2.0 * norm - 1.0,
            };
            out.push(ModOutput {
                target: route.target,
                value: shaped * route.depth * scale,
            });
        }
    }

    /// Evaluate all registered routes and return a newly allocated vector.
    pub fn evaluate(&mut self, clock: &SongClock, media_now: Seconds) -> Vec<ModOutput> {
        let mut out = Vec::with_capacity(self.routes.len());
        self.evaluate_into(clock, media_now, &mut out);
        out
    }

    fn eval_beat_pulse(&mut self, pos: MusicalPosition, media_now: Seconds) -> f32 {
        let beat_idx = pos.beat.floor() as i64;
        if self.last_pulse_beat != Some(beat_idx) {
            self.last_pulse_beat = Some(beat_idx);
            self.pulse_allowed = match self.caps.max_flash_per_second {
                Some(max_hz) if max_hz > 0.0 => match self.last_pulse_media {
                    Some(prev) => (media_now - prev) >= 1.0 / f64::from(max_hz) - 1e-9,
                    None => true,
                },
                Some(_) => false,
                None => true,
            };
            if self.pulse_allowed {
                self.last_pulse_media = Some(media_now);
            }
        }
        if !self.pulse_allowed {
            return 0.0;
        }
        // Exponential decay across the beat (1.0 on the beat -> ~0.018 at beat end).
        ((-4.0 * pos.phase_in_beat).exp() as f32).clamp(0.0, 1.0)
    }
}

impl Default for ModulationBus {
    fn default() -> Self {
        Self::new()
    }
}

/// Derive [`Meter`] from [`SongClock`] without modifying `clock.rs`.
fn clock_meter(clock: &SongClock) -> Meter {
    let beats = (clock.bar_duration() / clock.beat_duration()).round() as u32;
    Meter::new(beats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beat_rate_lfo_completes_one_cycle_per_beat_at_multiple_tempos() {
        let lfo = MusicalLfo::new(LfoWaveform::Sine, MusicalRate::PerBeat(1.0));
        for bpm in [80.0, 120.0, 145.0, 174.0] {
            let clock = SongClock::new(bpm, Meter::default(), 0.0);
            let bd = clock.beat_duration();
            let v0 = lfo.eval_at(clock.position_at(0.0), Meter::default());
            let v_half = lfo.eval_at(clock.position_at(0.5 * bd), Meter::default());
            let v1 = lfo.eval_at(clock.position_at(bd), Meter::default());
            assert!(v0.abs() < 1e-5, "bpm={bpm} v0={v0}");
            assert!((v_half - 1.0).abs() < 1e-5, "bpm={bpm} v_half={v_half}");
            assert!(v1.abs() < 1e-5, "bpm={bpm} v1={v1}");
        }
    }

    #[test]
    fn envelope_follower_tracks_step_within_defined_time() {
        let mut env = EnvelopeFollower::new(0.020, 0.100);
        // After 1 time constant (20 ms) of a 0->1 step, value ~= 1 - 1/e (0.632).
        for _ in 0..20 {
            env.update(1.0, 0.001);
        }
        assert!((env.value() - 0.6321).abs() < 0.02, "val={}", env.value());
        // After 3 time constants (60 ms total), value >= 0.94.
        for _ in 0..40 {
            env.update(1.0, 0.001);
        }
        assert!(env.value() >= 0.94, "val={}", env.value());
        // Release to 0 over 300 ms (3 * release_s) -> <= 0.06.
        for _ in 0..300 {
            env.update(0.0, 0.001);
        }
        assert!(env.value() <= 0.06, "val={}", env.value());
    }

    #[test]
    fn modulation_bus_is_deterministic_and_honors_caps() {
        let clock = SongClock::new(120.0, Meter::new(3), 0.0);
        let mut bus1 = ModulationBus::with_caps(ModCaps {
            max_flash_per_second: Some(1.0), // max 1 flash/s at 120 BPM (2 beats/s)
            amplitude_scale: 0.5,
        });
        let lfo_idx = bus1.add_lfo(MusicalLfo::new(
            LfoWaveform::Triangle,
            MusicalRate::PerBar(1.0),
        ));
        bus1.add_route(ModRoute {
            source: ModSource::Lfo(lfo_idx),
            target: ParamId(7),
            depth: 2.0,
            polarity: Polarity::Bipolar,
        });
        bus1.add_route(ModRoute {
            source: ModSource::Signal(SignalKind::BeatPulse),
            target: ParamId(8),
            depth: 1.0,
            polarity: Polarity::Unipolar,
        });

        let mut bus2 = bus1.clone();
        // Beat 0 (t=0.0s): pulse fires (scaled by 0.5 -> 0.5)
        let o1_a = bus1.evaluate(&clock, 0.0);
        let o2_a = bus2.evaluate(&clock, 0.0);
        assert_eq!(o1_a, o2_a);
        assert!((o1_a[1].value - 0.5).abs() < 1e-5);

        // Beat 1 (t=0.5s): flash-capped (only 0.5s since last pulse, need >= 1.0s) -> 0.0
        let o1_b = bus1.evaluate(&clock, 0.5);
        assert_eq!(o1_b[1].value, 0.0);

        // Beat 2 (t=1.0s): 1.0s elapsed -> pulse allowed again!
        let o1_c = bus1.evaluate(&clock, 1.0);
        assert!((o1_c[1].value - 0.5).abs() < 1e-5);
    }
}
