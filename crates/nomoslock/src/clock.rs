//! The song clock: converts media time to musical time.
//!
//! The clock is the one piece of the engine that is already *real* in the
//! scaffold — beat/bar/phase math is exact and testable without any audio.
//! Detection modules (tempo, analyzer) feed it; every other module
//! (cue, modulation, dj) reads from it.
//!
//! Invariants:
//! - Phase is preserved when BPM changes (a performer's visuals must not
//!   jump when they correct the tempo).
//! - Beats-per-bar comes from [`Meter`], never a hard-coded 4.
//! - Manual beat offset (in beats) and fine adjustment (in milliseconds)
//!   are separate controls, matching the host UIs in DeviantScope and
//!   NomosLock-Dancer.

use crate::types::{Meter, Seconds};

/// Where a moment in media time falls musically.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicalPosition {
    /// Continuous beat count from the track's musical zero.
    pub beat: f64,
    /// Whole bar index (0-based).
    pub bar: u64,
    /// Beat index within the current bar (0-based).
    pub beat_in_bar: u32,
    /// Position within the current beat, 0.0..1.0.
    pub phase_in_beat: f64,
    /// Position within the current bar, 0.0..1.0.
    pub phase_in_bar: f64,
}

/// A song clock anchored to a track's musical zero.
#[derive(Debug, Clone, Copy)]
pub struct SongClock {
    bpm: f64,
    meter: Meter,
    /// Media time (seconds) of beat 0, before offsets.
    anchor_media: Seconds,
    /// Manual beat offset, in beats (performer nudges the grid).
    beat_offset: f64,
    /// Fine adjustment, in milliseconds.
    fine_offset_ms: f64,
    /// Output latency offset, in milliseconds (from the latency module).
    latency_offset_ms: f64,
}

impl SongClock {
    /// Create a clock. `bpm` is clamped to the engine range 40..=240,
    /// matching the range both current hosts expose.
    pub fn new(bpm: f64, meter: Meter, anchor_media: Seconds) -> Self {
        Self {
            bpm: bpm.clamp(40.0, 240.0),
            meter,
            anchor_media,
            beat_offset: 0.0,
            fine_offset_ms: 0.0,
            latency_offset_ms: 0.0,
        }
    }

    /// Current tempo in beats per minute.
    pub fn bpm(&self) -> f64 {
        self.bpm
    }

    /// Seconds per beat at the current tempo.
    pub fn beat_duration(&self) -> Seconds {
        60.0 / self.bpm
    }

    /// Seconds per bar at the current tempo and meter.
    pub fn bar_duration(&self) -> Seconds {
        self.beat_duration() * f64::from(self.meter.beats_per_bar)
    }

    /// Change tempo while preserving the musical position at
    /// `at_media`: the grid stretches, the music does not jump.
    pub fn set_bpm_preserving_phase(&mut self, new_bpm: f64, at_media: Seconds) {
        let pos = self.position_at(at_media);
        self.bpm = new_bpm.clamp(40.0, 240.0);
        // Re-anchor so that `pos.beat` still lands exactly on `at_media`.
        self.anchor_media =
            at_media - self.total_offset_seconds() - pos.beat * self.beat_duration();
    }

    /// Set the manual beat offset (beats). Hosts expose ±0.05-beat nudges.
    pub fn set_beat_offset(&mut self, beats: f64) {
        self.beat_offset = beats;
    }

    /// Set the fine adjustment (milliseconds).
    pub fn set_fine_offset_ms(&mut self, ms: f64) {
        self.fine_offset_ms = ms;
    }

    /// Set the output latency offset (milliseconds), from calibration.
    pub fn set_latency_offset_ms(&mut self, ms: f64) {
        self.latency_offset_ms = ms;
    }

    fn total_offset_seconds(&self) -> Seconds {
        self.beat_offset * self.beat_duration()
            + (self.fine_offset_ms + self.latency_offset_ms) / 1000.0
    }

    /// Musical position at a media time.
    pub fn position_at(&self, media: Seconds) -> MusicalPosition {
        let beat = (media - self.anchor_media - self.total_offset_seconds()) / self.beat_duration();
        let beats_per_bar = f64::from(self.meter.beats_per_bar);
        let whole_beats = beat.floor();
        let bar_beats = (whole_beats.div_euclid(beats_per_bar)) as u64;
        let beat_in_bar = whole_beats.rem_euclid(beats_per_bar) as u32;
        MusicalPosition {
            beat,
            bar: bar_beats,
            beat_in_bar,
            phase_in_beat: beat - whole_beats,
            phase_in_bar: (beat - bar_beats as f64 * beats_per_bar) / beats_per_bar,
        }
    }

    /// Media time at which a given beat lands.
    pub fn media_time_of_beat(&self, beat: f64) -> Seconds {
        self.anchor_media + self.total_offset_seconds() + beat * self.beat_duration()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beat_and_bar_math_at_120bpm_4_4() {
        let clock = SongClock::new(120.0, Meter::default(), 0.0);
        assert_eq!(clock.beat_duration(), 0.5);
        assert_eq!(clock.bar_duration(), 2.0);
        let pos = clock.position_at(3.25);
        assert_eq!(pos.beat, 6.5);
        assert_eq!(pos.bar, 1);
        assert_eq!(pos.beat_in_bar, 2);
        assert_eq!(pos.phase_in_beat, 0.5);
    }

    #[test]
    fn three_four_is_not_locked_out() {
        let clock = SongClock::new(90.0, Meter::new(3), 0.0);
        let pos = clock.position_at(clock.bar_duration());
        assert_eq!(pos.bar, 1);
        assert_eq!(pos.beat_in_bar, 0);
    }

    #[test]
    fn bpm_change_preserves_phase() {
        let mut clock = SongClock::new(120.0, Meter::default(), 0.0);
        let before = clock.position_at(3.25);
        clock.set_bpm_preserving_phase(60.0, 3.25);
        let after = clock.position_at(3.25);
        assert!((before.beat - after.beat).abs() < 1e-9);
        assert_eq!(clock.bpm(), 60.0);
    }

    #[test]
    fn round_trip_beat_to_media() {
        let clock = SongClock::new(128.0, Meter::default(), 1.5);
        let t = clock.media_time_of_beat(17.0);
        assert!((clock.position_at(t).beat - 17.0).abs() < 1e-9);
    }
}
