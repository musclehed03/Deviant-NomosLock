//! Cue scheduling on musical time.
//!
//! Hosts register cues ("on bar 32, switch the scene") and the engine
//! fires them with look-ahead: a cue is delivered slightly *before* its
//! musical moment so the host can prepare the visual change to land
//! exactly on the beat.
//!
//! ## Musical-grid invariant
//!
//! [`MusicalCueScheduler`] never does wall-clock interval arithmetic of its
//! own: on every poll it asks [`SongClock::media_time_of_beat`] where each
//! cue's musical beat currently lands. Tempo changes, BPM drift, latency
//! offsets, and arbitrary meters (3/4, 4/4, 6/8, etc.) keep every pending cue
//! locked to the musical grid.
//!
//! ## Late policy
//!
//! If a host stalls past a cue's target time (`media_now > target_media`):
//! - [`LatePolicy::FireMarkedLate`] (default): the missed cue fires immediately
//!   on the next poll with `late = true` and `lateness = media_now - target_media`,
//!   then is removed so it never fires twice.
//! - [`LatePolicy::DropIfStalerThan`]: cues older than `max_late_ms` behind
//!   `media_now` are dropped silently (removed without firing); fresher missed
//!   cues still fire marked `late = true`.

use crate::clock::SongClock;
use crate::types::{Meter, Seconds};

/// A cue registered by a host. `id` is host-chosen and opaque.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CueId(pub u64);

/// A registered cue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cue {
    /// Host-chosen identifier, returned when the cue fires.
    pub id: CueId,
    /// Musical beat at which the cue fires.
    pub at_beat: f64,
    /// How early (seconds of media time) to deliver it. Default look-ahead
    /// is applied by the scheduler when this is `<= 0.0`.
    pub look_ahead: Seconds,
}

impl Cue {
    /// Construct a cue at an explicit continuous beat position.
    pub fn at_beat(id: CueId, at_beat: f64, look_ahead: Seconds) -> Self {
        Self {
            id,
            at_beat,
            look_ahead,
        }
    }

    /// Construct a cue at `(bar, beat_in_bar)` under any [`Meter`] (0-based bar
    /// and beat within the bar; never assumes 4 beats/bar).
    pub fn at_bar_beat(
        id: CueId,
        bar: u64,
        beat_in_bar: f64,
        meter: Meter,
        look_ahead: Seconds,
    ) -> Self {
        let at_beat = bar as f64 * f64::from(meter.beats_per_bar) + beat_in_bar;
        Self {
            id,
            at_beat,
            look_ahead,
        }
    }
}

/// Default look-ahead: enough for a host to prepare one visual change.
pub const DEFAULT_LOOK_AHEAD: Seconds = 0.1;

/// Policy governing cues whose target time was missed during a host stall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LatePolicy {
    /// Default: fire missed cues immediately on the next poll with `late = true`.
    #[default]
    FireMarkedLate,
    /// Drop cues that are more than `max_late_ms` milliseconds past their
    /// target media time; cues within `0..=max_late_ms` still fire marked
    /// `late = true`.
    DropIfStalerThan {
        /// Maximum tolerated lateness before dropping, milliseconds.
        max_late_ms: u32,
    },
}

/// A cue that has been fired by [`MusicalCueScheduler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiredCue {
    /// Host-chosen identifier.
    pub id: CueId,
    /// Musical beat position of the cue.
    pub at_beat: f64,
    /// Media time at which this cue's beat lands according to the song clock.
    pub target_media: Seconds,
    /// True when `media_now > target_media` (missed during a host stall).
    pub late: bool,
    /// Seconds past `target_media` when `late` is true (`0.0` if on-time/early).
    pub lateness: Seconds,
}

/// The cue scheduler contract.
pub trait CueScheduler {
    /// Register a cue. Re-registering the same `CueId` replaces it.
    fn schedule(&mut self, cue: Cue);

    /// Remove a cue before it fires. Returns true if it existed.
    fn cancel(&mut self, id: CueId) -> bool;

    /// Cues due at or before `media_now + look-ahead`, in beat order.
    /// Fired cues are removed.
    fn poll_due(&mut self, media_now: Seconds) -> Vec<CueId>;
}

/// Musical-grid cue scheduler driven by a [`SongClock`].
#[derive(Debug, Clone)]
pub struct MusicalCueScheduler {
    clock: SongClock,
    late_policy: LatePolicy,
    pending: Vec<Cue>,
}

impl MusicalCueScheduler {
    /// Create a scheduler bound to an initial [`SongClock`] using
    /// [`LatePolicy::FireMarkedLate`].
    pub fn new(clock: SongClock) -> Self {
        Self {
            clock,
            late_policy: LatePolicy::default(),
            pending: Vec::new(),
        }
    }

    /// Create a scheduler with an explicit [`LatePolicy`].
    pub fn with_late_policy(clock: SongClock, late_policy: LatePolicy) -> Self {
        Self {
            clock,
            late_policy,
            pending: Vec::new(),
        }
    }

    /// Read the scheduler's current [`SongClock`].
    pub fn clock(&self) -> &SongClock {
        &self.clock
    }

    /// Mutably borrow the scheduler's [`SongClock`] (e.g. to apply BPM drift or
    /// latency offset updates).
    pub fn clock_mut(&mut self) -> &mut SongClock {
        &mut self.clock
    }

    /// Replace the scheduler's [`SongClock`] snapshot.
    pub fn set_clock(&mut self, clock: SongClock) {
        self.clock = clock;
    }

    /// Current late policy.
    pub fn late_policy(&self) -> LatePolicy {
        self.late_policy
    }

    /// Update the late policy.
    pub fn set_late_policy(&mut self, policy: LatePolicy) {
        self.late_policy = policy;
    }

    /// Number of cues still waiting to fire.
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Remove all pending cues.
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    /// Poll using the scheduler's internal [`SongClock`], returning full
    /// [`FiredCue`] metadata (including `late` and `lateness`) in ascending
    /// beat order. Each cue fires at most once.
    pub fn poll_fired(&mut self, media_now: Seconds) -> Vec<FiredCue> {
        let clock = self.clock;
        self.poll_fired_with_clock(media_now, &clock)
    }

    /// Poll against an externally owned [`SongClock`] snapshot, returning
    /// [`FiredCue`] metadata in ascending beat order. Each cue fires at most
    /// once.
    pub fn poll_fired_with_clock(
        &mut self,
        media_now: Seconds,
        clock: &SongClock,
    ) -> Vec<FiredCue> {
        let mut fired = Vec::new();
        let mut remaining = Vec::with_capacity(self.pending.len());

        for cue in self.pending.drain(..) {
            let target_media = clock.media_time_of_beat(cue.at_beat);
            let look_ahead = if cue.look_ahead > 0.0 {
                cue.look_ahead
            } else {
                DEFAULT_LOOK_AHEAD
            };

            if target_media <= media_now + look_ahead {
                let late = media_now > target_media;
                let lateness = if late { media_now - target_media } else { 0.0 };
                let drop_cue = match self.late_policy {
                    LatePolicy::FireMarkedLate => false,
                    LatePolicy::DropIfStalerThan { max_late_ms } => {
                        late && lateness > f64::from(max_late_ms) / 1000.0
                    }
                };
                if !drop_cue {
                    fired.push(FiredCue {
                        id: cue.id,
                        at_beat: cue.at_beat,
                        target_media,
                        late,
                        lateness,
                    });
                }
            } else {
                remaining.push(cue);
            }
        }

        self.pending = remaining;
        fired.sort_by(|a, b| {
            a.at_beat
                .total_cmp(&b.at_beat)
                .then_with(|| a.id.0.cmp(&b.id.0))
        });
        fired
    }
}

impl CueScheduler for MusicalCueScheduler {
    fn schedule(&mut self, cue: Cue) {
        if let Some(existing) = self.pending.iter_mut().find(|c| c.id == cue.id) {
            *existing = cue;
        } else {
            self.pending.push(cue);
        }
    }

    fn cancel(&mut self, id: CueId) -> bool {
        if let Some(pos) = self.pending.iter().position(|c| c.id == id) {
            self.pending.swap_remove(pos);
            true
        } else {
            false
        }
    }

    fn poll_due(&mut self, media_now: Seconds) -> Vec<CueId> {
        self.poll_fired(media_now)
            .into_iter()
            .map(|f| f.id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_replaces_cancels_and_fires_once_in_order() {
        let clock = SongClock::new(120.0, Meter::default(), 0.0);
        let mut sched = MusicalCueScheduler::new(clock);
        sched.schedule(Cue::at_beat(CueId(2), 4.0, 0.0)); // 2.0s, default la=0.1 -> due at 1.9s
        sched.schedule(Cue::at_beat(CueId(1), 2.0, 0.0)); // 1.0s -> due at 0.9s
        sched.schedule(Cue::at_beat(CueId(3), 3.0, 0.0)); // canceled
        assert!(sched.cancel(CueId(3)));
        assert!(!sched.cancel(CueId(3)));

        // Re-registering CueId(2) replaces it.
        sched.schedule(Cue::at_beat(CueId(2), 2.5, 0.0)); // 1.25s

        assert!(sched.poll_due(0.85).is_empty());
        assert_eq!(sched.poll_due(0.95), vec![CueId(1)]);
        // Never fires twice.
        assert!(sched.poll_due(1.05).is_empty());
        assert_eq!(sched.poll_due(1.20), vec![CueId(2)]);
        assert_eq!(sched.pending_count(), 0);
    }

    #[test]
    fn late_policies_fire_marked_late_and_drop_if_stale() {
        let clock = SongClock::new(120.0, Meter::default(), 0.0);
        // Default: FireMarkedLate
        let mut sched = MusicalCueScheduler::new(clock);
        sched.schedule(Cue::at_beat(CueId(10), 2.0, 0.1)); // target 1.0s
        let fired = sched.poll_fired(1.40); // host stalled 400ms past target
        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].id, CueId(10));
        assert!(fired[0].late);
        assert!((fired[0].lateness - 0.40).abs() < 1e-9);
        assert!(sched.poll_fired(1.50).is_empty());

        // DropIfStalerThan { max_late_ms: 150 }
        let mut dropping = MusicalCueScheduler::with_late_policy(
            clock,
            LatePolicy::DropIfStalerThan { max_late_ms: 150 },
        );
        dropping.schedule(Cue::at_beat(CueId(11), 2.0, 0.1)); // target 1.0s -> 400ms late -> dropped
        dropping.schedule(Cue::at_beat(CueId(12), 2.6, 0.1)); // target 1.3s -> 100ms late -> fires late
        let fired2 = dropping.poll_fired(1.40);
        assert_eq!(fired2.len(), 1);
        assert_eq!(fired2[0].id, CueId(12));
        assert!(fired2[0].late);
        assert_eq!(dropping.pending_count(), 0);
    }
}
