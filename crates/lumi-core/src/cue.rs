//! Cue scheduling on musical time.
//!
//! Hosts register cues ("on bar 32, switch the scene") and the engine
//! fires them with look-ahead: a cue is delivered slightly *before* its
//! musical moment so the host can prepare the visual change to land
//! exactly on the beat.

use crate::types::Seconds;

/// A cue registered by a host. `id` is host-chosen and opaque.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CueId(pub u64);

/// A registered cue.
#[derive(Debug, Clone, Copy)]
pub struct Cue {
    /// Host-chosen identifier, returned when the cue fires.
    pub id: CueId,
    /// Musical beat at which the cue fires.
    pub at_beat: f64,
    /// How early (seconds of media time) to deliver it. Default look-ahead
    /// is applied by the scheduler when this is 0.
    pub look_ahead: Seconds,
}

/// Default look-ahead: enough for a host to prepare one visual change.
pub const DEFAULT_LOOK_AHEAD: Seconds = 0.1;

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
