//! Scaffold smoke tests: the crate loads, the clock math is real, and the
//! DJ planner behaves on the cases a performer would hit first.

use lumi_core::clock::SongClock;
use lumi_core::dj::{plan_transition, TrackProfile, TransitionKind};
use lumi_core::types::Meter;

#[test]
fn clock_positions_are_consistent() {
    let clock = SongClock::new(120.0, Meter::default(), 0.0);
    let pos = clock.position_at(1.0);
    assert_eq!(pos.beat, 2.0);
    assert_eq!(pos.bar, 0);
}

#[test]
fn planner_never_forces_a_car_crash() {
    let slow = TrackProfile {
        bpm: 85.0,
        key: None,
        first_downbeat: 0.0,
        is_music_video: false,
    };
    let fast = TrackProfile {
        bpm: 150.0,
        key: None,
        first_downbeat: 0.0,
        is_music_video: true,
    };
    let plan = plan_transition(&slow, &fast);
    assert_eq!(plan.kind, TransitionKind::BarCut);
}
