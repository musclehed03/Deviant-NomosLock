//! Integration tests for latency calibration (`latency.rs`), musical cue
//! scheduling (`cue.rs`), and the beat-synced modulation bus (`modulation.rs`).

use std::f32::consts::TAU;
use std::fs;
use std::path::Path;

use lumi_core::clock::SongClock;
use lumi_core::cue::{Cue, CueId, CueScheduler, LatePolicy, MusicalCueScheduler};
use lumi_core::input::{EnergyFrame, PcmBlock};
use lumi_core::latency::{
    detect_click_onsets_pcm, estimate_offset_against_grid, estimate_offset_from_pairs,
    CalibrationFailure, CalibrationState, HostCalibrationSession, LatencyCalibrator,
};
use lumi_core::modulation::{
    EnvelopeFollower, LfoWaveform, ModCaps, ModRoute, ModSource, ModulationBus, MusicalLfo,
    MusicalRate, ParamId, Polarity, SignalKind,
};
use lumi_core::types::{Meter, Seconds};

const SR: u32 = 44_100;

/// Render a deterministic 120 BPM percussive click/drum track at 44.1 kHz
/// shifted by `shift_ms` relative to beat 0 at `anchor_s`.
fn render_shifted_beat_pcm(
    bpm: f64,
    anchor_s: Seconds,
    duration_s: Seconds,
    shift_ms: f64,
) -> Vec<PcmBlock> {
    let n = (f64::from(SR) * duration_s) as usize;
    let mut samples = vec![0.0_f32; n];
    let beat_dur = 60.0 / bpm;
    let shift_s = shift_ms / 1000.0;

    let mut beat_idx = 0_usize;
    loop {
        let t_hit = anchor_s + beat_idx as f64 * beat_dur + shift_s;
        if t_hit >= duration_s - 0.05 {
            break;
        }
        if t_hit >= 0.0 {
            let start = (t_hit * f64::from(SR)).round() as usize;
            let click_len = (0.025 * f64::from(SR)) as usize;
            for k in 0..click_len {
                if start + k >= n {
                    break;
                }
                let dt = k as f32 / SR as f32;
                let env = (-dt * 180.0).exp();
                samples[start + k] += (TAU * 1200.0 * dt).sin() * env * 0.85;
            }
        }
        beat_idx += 1;
    }

    samples
        .chunks(1024)
        .enumerate()
        .map(|(i, chunk)| PcmBlock {
            start: (i * 1024) as f64 / f64::from(SR),
            sample_rate: SR,
            channels: 1,
            samples: chunk.to_vec(),
        })
        .collect()
}

/// Shift raw mono PCM samples by `shift_ms` (positive = pad leading zeros,
/// negative = drop leading samples) and slice into `PcmBlock`s.
fn shift_pcm_samples(raw: &[f32], sr: u32, shift_ms: f64) -> Vec<PcmBlock> {
    let shift_samples = ((shift_ms / 1000.0) * f64::from(sr)).round() as isize;
    let mut out = vec![0.0_f32; raw.len()];
    for (i, slot) in out.iter_mut().enumerate() {
        let src = i as isize - shift_samples;
        if src >= 0 && (src as usize) < raw.len() {
            *slot = raw[src as usize];
        }
    }
    out.chunks(1024)
        .enumerate()
        .map(|(i, chunk)| PcmBlock {
            start: (i * 1024) as f64 / f64::from(sr),
            sample_rate: sr,
            channels: 1,
            samples: chunk.to_vec(),
        })
        .collect()
}

fn read_wav_mono_pcm16(path: &Path) -> Option<(u32, Vec<f32>)> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12_usize;
    let (mut sr, mut ch) = (None, None);
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return None;
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " && chunk.len() >= 16 {
            ch = Some(u16::from_le_bytes(chunk[2..4].try_into().ok()?));
            sr = Some(u32::from_le_bytes(chunk[4..8].try_into().ok()?));
        } else if id == b"data" {
            data = Some(chunk);
        }
        pos += size + (size & 1);
    }
    let raw = data?;
    let ch = usize::from(ch?);
    let sr = sr?;
    let mut samples = Vec::with_capacity(raw.len() / (2 * ch));
    for frame in raw.chunks_exact(2 * ch) {
        let mut acc = 0.0_f32;
        for c in 0..ch {
            let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
            acc += f32::from(s) / 32768.0;
        }
        samples.push(acc / ch as f32);
    }
    Some((sr, samples))
}

#[test]
fn latency_recovers_plus35ms_and_minus20ms_shifts_and_rejects_scatter() {
    let clock = SongClock::new(120.0, Meter::default(), 0.5);

    // 1. Synthetic shifted PCM audio (+35 ms and -20 ms)
    let blocks_pos = render_shifted_beat_pcm(120.0, 0.5, 10.0, 35.0);
    let onsets_pos = detect_click_onsets_pcm(&blocks_pos, 0.20);
    let est_pos = estimate_offset_against_grid(&onsets_pos, &clock).expect("should recover +35 ms");
    assert!(
        (est_pos.offset_ms - 35.0).abs() <= 5.0,
        "expected +35 ms ± 5 ms, got {:.2} ms (mad={:.2})",
        est_pos.offset_ms,
        est_pos.mad_ms
    );

    let blocks_neg = render_shifted_beat_pcm(120.0, 0.5, 10.0, -20.0);
    let onsets_neg = detect_click_onsets_pcm(&blocks_neg, 0.20);
    let est_neg = estimate_offset_against_grid(&onsets_neg, &clock).expect("should recover -20 ms");
    assert!(
        (est_neg.offset_ms - (-20.0)).abs() <= 5.0,
        "expected -20 ms ± 5 ms, got {:.2} ms (mad={:.2})",
        est_neg.offset_ms,
        est_neg.mad_ms
    );

    // 2. If real corpus/120_straight.wav exists, re-render it shifted +35 ms and -20 ms
    //    and verify the relative shift against its unshifted baseline within ±5 ms!
    let corpus_wav = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/120_straight.wav");
    if let Some((sr, raw)) = read_wav_mono_pcm16(&corpus_wav) {
        let base_blocks = shift_pcm_samples(&raw, sr, 0.0);
        let pos_blocks = shift_pcm_samples(&raw, sr, 35.0);
        let neg_blocks = shift_pcm_samples(&raw, sr, -20.0);

        let base_onsets = detect_click_onsets_pcm(&base_blocks, 0.25);
        let pos_onsets = detect_click_onsets_pcm(&pos_blocks, 0.25);
        let neg_onsets = detect_click_onsets_pcm(&neg_blocks, 0.25);

        let est_c_pos =
            estimate_offset_from_pairs(&base_onsets, &pos_onsets).expect("corpus +35ms");
        let est_c_neg =
            estimate_offset_from_pairs(&base_onsets, &neg_onsets).expect("corpus -20ms");
        assert!(
            (est_c_pos.offset_ms - 35.0).abs() <= 5.0,
            "corpus +35 ms recovered as {:.2} ms",
            est_c_pos.offset_ms
        );
        assert!(
            (est_c_neg.offset_ms - (-20.0)).abs() <= 5.0,
            "corpus -20 ms recovered as {:.2} ms",
            est_c_neg.offset_ms
        );
    }

    // 3. Scattered random-shift onsets return None AND fail HostCalibrationSession
    let mut lcg: u64 = 0xdead_beef_cafe_babe;
    let mut session = HostCalibrationSession::new(0.0);
    let emitted = session.start_periodic_clicks(1.0, 0.5, 20);
    let mut random_onsets = Vec::new();
    for &t in &emitted {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((lcg >> 33) as f64) / (u32::MAX as f64);
        let jitter = (u - 0.5) * 0.45; // ±225 ms uniform scatter
        session.record_response(t + jitter);
        random_onsets.push(t + jitter);
    }
    assert!(estimate_offset_against_grid(&random_onsets, &clock).is_none());
    assert_eq!(
        session.finish(),
        Err(CalibrationFailure::EvidenceTooScattered)
    );
    assert_eq!(
        session.state(),
        CalibrationState::Failed(CalibrationFailure::EvidenceTooScattered)
    );
    assert!(session.profile().is_none());

    // 4. Clean host round-trip calibration stores and applies to SongClock
    session.reset();
    let clicks = session.start_periodic_clicks(0.5, 0.5, 12);
    for (idx, &t) in clicks.iter().enumerate() {
        // Inject 2 wild outliers; median must ignore them
        let noise = if idx == 3 {
            0.220
        } else if idx == 8 {
            -0.190
        } else {
            0.0
        };
        session.record_response(t + 0.035 + noise);
    }
    let (profile, _est) = session.finish().expect("clean session succeeds");
    assert!((profile.total_offset_ms() - 35.0).abs() <= 1.0);
    assert_eq!(session.calibrate(), profile);
}

#[test]
fn cues_fire_once_in_order_across_tempo_change_drift_and_odd_meters() {
    // 1. Meter 3/4 (3 beats/bar): bar 1 beat 0 = beat 3.0, bar 2 beat 1 = beat 7.0
    let meter_3_4 = Meter::new(3);
    let clock_3_4 = SongClock::new(120.0, meter_3_4, 0.0);
    let mut sched_3_4 = MusicalCueScheduler::new(clock_3_4);
    sched_3_4.schedule(Cue::at_bar_beat(CueId(1), 1, 0.0, meter_3_4, 0.05)); // beat 3.0 -> 1.5s
    sched_3_4.schedule(Cue::at_bar_beat(CueId(2), 2, 1.0, meter_3_4, 0.05)); // beat 7.0 -> 3.5s

    let mut fired_3_4 = Vec::new();
    for step in 0..=400 {
        let t = step as f64 * 0.01;
        for f in sched_3_4.poll_fired(t) {
            assert!(!f.late);
            assert!((f.target_media - t).abs() <= 0.06);
            fired_3_4.push((f.id, f.at_beat));
        }
    }
    assert_eq!(fired_3_4, vec![(CueId(1), 3.0), (CueId(2), 7.0)]);

    // 2. Meter 6/8 (6 beats/bar): bar 1 beat 0 = beat 6.0, bar 1 beat 3 = beat 9.0
    let meter_6_8 = Meter::new(6);
    let clock_6_8 = SongClock::new(120.0, meter_6_8, 0.0);
    let mut sched_6_8 = MusicalCueScheduler::new(clock_6_8);
    sched_6_8.schedule(Cue::at_bar_beat(CueId(10), 1, 0.0, meter_6_8, 0.05)); // beat 6.0
    sched_6_8.schedule(Cue::at_bar_beat(CueId(11), 1, 3.0, meter_6_8, 0.05)); // beat 9.0
    assert_eq!(sched_6_8.poll_due(2.90), Vec::<CueId>::new());
    assert_eq!(sched_6_8.poll_due(2.96), vec![CueId(10)]); // 3.0s - 0.05s = 2.95s
    assert_eq!(sched_6_8.poll_due(4.46), vec![CueId(11)]); // 4.5s - 0.05s = 4.45s
    assert_eq!(sched_6_8.pending_count(), 0);

    // 3. Tempo change (120 -> 90 BPM at t=2.0s / beat 4.0): cue at beat 8.0 must
    //    shift from 4.0s (old 120 BPM) to 2.0 + 4 * (60/90) = 4.6667s!
    let mut clock_tc = SongClock::new(120.0, Meter::default(), 0.0);
    let mut sched_tc = MusicalCueScheduler::new(clock_tc);
    sched_tc.schedule(Cue::at_beat(CueId(20), 8.0, 0.05));
    clock_tc.set_bpm_preserving_phase(90.0, 2.0);
    sched_tc.set_clock(clock_tc);
    // At old 120 BPM time (4.0s), cue must NOT have fired yet!
    assert!(sched_tc.poll_fired(4.0).is_empty());
    let expected_t = 2.0 + 4.0 * (60.0 / 90.0);
    let fired_tc = sched_tc.poll_fired(expected_t - 0.02);
    assert_eq!(fired_tc.len(), 1);
    assert_eq!(fired_tc[0].id, CueId(20));
    assert!((fired_tc[0].target_media - expected_t).abs() < 1e-6);

    // 4. Continuous drift_120_126 grid over 20 seconds: schedule cues every 4 beats
    //    up to beat 36 and verify every single cue fires exactly once, in order,
    //    on the drifted musical grid.
    let mut drift_clock = SongClock::new(120.0, Meter::default(), 0.0);
    let mut drift_sched = MusicalCueScheduler::with_late_policy(
        drift_clock,
        LatePolicy::FireMarkedLate,
    );
    let target_beats: Vec<f64> = (1..=9).map(|bar| bar as f64 * 4.0).collect();
    for (idx, &b) in target_beats.iter().enumerate() {
        drift_sched.schedule(Cue::at_beat(CueId(100 + idx as u64), b, 0.04));
    }

    let mut drift_fired = Vec::new();
    let total_s = 20.0;
    let dt = 0.01;
    let steps = (total_s / dt) as usize;
    for s in 0..=steps {
        let t = s as f64 * dt;
        // Update BPM smoothly every 0.25 s along 120 -> 126 BPM ramp
        if s > 0 && s % 25 == 0 {
            let bpm = 120.0 + 6.0 * (t / total_s).min(1.0);
            drift_clock.set_bpm_preserving_phase(bpm, t);
        }
        for f in drift_sched.poll_fired_with_clock(t, &drift_clock) {
            assert!(!f.late, "unexpected late cue {:?} at t={t}", f);
            let actual_beat = drift_clock.position_at(f.target_media).beat;
            assert!(
                (actual_beat - f.at_beat).abs() < 1e-6,
                "cue beat mismatch: {actual_beat} vs {}",
                f.at_beat
            );
            drift_fired.push((f.id, f.at_beat));
        }
    }
    assert_eq!(drift_fired.len(), target_beats.len());
    for (idx, &(id, b)) in drift_fired.iter().enumerate() {
        assert_eq!(id, CueId(100 + idx as u64));
        assert_eq!(b, target_beats[idx]);
    }
}

#[test]
fn modulation_phase_continuity_across_120_126_drift_and_envelope_tracking() {
    let mut drift_clock = SongClock::new(120.0, Meter::new(3), 0.0);
    let mut bus = ModulationBus::with_caps(ModCaps::default());
    let lfo_beat = bus.add_lfo(MusicalLfo::new(LfoWaveform::Sine, MusicalRate::PerBeat(1.0)));
    let lfo_bar = bus.add_lfo(MusicalLfo::new(LfoWaveform::SawUp, MusicalRate::PerBar(1.0)));
    let lfo_half = bus.add_lfo(MusicalLfo::new(
        LfoWaveform::Triangle,
        MusicalRate::PerBeat(0.5),
    ));

    bus.add_route(ModRoute {
        source: ModSource::Lfo(lfo_beat),
        target: ParamId(1),
        depth: 1.0,
        polarity: Polarity::Unipolar,
    });
    bus.add_route(ModRoute {
        source: ModSource::Lfo(lfo_bar),
        target: ParamId(2),
        depth: 1.0,
        polarity: Polarity::Bipolar,
    });
    bus.add_route(ModRoute {
        source: ModSource::Lfo(lfo_half),
        target: ParamId(3),
        depth: 0.8,
        polarity: Polarity::Unipolar,
    });
    bus.add_route(ModRoute {
        source: ModSource::Signal(SignalKind::EnergyLow),
        target: ParamId(4),
        depth: 1.0,
        polarity: Polarity::Unipolar,
    });

    // Step across 10 s of 120 -> 126 BPM drift at 5 ms resolution; verify LFO
    // continuity (no phase jump when BPM updates) and exact musical-phase match.
    let mut prev_sine: Option<f32> = None;
    let total_s = 10.0;
    let dt = 0.005;
    let steps = (total_s / dt) as usize;
    let ref_lfo = MusicalLfo::new(LfoWaveform::Sine, MusicalRate::PerBeat(1.0));
    let mut out_buf = Vec::new();

    for s in 0..=steps {
        let t = s as f64 * dt;
        if s > 0 && s % 50 == 0 {
            let bpm = 120.0 + 6.0 * (t / total_s);
            drift_clock.set_bpm_preserving_phase(bpm, t);
        }
        bus.evaluate_into(&drift_clock, t, &mut out_buf);
        let sine_val = out_buf[0].value;
        // Exact stability: value depends ONLY on musical position, never drift history.
        let pos = drift_clock.position_at(t);
        let expected = ref_lfo.eval_at(pos, Meter::new(3));
        assert!(
            (sine_val - expected).abs() < 1e-6,
            "LFO mismatch at t={t}: {sine_val} vs {expected}"
        );
        if let Some(p) = prev_sine {
            // In 5 ms at 126 BPM (~0.0105 beats), max sine delta is <= pi * 0.0105 ≈ 0.034.
            assert!(
                (sine_val - p).abs() <= 0.05,
                "phase discontinuity across drift at t={t}: {p} -> {sine_val}"
            );
        }
        prev_sine = Some(sine_val);
    }

    // Envelope follower step response inside ModulationBus
    let mut env_bus = ModulationBus::new();
    env_bus.set_envelope_times(0.020, 0.100);
    let mut env_direct = EnvelopeFollower::new(0.020, 0.100);
    for i in 0..10 {
        let frame = EnergyFrame {
            at: i as f64 * 0.010,
            bands: [1.0, 0.5, 0.25],
            rms: 0.8,
        };
        env_bus.push_energy(&frame);
        let dt_step = if i == 0 { 0.020 } else { 0.010 };
        env_direct.update(1.0, dt_step);
    }
    let clock = SongClock::new(120.0, Meter::default(), 0.0);
    let sig_low = env_bus.signal(SignalKind::EnergyLow, &clock, 0.10).value;
    assert!(
        (sig_low - env_direct.value()).abs() < 1e-5 && sig_low > 0.98,
        "envelope follower step mismatch: sig={sig_low}, direct={}",
        env_direct.value()
    );

    // Determinism check: identical clock + inputs -> identical output
    let mut clone_a = ModulationBus::new();
    let idx_a = clone_a.add_lfo(MusicalLfo::new(
        LfoWaveform::Triangle,
        MusicalRate::PerBeat(2.0),
    ));
    clone_a.add_route(ModRoute {
        source: ModSource::Lfo(idx_a),
        target: ParamId(99),
        depth: 1.5,
        polarity: Polarity::Bipolar,
    });
    let mut clone_b = clone_a.clone();
    assert_eq!(
        clone_a.evaluate(&drift_clock, 3.75),
        clone_b.evaluate(&drift_clock, 3.75)
    );
}
