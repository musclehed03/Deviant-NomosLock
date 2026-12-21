//! Track-level decision harness: polls [`TempoDecision`] continuously while a
//! 16-bit PCM WAV file plays and prints median locked BPM, coverage, and
//! first-lock time in the same format as `examples/tempo_scan.rs`.
//!
//! Usage:
//!   `cargo run --example tempo_decision -- path/to/file.wav`
//!   `cargo run --example tempo_decision -- --best-effort path/to/file.wav`
//!   `cargo run --example tempo_decision -- --full-track path/to/file.wav`

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use nomoslock::analyzer::{AnalysisFrame, Analyzer};
use nomoslock::band_analyzer::BandAnalyzer;
use nomoslock::input::PcmBlock;
use nomoslock::onset_tempo::{TempoDecision, TempoReadout};

const BLOCK_FRAMES: usize = 1024;

fn read_wav_pcm16(path: &Path) -> Result<(u32, u16, Vec<f32>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read: {e}"))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not RIFF/WAVE".into());
    }
    let mut pos = 12_usize;
    let (mut sr, mut ch, mut data) = (None, None, None);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("truncated".into());
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " && chunk.len() >= 16 {
            ch = Some(u16::from_le_bytes(chunk[2..4].try_into().unwrap()));
            sr = Some(u32::from_le_bytes(chunk[4..8].try_into().unwrap()));
        } else if id == b"data" {
            data = Some(chunk);
        }
        pos += size + (size & 1);
    }
    let raw = data.ok_or("no data chunk")?;
    let mut samples = Vec::with_capacity(raw.len() / 2);
    for &[lo, hi] in raw.as_chunks::<2>().0 {
        samples.push(f32::from(i16::from_le_bytes([lo, hi])) / 32768.0);
    }
    Ok((sr.ok_or("no fmt")?, ch.ok_or("no channels")?, samples))
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut best_effort_mode = false;
    let mut full_track_mode = false;
    let mut wav_arg: Option<String> = None;
    for a in args {
        if a == "--best-effort" {
            best_effort_mode = true;
        } else if a == "--full-track" {
            full_track_mode = true;
        } else if wav_arg.is_none() {
            wav_arg = Some(a);
        } else {
            eprintln!("Usage: tempo_decision [--best-effort | --full-track] <path/to/audio.wav>");
            process::exit(2);
        }
    }
    if best_effort_mode && full_track_mode {
        eprintln!("error: --best-effort and --full-track are mutually exclusive");
        process::exit(2);
    }
    let Some(arg) = wav_arg else {
        eprintln!("Usage: tempo_decision [--best-effort | --full-track] <path/to/audio.wav>");
        process::exit(2);
    };
    let path = Path::new(&arg);
    let (sample_rate, channels, samples) = match read_wav_pcm16(path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };
    let mut analyzer = BandAnalyzer::new();
    let ch = usize::from(channels);
    let block_samples = BLOCK_FRAMES * ch;
    let total_s = samples.len() as f64 / f64::from(sample_rate) / ch as f64;

    if full_track_mode {
        let mut frame_offset = 0_usize;
        let mut frames: Vec<AnalysisFrame> = Vec::with_capacity(samples.len() / block_samples + 1);
        for chunk in samples.chunks(block_samples) {
            let block = PcmBlock {
                start: frame_offset as f64 / f64::from(sample_rate),
                sample_rate,
                channels,
                samples: chunk.to_vec(),
            };
            frames.push(analyzer.analyze(&block));
            frame_offset += chunk.len() / ch;
        }
        match TempoDecision::analyze_track(&frames) {
            Some(est) => {
                println!(
                    "{}: full-track locked {:.2} BPM | conf {:.2} ({:.0}s, {} frames)",
                    path.display(),
                    est.bpm,
                    est.confidence.score(),
                    total_s,
                    frames.len()
                );
            }
            None => {
                println!(
                    "{}: full-track NO LOCK ({:.0}s, {} frames)",
                    path.display(),
                    total_s,
                    frames.len()
                );
            }
        }
        return;
    }

    let mut decision = TempoDecision::new();
    let mut frame_offset = 0_usize;
    let mut polls = 0_u64;
    let mut locks: Vec<f64> = Vec::new();
    let mut first_lock_at: Option<f64> = None;

    for chunk in samples.chunks(block_samples) {
        let block = PcmBlock {
            start: frame_offset as f64 / f64::from(sample_rate),
            sample_rate,
            channels,
            samples: chunk.to_vec(),
        };
        let frame = analyzer.analyze(&block);
        decision.push(&frame);
        frame_offset += chunk.len() / ch;
        polls += 1;
        if let Some(base) = decision.base_locked() {
            let now = frame_offset as f64 / f64::from(sample_rate);
            if first_lock_at.is_none() {
                first_lock_at = Some(now);
            }
            locks.push(base.bpm);
        }
    }

    if locks.is_empty() {
        if best_effort_mode {
            if let Some(TempoReadout::BestEffort(be)) = decision.best_effort() {
                println!(
                    "{}: best-effort {:.2} BPM | conf {:.2} | windows {} | span {:.1}s | NO STRICT LOCK ({:.0}s, {} polls)",
                    path.display(),
                    be.bpm,
                    be.confidence.score(),
                    be.recurring_windows,
                    be.agreement_span_s,
                    total_s,
                    polls
                );
                return;
            }
        }
        println!(
            "{}: NO LOCK at any point ({:.0}s, {} polls)",
            path.display(),
            total_s,
            polls
        );
    } else {
        let mut sorted = locks.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let base_median = sorted[sorted.len() / 2];
        // Apply track-level accent-grid metrical-level arbitration against the
        // track's full accumulated onset record (never alters period or lock/abstain).
        let arb_ratio = decision.arbitrate_level(base_median);
        let median = (base_median * arb_ratio).clamp(40.0, 240.0);
        let pct = 100.0 * locks.len() as f64 / polls as f64;
        println!(
            "{}: median locked {:.2} BPM | locked {:.0}% of track | first lock at {:.1}s of {:.0}s",
            path.display(),
            median,
            pct,
            first_lock_at.unwrap_or(0.0),
            total_s
        );
    }
}
