//! Track-level key decision harness: polls [`KeyDecision`] continuously while a
//! 16-bit PCM WAV file plays and prints the modal locked key (with Camelot code
//! and confidence), coverage, and first-lock time in the same shape as
//! `examples/tempo_decision.rs`.
//!
//! Usage: `cargo run --example key_decision -- path/to/file.wav`

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use nomoslock::input::PcmBlock;
use nomoslock::key::{Mode, MusicalKey, PitchClass};
use nomoslock::key_detector::KeyDecision;
use nomoslock::types::Confidence;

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

fn format_key(k: MusicalKey) -> String {
    let mode_str = match k.mode {
        Mode::Major => "major",
        Mode::Minor => "minor",
    };
    format!("{} {} ({})", k.tonic.name(), mode_str, k.camelot())
}

fn main() {
    let Some(arg) = env::args().nth(1) else {
        eprintln!("Usage: key_decision <path/to/audio.wav>");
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
    let mut decision = KeyDecision::new();
    let ch = usize::from(channels);
    let block_samples = BLOCK_FRAMES * ch;
    let mut frame_offset = 0_usize;
    let mut polls = 0_u64;
    let mut locked_polls = 0_u64;
    let mut counts = [0_u64; 24];
    let mut conf_sums = [0.0_f64; 24];
    let mut first_lock_at: Option<f64> = None;

    for chunk in samples.chunks(block_samples) {
        let block = PcmBlock {
            start: frame_offset as f64 / f64::from(sample_rate),
            sample_rate,
            channels,
            samples: chunk.to_vec(),
        };
        decision.push_pcm(&block);
        frame_offset += chunk.len() / ch;
        polls += 1;
        if let Some(est) = decision.current() {
            let now = frame_offset as f64 / f64::from(sample_rate);
            if first_lock_at.is_none() {
                first_lock_at = Some(now);
            }
            locked_polls += 1;
            let idx = (est.tonic as usize)
                + match est.mode {
                    Mode::Major => 0,
                    Mode::Minor => 12,
                };
            counts[idx] += 1;
            conf_sums[idx] += f64::from(est.confidence.score());
        }
    }

    let total_s = samples.len() as f64 / f64::from(sample_rate) / ch as f64;
    if locked_polls == 0 {
        println!(
            "{}: NO LOCK at any point ({:.0}s, {} polls)",
            path.display(),
            total_s,
            polls
        );
    } else {
        let (best_idx, &best_count) = counts.iter().enumerate().max_by_key(|&(_, c)| c).unwrap();
        let mean_conf = (conf_sums[best_idx] / best_count as f64) as f32;
        let modal = MusicalKey {
            tonic: PitchClass::from_index(best_idx % 12),
            mode: if best_idx < 12 {
                Mode::Major
            } else {
                Mode::Minor
            },
            confidence: Confidence::new(mean_conf),
        };
        let pct = 100.0 * locked_polls as f64 / polls as f64;
        println!(
            "{}: modal locked {} [conf {:.2}] | locked {:.0}% of track | first lock at {:.1}s of {:.0}s",
            path.display(),
            format_key(modal),
            mean_conf,
            pct,
            first_lock_at.unwrap_or(0.0),
            total_s
        );
    }
}
