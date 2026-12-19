//! Baxter's judging harness (not part of the product): polls the tempo
//! tracker continuously while a file plays, the way a real host would,
//! and reports how much of the track held a confident lock and at what
//! BPM. `tempo_check` only reads the final state, which for a live
//! 10-second-window tracker mostly measures the outro.
//!
//! Usage: `cargo run --example tempo_scan -- path/to/file.wav`

use std::env;
use std::fs;
use std::path::Path;
use std::process;

use lumi_core::analyzer::Analyzer;
use lumi_core::band_analyzer::BandAnalyzer;
use lumi_core::input::PcmBlock;
use lumi_core::onset_tempo::OnsetTempoTracker;
use lumi_core::tempo::TempoTracker;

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
    for pair in raw.as_chunks::<2>().0 {
        samples.push(f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0);
    }
    Ok((sr.ok_or("no fmt")?, ch.ok_or("no channels")?, samples))
}

fn main() {
    let Some(arg) = env::args().nth(1) else {
        eprintln!("Usage: tempo_scan <path/to/audio.wav>");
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
    let mut tracker = OnsetTempoTracker::new();
    let ch = usize::from(channels);
    let block_samples = BLOCK_FRAMES * ch;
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
        tracker.push(&frame);
        frame_offset += chunk.len() / ch;
        polls += 1;
        if let Some(est) = tracker.estimate() {
            let now = frame_offset as f64 / f64::from(sample_rate);
            if first_lock_at.is_none() {
                first_lock_at = Some(now);
            }
            locks.push(est.bpm);
        }
    }

    let total_s = samples.len() as f64 / f64::from(sample_rate) / ch as f64;
    if locks.is_empty() {
        println!(
            "{}: NO LOCK at any point ({:.0}s, {} polls)",
            path.display(),
            total_s,
            polls
        );
    } else {
        let mut sorted = locks.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted[sorted.len() / 2];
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
