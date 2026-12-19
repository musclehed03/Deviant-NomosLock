//! Corpus runner: decode a 16-bit PCM WAV file, feed 1024-sample blocks
//! through `BandAnalyzer` + `OnsetTempoTracker`, and print the final tempo
//! estimate (or "no confident tempo").
//!
//! Usage: `cargo run --example tempo_check -- path/to/file.wav`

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

struct WavPcm {
    sample_rate: u32,
    channels: u16,
    samples: Vec<f32>,
}

fn read_wav_pcm16(path: &Path) -> Result<WavPcm, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_string());
    }

    let mut pos = 12_usize;
    let mut sample_rate = None;
    let mut channels = None;
    let mut bits_per_sample = None;
    let mut audio_format = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("truncated WAV chunk".to_string());
        }
        let chunk = &bytes[pos..pos + size];
        if id == b"fmt " && chunk.len() >= 16 {
            audio_format = Some(u16::from_le_bytes(chunk[0..2].try_into().unwrap()));
            channels = Some(u16::from_le_bytes(chunk[2..4].try_into().unwrap()));
            sample_rate = Some(u32::from_le_bytes(chunk[4..8].try_into().unwrap()));
            bits_per_sample = Some(u16::from_le_bytes(chunk[14..16].try_into().unwrap()));
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
        // Chunks are 2-byte aligned in RIFF.
        pos += size + (size & 1);
    }

    if audio_format != Some(1) {
        return Err(format!(
            "unsupported WAV audio format: {audio_format:?} (expected PCM = 1)"
        ));
    }
    if bits_per_sample != Some(16) {
        return Err(format!(
            "unsupported bit depth: {bits_per_sample:?} (expected 16-bit PCM)"
        ));
    }
    let sample_rate = sample_rate.ok_or_else(|| "missing fmt chunk".to_string())?;
    let channels = channels.ok_or_else(|| "missing channel count".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("invalid WAV sample rate or channel count".to_string());
    }
    let raw = data_slice.ok_or_else(|| "missing data chunk".to_string())?;

    let mut samples = Vec::with_capacity(raw.len() / 2);
    for &[lo, hi] in raw.as_chunks::<2>().0 {
        let s = i16::from_le_bytes([lo, hi]);
        samples.push(f32::from(s) / 32768.0);
    }

    Ok(WavPcm {
        sample_rate,
        channels,
        samples,
    })
}

fn main() {
    let Some(arg) = env::args().nth(1) else {
        eprintln!("Usage: tempo_check <path/to/audio.wav>");
        process::exit(2);
    };

    let path = Path::new(&arg);
    let wav = match read_wav_pcm16(path) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    };

    let mut analyzer = BandAnalyzer::new();
    let mut tracker = OnsetTempoTracker::new();

    let ch = usize::from(wav.channels);
    let block_samples = BLOCK_FRAMES * ch;
    let mut frame_offset = 0_usize;

    for chunk in wav.samples.chunks(block_samples) {
        let block = PcmBlock {
            start: frame_offset as f64 / f64::from(wav.sample_rate),
            sample_rate: wav.sample_rate,
            channels: wav.channels,
            samples: chunk.to_vec(),
        };
        let frame = analyzer.analyze(&block);
        tracker.push(&frame);
        frame_offset += chunk.len() / ch;
    }

    match tracker.estimate() {
        Some(est) => {
            let oct = if est.octave_corrected {
                " [octave_corrected]"
            } else {
                ""
            };
            println!(
                "{}: {:.2} BPM (confidence {:.2}){}",
                path.display(),
                est.bpm,
                est.confidence.score(),
                oct
            );
        }
        None => {
            println!("{}: no confident tempo", path.display());
        }
    }
}
