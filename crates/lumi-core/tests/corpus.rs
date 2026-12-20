//! Ground-truth corpus tests for `BandAnalyzer` + `OnsetTempoTracker` + `TempoDecision`.
//!
//! Reads `corpus/manifest.json` from the workspace root and runs every
//! available WAV through the 1024-sample block pipeline:
//! - Files with a numeric `expected_bpm`: estimate must be within ±2 BPM of
//!   expected (including long-tail gongs, drones, music box, jaw harp, mbira,
//!   and wave-2 exotic instruments).
//! - `drift_120_126.wav`: estimate must land in 120..=127 BPM.
//! - Files with `expected_bpm: null` (`nobeat_noise`, `theremin_probe`,
//!   `khoomei_probe`, `didge_pure`, `leslie_probe`, `rainstick_probe`,
//!   `xaphoon_probe`): estimate must be `None`.
//! - If `corpus/` or any WAV is missing, skip gracefully.

use std::fs;
use std::path::{Path, PathBuf};

use lumi_core::analyzer::{AnalysisFrame, Analyzer};
use lumi_core::band_analyzer::BandAnalyzer;
use lumi_core::input::PcmBlock;
use lumi_core::onset_tempo::{OnsetTempoTracker, TempoDecision};
use lumi_core::tempo::{TempoEstimate, TempoTracker};

const BLOCK_FRAMES: usize = 1024;
const BPM_TOLERANCE: f64 = 2.0;

#[derive(Debug)]
enum ExpectedBpm {
    Numeric(f64),
    Null,
    Other,
}

#[derive(Debug)]
struct ManifestEntry {
    file: String,
    expected_bpm: ExpectedBpm,
}

struct WavPcm {
    sample_rate: u32,
    channels: u16,
    samples: Vec<f32>,
}

fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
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
        pos += size + (size & 1);
    }

    if audio_format != Some(1) || bits_per_sample != Some(16) {
        return Err("expected 16-bit PCM WAV".to_string());
    }
    let sample_rate = sample_rate.ok_or_else(|| "missing fmt chunk".to_string())?;
    let channels = channels.ok_or_else(|| "missing channels".to_string())?;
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

/// Minimal std-only parser for `corpus/manifest.json`'s `"files"` array.
fn parse_manifest(text: &str) -> Vec<ManifestEntry> {
    let Some(files_idx) = text.find("\"files\"") else {
        return Vec::new();
    };
    let rest = &text[files_idx..];
    let Some(arr_start) = rest.find('[') else {
        return Vec::new();
    };
    let rest = &rest[arr_start + 1..];

    let mut entries = Vec::new();
    let mut cursor = 0_usize;
    let bytes = rest.as_bytes();

    while cursor < bytes.len() {
        match bytes[cursor] {
            b']' => break,
            b'{' => {
                if let Some(end_rel) = rest[cursor..].find('}') {
                    let obj = &rest[cursor + 1..cursor + end_rel];
                    if let Some(file) = extract_json_string(obj, "file") {
                        let expected_bpm = extract_expected_bpm(obj);
                        entries.push(ManifestEntry { file, expected_bpm });
                    }
                    cursor += end_rel + 1;
                } else {
                    break;
                }
            }
            _ => cursor += 1,
        }
    }

    entries
}

fn extract_json_value<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let key_idx = obj.find(&needle)?;
    let after_key = &obj[key_idx + needle.len()..];
    let colon_idx = after_key.find(':')?;
    let val = after_key[colon_idx + 1..].trim_start();
    if let Some(stripped) = val.strip_prefix('"') {
        let end = stripped.find('"')?;
        Some(&val[..end + 2])
    } else {
        let end = val
            .find(|c: char| c == ',' || c == '}' || c.is_whitespace())
            .unwrap_or(val.len());
        Some(&val[..end])
    }
}

fn extract_json_string(obj: &str, key: &str) -> Option<String> {
    let raw = extract_json_value(obj, key)?;
    let inner = raw.strip_prefix('"')?.strip_suffix('"')?;
    Some(inner.to_string())
}

fn extract_expected_bpm(obj: &str) -> ExpectedBpm {
    let Some(raw) = extract_json_value(obj, "expected_bpm") else {
        return ExpectedBpm::Other;
    };
    if raw == "null" {
        ExpectedBpm::Null
    } else if raw.starts_with('"') {
        ExpectedBpm::Other
    } else if let Ok(v) = raw.parse::<f64>() {
        ExpectedBpm::Numeric(v)
    } else {
        ExpectedBpm::Other
    }
}

fn analyze_wav_with<T: TempoTracker>(path: &Path, tracker: &mut T) -> Option<TempoEstimate> {
    let wav = read_wav_pcm16(path).expect("valid 16-bit PCM WAV");
    let mut analyzer = BandAnalyzer::new();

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

    tracker.estimate()
}

fn run_corpus_check<F, T>(label: &str, mut make_tracker: F)
where
    F: FnMut() -> T,
    T: TempoTracker,
{
    let dir = corpus_dir();
    let manifest_path = dir.join("manifest.json");
    let Ok(manifest_text) = fs::read_to_string(&manifest_path) else {
        eprintln!(
            "skipping corpus test: {} not found",
            manifest_path.display()
        );
        return;
    };

    let entries = parse_manifest(&manifest_text);
    assert!(
        !entries.is_empty(),
        "manifest.json parsed zero entries from {}",
        manifest_path.display()
    );

    let mut tested = 0_usize;

    for entry in &entries {
        let wav_path = dir.join(&entry.file);
        if !wav_path.exists() {
            eprintln!("skipping missing corpus WAV: {}", wav_path.display());
            continue;
        }

        let mut tracker = make_tracker();
        let est = analyze_wav_with(&wav_path, &mut tracker);

        match entry.expected_bpm {
            ExpectedBpm::Numeric(expected) => {
                tested += 1;
                let got = est.unwrap_or_else(|| {
                    panic!(
                        "[{label}] {}: expected {:.1} BPM, got None (no confident tempo)",
                        entry.file, expected
                    )
                });
                assert!(
                    (got.bpm - expected).abs() <= BPM_TOLERANCE,
                    "[{label}] {}: expected {:.1} BPM (±{:.1}), got {:.2} BPM \
                     (conf={:.2}, octave_corrected={})",
                    entry.file,
                    expected,
                    BPM_TOLERANCE,
                    got.bpm,
                    got.confidence.score(),
                    got.octave_corrected
                );
            }
            ExpectedBpm::Null => {
                tested += 1;
                assert!(
                    est.is_none(),
                    "[{label}] {}: expected None (no confident tempo), got {:?}",
                    entry.file,
                    est
                );
            }
            ExpectedBpm::Other if entry.file == "drift_120_126.wav" => {
                tested += 1;
                let got = est.unwrap_or_else(|| {
                    panic!(
                        "[{label}] {}: expected drift tempo in 120..=127 BPM, got None",
                        entry.file
                    )
                });
                assert!(
                    (120.0..=127.0).contains(&got.bpm),
                    "[{label}] {}: expected 120..=127 BPM, got {:.2} BPM (conf={:.2})",
                    entry.file,
                    got.bpm,
                    got.confidence.score()
                );
            }
            ExpectedBpm::Other => {}
        }
    }

    // Also verify preecho_140.wav if present alongside the manifest corpus.
    let preecho = dir.join("preecho_140.wav");
    if preecho.exists() {
        tested += 1;
        let mut tracker = make_tracker();
        let got = analyze_wav_with(&preecho, &mut tracker)
            .unwrap_or_else(|| panic!("[{label}] preecho_140.wav: expected 140 BPM, got None"));
        assert!(
            (got.bpm - 140.0).abs() <= BPM_TOLERANCE,
            "[{label}] preecho_140.wav: expected 140.0 ±{BPM_TOLERANCE}, got {:.2}",
            got.bpm
        );
    }

    if tested == 0 {
        eprintln!("skipping corpus assertions: no corpus WAV files present");
    }
}

#[test]
fn corpus_tempo_matches_manifest() {
    run_corpus_check("OnsetTempoTracker", OnsetTempoTracker::new);
}

#[test]
fn corpus_decision_matches_manifest() {
    run_corpus_check("TempoDecision", TempoDecision::new);
}

struct FullTrackCorpusAdapter {
    frames: Vec<AnalysisFrame>,
}

impl FullTrackCorpusAdapter {
    fn new() -> Self {
        Self { frames: Vec::new() }
    }
}

impl TempoTracker for FullTrackCorpusAdapter {
    fn push(&mut self, frame: &AnalysisFrame) {
        self.frames.push(frame.clone());
    }

    fn estimate(&self) -> Option<TempoEstimate> {
        TempoDecision::analyze_track(&self.frames)
    }

    fn reset(&mut self) {
        self.frames.clear();
    }
}

#[test]
fn corpus_full_track_matches_manifest() {
    run_corpus_check("TempoDecision::analyze_track", FullTrackCorpusAdapter::new);
}
