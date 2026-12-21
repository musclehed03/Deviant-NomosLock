//! Ground-truth key-detection corpus tests for `ChromaKeyTracker` + `KeyDecision`.
//!
//! Reads `corpus-key/manifest.json` from the workspace root and verifies:
//! - All 24 major/minor keyed chord loops: exact tonic + mode match (both
//!   relative major/minor pairs must be distinguished, >= 90% required; targets 100%).
//! - Subharmonic probes (`f0/2` layer under bass): exact tonic + mode match
//!   (subharmonic must not drag the tonic).
//! - Atonal / white-noise probes (`whole-tone`, `chromatic`, `noise`): must
//!   return `None`.
//! - Drone (`probe_drone_A.wav`) and khoomei (`probe_khoomei_D.wav`): if a key
//!   is locked, its tonic must equal the drone's pitch class (and khoomei must
//!   identify the drone tonic).
//! - Skips gracefully if `corpus-key/` or any WAV is absent.

use std::fs;
use std::path::{Path, PathBuf};

use nomoslock::input::PcmBlock;
use nomoslock::key::{KeyTracker, Mode, MusicalKey, PitchClass};
use nomoslock::key_detector::{ChromaKeyTracker, KeyDecision};

const BLOCK_FRAMES: usize = 1024;

#[derive(Debug)]
struct KeyManifestEntry {
    file: String,
    kind: String,
    expected_tonic: Option<PitchClass>,
    expected_mode: Option<Mode>,
}

struct WavPcm {
    sample_rate: u32,
    channels: u16,
    samples: Vec<f32>,
}

fn corpus_key_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus-key")
}

fn read_wav_pcm16(path: &Path) -> Result<WavPcm, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_string());
    }
    let mut pos = 12_usize;
    let (mut sample_rate, mut channels, mut bits, mut fmt) = (None, None, None, None);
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
            fmt = Some(u16::from_le_bytes(chunk[0..2].try_into().unwrap()));
            channels = Some(u16::from_le_bytes(chunk[2..4].try_into().unwrap()));
            sample_rate = Some(u32::from_le_bytes(chunk[4..8].try_into().unwrap()));
            bits = Some(u16::from_le_bytes(chunk[14..16].try_into().unwrap()));
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
        pos += size + (size & 1);
    }

    if fmt != Some(1) || bits != Some(16) {
        return Err("expected 16-bit PCM WAV".to_string());
    }
    let raw = data_slice.ok_or("missing data chunk")?;
    let mut samples = Vec::with_capacity(raw.len() / 2);
    for &[lo, hi] in raw.as_chunks::<2>().0 {
        samples.push(f32::from(i16::from_le_bytes([lo, hi])) / 32768.0);
    }
    Ok(WavPcm {
        sample_rate: sample_rate.ok_or("missing sample rate")?,
        channels: channels.ok_or("missing channels")?,
        samples,
    })
}

fn parse_pitch_class(name: &str) -> Option<PitchClass> {
    match name {
        "C" => Some(PitchClass::C),
        "C#" => Some(PitchClass::CSharp),
        "D" => Some(PitchClass::D),
        "D#" => Some(PitchClass::DSharp),
        "E" => Some(PitchClass::E),
        "F" => Some(PitchClass::F),
        "F#" => Some(PitchClass::FSharp),
        "G" => Some(PitchClass::G),
        "G#" => Some(PitchClass::GSharp),
        "A" => Some(PitchClass::A),
        "A#" => Some(PitchClass::ASharp),
        "B" => Some(PitchClass::B),
        _ => None,
    }
}

fn parse_mode(name: &str) -> Option<Mode> {
    match name {
        "major" => Some(Mode::Major),
        "minor" => Some(Mode::Minor),
        _ => None,
    }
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

fn parse_manifest(text: &str) -> Vec<KeyManifestEntry> {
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
                    if let (Some(file), Some(kind)) = (
                        extract_json_string(obj, "file"),
                        extract_json_string(obj, "kind"),
                    ) {
                        let expected_tonic = extract_json_string(obj, "expected_tonic")
                            .and_then(|s| parse_pitch_class(&s));
                        let expected_mode =
                            extract_json_string(obj, "expected_mode").and_then(|s| parse_mode(&s));
                        entries.push(KeyManifestEntry {
                            file,
                            kind,
                            expected_tonic,
                            expected_mode,
                        });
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

fn analyze_key_with<T: KeyTracker>(path: &Path, tracker: &mut T) -> Option<MusicalKey> {
    let wav = read_wav_pcm16(path).expect("valid 16-bit PCM WAV");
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
        tracker.push_pcm(&block);
        frame_offset += chunk.len() / ch;
    }

    tracker.estimate()
}

fn run_key_corpus<F, T>(label: &str, mut make_tracker: F)
where
    F: FnMut() -> T,
    T: KeyTracker,
{
    let dir = corpus_key_dir();
    let manifest_path = dir.join("manifest.json");
    let Ok(text) = fs::read_to_string(&manifest_path) else {
        eprintln!(
            "skipping key corpus test: {} not found",
            manifest_path.display()
        );
        return;
    };
    let entries = parse_manifest(&text);
    assert!(!entries.is_empty(), "empty corpus-key manifest");

    let mut keyed_total = 0_usize;
    let mut keyed_correct = 0_usize;
    let mut keyed_failures = Vec::new();

    for entry in &entries {
        let wav_path = dir.join(&entry.file);
        if !wav_path.exists() {
            eprintln!("skipping missing key corpus WAV: {}", wav_path.display());
            continue;
        }
        let mut tracker = make_tracker();
        let est = analyze_key_with(&wav_path, &mut tracker);

        match entry.kind.as_str() {
            "keyed" => {
                keyed_total += 1;
                let exp_t = entry.expected_tonic.expect("keyed entry tonic");
                let exp_m = entry.expected_mode.expect("keyed entry mode");
                match est {
                    Some(got) if got.tonic == exp_t && got.mode == exp_m => {
                        keyed_correct += 1;
                    }
                    other => {
                        keyed_failures.push(format!(
                            "{}: expected {:?} {:?}, got {:?}",
                            entry.file, exp_t, exp_m, other
                        ));
                    }
                }
            }
            "subharmonic" => {
                let exp_t = entry.expected_tonic.expect("subharmonic tonic");
                let exp_m = entry.expected_mode.expect("subharmonic mode");
                let got = est.unwrap_or_else(|| {
                    panic!(
                        "[{label}] {}: expected {:?} {:?}, got None",
                        entry.file, exp_t, exp_m
                    )
                });
                assert_eq!(
                    (got.tonic, got.mode),
                    (exp_t, exp_m),
                    "[{label}] {}: subharmonic dragged key — expected {:?} {:?}, got {:?}",
                    entry.file,
                    exp_t,
                    exp_m,
                    got
                );
            }
            "atonal" | "noise" => {
                assert!(
                    est.is_none(),
                    "[{label}] {}: expected None, got {:?}",
                    entry.file,
                    est
                );
            }
            "drone" => {
                let exp_t = entry.expected_tonic.expect("drone tonic");
                if let Some(got) = est {
                    assert_eq!(
                        got.tonic, exp_t,
                        "[{label}] {}: pure drone must read tonic {:?} (or None), got {:?}",
                        entry.file, exp_t, got
                    );
                }
            }
            "khoomei" => {
                let exp_t = entry.expected_tonic.expect("khoomei tonic");
                let got = est.unwrap_or_else(|| {
                    panic!(
                        "[{label}] {}: expected drone tonic {:?}, got None",
                        entry.file, exp_t
                    )
                });
                assert_eq!(
                    got.tonic, exp_t,
                    "[{label}] {}: khoomei must lock onto drone tonic {:?}, got {:?}",
                    entry.file, exp_t, got
                );
            }
            _ => {}
        }
    }

    if keyed_total > 0 {
        let pct = 100.0 * (keyed_correct as f64) / (keyed_total as f64);
        assert!(
            pct >= 90.0 && keyed_failures.is_empty(),
            "[{label}] keyed corpus {keyed_correct}/{keyed_total} ({pct:.1}%): {keyed_failures:?}"
        );
    }
}

#[test]
fn key_corpus_chroma_tracker_matches_manifest() {
    run_key_corpus("ChromaKeyTracker", ChromaKeyTracker::new);
}

#[test]
fn key_corpus_decision_matches_manifest() {
    run_key_corpus("KeyDecision", KeyDecision::new);
}
