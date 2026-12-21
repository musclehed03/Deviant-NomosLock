//! Ground-truth spectrum, quality measurement, auto-EQ, and upgrade-verification
//! integration tests against `corpus-quality/`.
//!
//! Skips gracefully if `corpus-quality/` WAVs have not been generated yet.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use nomoslock::input::PcmBlock;
use nomoslock::spectrum::{
    apply_eq_to_spectrum, distance_to_target_db, suggest_auto_eq, verify_eq_upgrade,
    verify_upgrade, OriginClass, QualityReport, SpectrumAnalyzer, AUTO_EQ_MAX_ADJACENT_STEP_DB,
    AUTO_EQ_MAX_GAIN_DB, EQ_BANDS,
};

const BLOCK_FRAMES: usize = 1024;

struct WavPcm {
    sample_rate: u32,
    channels: u16,
    samples: Vec<f32>,
}

fn corpus_quality_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus-quality")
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

    // Accept standard PCM (1) and WAVE_FORMAT_EXTENSIBLE (0xFFFE, used by ffmpeg for 96 kHz stereo).
    if !matches!(fmt, Some(1) | Some(0xFFFE)) || bits != Some(16) {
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

fn analyze_wav(path: &Path) -> QualityReport {
    let wav = read_wav_pcm16(path).expect("valid WAV");
    let mut analyzer = SpectrumAnalyzer::new();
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
        let _ = analyzer.push_pcm(&block);
        frame_offset += chunk.len() / ch;
    }
    analyzer.quality_report()
}

#[test]
fn quality_corpus_scorecard() {
    let dir = corpus_quality_dir();
    let master_path = dir.join("master_44k.wav");
    if !master_path.exists() {
        eprintln!("skipping quality_corpus_scorecard: corpus-quality/ WAVs not generated");
        return;
    }

    let files = [
        ("master_44k.wav", OriginClass::Lossless),
        ("mp3_320.wav", OriginClass::Mp3320),
        ("mp3_192.wav", OriginClass::Mp3192),
        ("mp3_128.wav", OriginClass::Mp3128OrBelow),
        ("mp3_96.wav", OriginClass::Mp3128OrBelow),
        ("mp3_64.wav", OriginClass::Mp3128OrBelow),
        ("upsampled_44k_to_96k.wav", OriginClass::Lossless),
        ("genuine_96k.wav", OriginClass::Lossless),
        ("lowpass_12k_fake_hires.wav", OriginClass::BandLimited),
        ("quiet_minus20db.wav", OriginClass::Lossless),
        ("clipped_master.wav", OriginClass::Lossless),
    ];

    let mut reports: HashMap<&str, QualityReport> = HashMap::new();
    for (fname, true_origin) in files {
        let r = analyze_wav(&dir.join(fname));
        eprintln!(
            "{fname:26} | sr={:5} content_sr={:5} ceil={:5}Hz | class={:?} (conf={:.2}) | lufs={:6.2} peak={:5.2} crest={:4.2} dr={:4.2}",
            r.sample_rate,
            r.content_rate,
            r.spectral_ceiling_hz,
            r.origin_class,
            r.confidence.score(),
            r.loudness_lufs,
            r.peak_db,
            r.crest_db,
            r.dynamic_range_db,
        );

        // Hard anti-over-claim invariant: NEVER classify above true provenance!
        if let (Some(pred_rank), Some(true_rank)) =
            (r.origin_class.quality_rank(), true_origin.quality_rank())
        {
            assert!(
                pred_rank <= true_rank,
                "OVER-CLAIM on {fname}: predicted {:?} (rank {pred_rank}) > true {:?} (rank {true_rank})",
                r.origin_class,
                true_origin
            );
        }
        reports.insert(fname, r);
    }

    // 1. Ceiling estimates & monotonic MP3 ladder order
    let master = &reports["master_44k.wav"];
    let m320 = &reports["mp3_320.wav"];
    let m192 = &reports["mp3_192.wav"];
    let m128 = &reports["mp3_128.wav"];
    let m96 = &reports["mp3_96.wav"];
    let m64 = &reports["mp3_64.wav"];
    let up96 = &reports["upsampled_44k_to_96k.wav"];
    let gen96 = &reports["genuine_96k.wav"];
    let lp12 = &reports["lowpass_12k_fake_hires.wav"];
    let quiet = &reports["quiet_minus20db.wav"];
    let clipped = &reports["clipped_master.wav"];

    assert!(
        master.spectral_ceiling_hz >= 19_000,
        "master ceiling {} < 19000",
        master.spectral_ceiling_hz
    );
    assert!(
        master.spectral_ceiling_hz > m320.spectral_ceiling_hz
            && m320.spectral_ceiling_hz > m192.spectral_ceiling_hz
            && m192.spectral_ceiling_hz > m128.spectral_ceiling_hz
            && m128.spectral_ceiling_hz > m96.spectral_ceiling_hz
            && m96.spectral_ceiling_hz > m64.spectral_ceiling_hz,
        "MP3 ladder ceilings out of order: master={} 320={} 192={} 128={} 96={} 64={}",
        master.spectral_ceiling_hz,
        m320.spectral_ceiling_hz,
        m192.spectral_ceiling_hz,
        m128.spectral_ceiling_hz,
        m96.spectral_ceiling_hz,
        m64.spectral_ceiling_hz
    );

    // Documented per-bitrate ceiling bands
    assert!((19_500..=20_800).contains(&m320.spectral_ceiling_hz));
    assert!((17_500..=19_500).contains(&m192.spectral_ceiling_hz));
    assert!((15_500..=17_400).contains(&m128.spectral_ceiling_hz));
    assert!((14_000..=16_200).contains(&m96.spectral_ceiling_hz));
    assert!((9_500..=12_500).contains(&m64.spectral_ceiling_hz));

    // Lowpassed-at-12k lossless file: band-limited fact, NOT a lossy accusation!
    assert!(
        (11_000..=13_000).contains(&lp12.spectral_ceiling_hz),
        "lowpass 12k ceiling {} not ~12 kHz",
        lp12.spectral_ceiling_hz
    );
    assert_eq!(lp12.sample_rate, 96_000);
    assert!(
        lp12.content_rate <= 32_000,
        "lowpass 12.2 kHz file must report content_rate <= 32,000, got {}",
        lp12.content_rate
    );
    assert!(
        !lp12.lossy_origin,
        "band-limited lossless file must NOT set lossy_origin=true (got {:?})",
        lp12.origin_class
    );
    assert_eq!(
        lp12.origin_class,
        OriginClass::BandLimited,
        "band-limited lossless file must classify as BandLimited"
    );

    // 2. Upsampled 44.1 -> 96 kHz vs genuine 96 kHz
    assert_eq!(up96.sample_rate, 96_000);
    assert!(
        up96.spectral_ceiling_hz <= 22_800 && up96.spectral_ceiling_hz >= 19_000,
        "upsample ceiling {} outside ~22 kHz max",
        up96.spectral_ceiling_hz
    );
    assert_eq!(
        up96.content_rate, 44_100,
        "44.1->96k upsample must report 44.1k-class content_rate, got {}",
        up96.content_rate
    );

    assert_eq!(gen96.sample_rate, 96_000);
    assert!(gen96.spectral_ceiling_hz >= 30_000);
    assert_eq!(gen96.content_rate, 96_000);

    // 3. Lossy-origin exact classification on Lossless + ALL FIVE MP3 rungs
    //    (the corroboration gate must still accuse every genuine MP3 rung).
    assert_eq!(master.origin_class, OriginClass::Lossless);
    assert!(!master.lossy_origin);
    assert!(master.confidence.meets(0.75));

    assert_eq!(m320.origin_class, OriginClass::Mp3320);
    assert!(m320.lossy_origin);
    assert!(m320.confidence.meets(0.70));

    assert_eq!(m192.origin_class, OriginClass::Mp3192);
    assert!(m192.lossy_origin);
    assert!(m192.confidence.meets(0.70));

    assert_eq!(m128.origin_class, OriginClass::Mp3128OrBelow);
    assert!(m128.lossy_origin);
    assert!(m128.confidence.meets(0.70));

    assert_eq!(m96.origin_class, OriginClass::Mp3128OrBelow);
    assert!(m96.lossy_origin);
    assert!(m96.confidence.meets(0.70));
    assert!(m96.content_rate <= 32_000);

    assert_eq!(m64.origin_class, OriginClass::Mp3128OrBelow);
    assert!(m64.lossy_origin);
    assert!(m64.confidence.meets(0.70));
    assert!(m64.content_rate <= 24_000);

    // 4. Loudness (-20 dB quiet vs master) and dynamics (clipped vs master)
    let lufs_diff = master.loudness_lufs - quiet.loudness_lufs;
    assert!(
        (lufs_diff - 20.0).abs() <= 1.5,
        "expected ~20.0 LUFS delta, got {lufs_diff:.2} (master={:.2}, quiet={:.2})",
        master.loudness_lufs,
        quiet.loudness_lufs
    );
    assert!(
        clipped.crest_db < master.crest_db - 4.0,
        "clipped crest {:.2} not materially below master crest {:.2}",
        clipped.crest_db,
        master.crest_db
    );
    assert!(
        clipped.dynamic_range_db < master.dynamic_range_db - 2.0,
        "clipped dynamic range {:.2} not materially below master {:.2}",
        clipped.dynamic_range_db,
        master.dynamic_range_db
    );

    // 5. Auto-EQ on lowpass_12k_fake_hires.wav
    let curve = suggest_auto_eq(&lp12.bands_db);
    for &g in &curve.gains_db {
        assert!((-AUTO_EQ_MAX_GAIN_DB..=AUTO_EQ_MAX_GAIN_DB).contains(&g));
    }
    for w in curve.gains_db.windows(2) {
        assert!((w[1] - w[0]).abs() <= AUTO_EQ_MAX_ADJACENT_STEP_DB + 1e-4);
    }
    let dist_before = distance_to_target_db(&lp12.bands_db);
    let corrected = apply_eq_to_spectrum(&lp12.bands_db, &curve);
    let dist_after = distance_to_target_db(&corrected);
    assert!(
        dist_after < dist_before - 2.0,
        "auto-EQ failed to reduce distance to target on lowpass 12k: before={dist_before:.2}, after={dist_after:.2}"
    );

    // 6. Upgrade verification: rejects fake upsample & placebo; verifies genuine restoration
    let fake_upscale = verify_upgrade(master, up96);
    assert!(
        !fake_upscale.upgrade_verified,
        "44.1->96k upsample must NOT verify as an upgrade: {:?}",
        fake_upscale.reasons
    );
    let placebo = verify_upgrade(master, master);
    assert!(!placebo.upgrade_verified);

    let real_restore = verify_upgrade(lp12, master);
    assert!(
        real_restore.upgrade_verified,
        "12k->full-band restoration should verify: {:?}",
        real_restore.reasons
    );

    // EQ upgrade verification: synthetic post-EQ report matches claimed curve; unchanged fails.
    let mut eq_applied = lp12.clone();
    eq_applied.bands_db = corrected;
    let eq_ok = verify_eq_upgrade(lp12, &eq_applied, &curve);
    assert!(eq_ok.upgrade_verified, "EQ verify failed: {:?}", eq_ok.reasons);
    let eq_placebo = verify_eq_upgrade(lp12, lp12, &curve);
    assert!(!eq_placebo.upgrade_verified);
    assert_eq!(eq_applied.bands_db.len(), EQ_BANDS);
}
