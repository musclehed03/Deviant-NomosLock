//! Full-band spectrum analysis, true-quality measurement, auto-EQ suggestion,
//! and upgrade verification.
//!
//! ## Locked shared 31-band definition (20 Hz–20 kHz)
//!
//! Every product in the Dollhouse Deviants family (Deviant NomosLock spectrum analysis,
//! DeviantScope's spectrum display, and Flow's 31-band EQ) shares ONE
//! log-spaced band layout over `[20 Hz, 20_000 Hz]` (the EasyEffects
//! logarithmic scale mapping, reimplemented clean-room from the mathematics):
//!
//! For band index `k` in `0..31` (`EQ_BANDS = 31`):
//! - Lower edge: `low_hz(k)  = 20 * 10^(3 * k / 31)`
//! - Upper edge: `high_hz(k) = 20 * 10^(3 * (k + 1) / 31)`
//! - Center:     `center_hz(k) = sqrt(low_hz(k) * high_hz(k)) = 20 * 10^(3 * (k + 0.5) / 31)`
//!
//! Every band spans an equal logarithmic width of `3 / 31` decades (~0.3215
//! octaves, i.e. third-octave spacing), partitions `[20 Hz, 20 kHz]` with zero
//! overlap and zero gaps, and places band 15 at the exact geometric midpoint
//! `sqrt(20 * 20_000) ≈ 632.46 Hz`.
//!
//! ## Brain / hands split
//!
//! This module *measures* spectrum, loudness, dynamics, spectral ceiling,
//! lossy-origin class, and container vs. true content sample rate, and
//! *suggests* an [`EqCurve`] or verifies an upgrade via [`verify_upgrade`].
//! Applying EQ or upscaling audio is the Deviant Multimedia Engine's job.

use std::f32::consts::TAU;

use crate::input::PcmBlock;
use crate::key_detector::fft_in_place;
use crate::types::Confidence;

/// Number of EQ bands in the locked shared full-band layout (third-octave,
/// 20 Hz–20 kHz).
pub const EQ_BANDS: usize = 31;

/// Lower frequency bound of the locked 31-band layout, Hz.
pub const SPECTRUM_MIN_HZ: f32 = 20.0;

/// Upper frequency bound of the locked 31-band layout, Hz.
pub const SPECTRUM_MAX_HZ: f32 = 20_000.0;

/// Minimum dBFS floor reported for silent bands or silence.
pub const MIN_DBFS: f32 = -120.0;

/// Spectral-ceiling threshold below the high-mid reference band (`4–10 kHz`),
/// in dB. A 200 Hz sub-band is considered to contain real content when its
/// 90th-percentile active power exceeds `max(ref_db - CEILING_DB_BELOW_REF,
/// CEILING_ABS_FLOOR_DB)`.
pub const CEILING_DB_BELOW_REF: f32 = 20.0;

/// Absolute per-200 Hz band floor below which energy is treated as digital
/// noise/dither rather than musical content, dBFS.
pub const CEILING_ABS_FLOOR_DB: f32 = -108.0;

/// Minimum brickwall shelf drop (1 kHz below ceiling minus 1.2 kHz above
/// ceiling, dB) required to classify a cutoff as an artificial/codec lowpass
/// rather than a natural acoustic roll-off.
pub const SHELF_MIN_DROP_DB: f32 = 18.0;

/// Auto-EQ per-band gain clamp (symmetric ±12 dB).
pub const AUTO_EQ_MAX_GAIN_DB: f32 = 12.0;

/// Maximum gain jump allowed between any two adjacent bands in an auto-EQ
/// suggestion, dB.
pub const AUTO_EQ_MAX_ADJACENT_STEP_DB: f32 = 3.0;

/// Minimum confidence required before [`verify_upgrade`] will accept a report.
pub const MIN_QUALITY_CONFIDENCE: f32 = 0.45;

// STFT parameters — shares the key batch's 8192-point radix-2 FFT.
const FFT_SIZE: usize = 8192;
const FFT_HOP: usize = 2048;
const HALF_BINS: usize = FFT_SIZE / 2 + 1;

// Compact fixed-memory percentile histogram for the 31 bands:
// -120.0..=0.0 dBFS at 0.5 dB resolution (241 bins).
const BAND_HIST_BINS: usize = 241;
const BAND_HIST_STEP_DB: f32 = 0.5;

// Fine-resolution 200 Hz grid covering 0..51.2 kHz (supports up to 96 kHz+
// Nyquist cleanly) with 2 dB percentile histograms (-120..=0 dBFS, 61 bins).
const FINE_SLICE_HZ: f32 = 200.0;
const FINE_SLICES: usize = 256;
const FINE_HIST_BINS: usize = 61;
const FINE_HIST_STEP_DB: f32 = 2.0;

// Short-window (~21–23 ms, matching one MP3 granule/frame) STFT buffers for
// independent lossy-artifact corroboration:
//   - N = 1024 for sr <= 48 kHz (~43–47 Hz/bin, 0..Nyquist fits in 512 bins)
//   - N = 2048 for sr >  48 kHz (~47 Hz/bin, 0..24 kHz fits in first 512 bins)
// Retaining the last 128 active hops at 1 dB resolution (i8) uses fixed 64 KB.
const SHORT_FFT_MAX: usize = 2048;
const SHORT_STORED_BINS: usize = 512;
const SHORT_MAX_HOPS: usize = 128;

// Lossy corroboration thresholds (measured against corpus-quality + adversarial
// linear lowpass filters; see `detect_lossy_corroboration` doc comments):
//   1. Passband MDCT spectral-hole / frame-dropout thresholds:
//      Lossless baseline (even -110 dB brickwall FIR): hole ~0.010, drop ~0.022.
//      MP3 128/96/64 kbps: hole 0.063–0.171, drop 0.128–0.680.
const CORR_HOLE_DEPTH_DB: f32 = 18.0;
const CORR_DROP_DEPTH_DB: f32 = 25.0;
const CORR_MIN_HOLE_RATE: f32 = 0.032;
const CORR_MIN_DROP_RATE: f32 = 0.075;
//   2. Hard-zeroed transform-domain stopband quantization floor thresholds:
//      Linear lossless lowpass filters (FIR/Butterworth/resampler) retain
//      correlated passband leakage in the stopband (corr ~0.89–0.97, std ~2.8–5.1 dB).
//      MP3 encoders hard-zero MDCT bins above the cutoff (`rzero`), leaving a
//      flat, signal-independent PCM rounding floor (corr ~0.03–0.17, std ~0.9–1.5 dB).
const CORR_MAX_ZEROED_STOP_CORR: f32 = 0.35;
const CORR_MAX_ZEROED_STOP_STD_DB: f32 = 2.2;

// Short-term loudness / dynamics histogram (-120..=0 dBFS, 0.5 dB bins).
const LEVEL_HIST_BINS: usize = 241;

// Active-frame broadband RMS gate for spectrum/dynamics accumulation.
const ACTIVE_FRAME_MIN_DBFS: f32 = -75.0;

// ITU-R BS.1770-4 gating thresholds.
const LUFS_ABSOLUTE_GATE: f64 = -70.0;
const LUFS_RELATIVE_GATE_OFFSET: f64 = -10.0;

/// Documented auto-EQ perceptual reference target curve (relative dB per band,
/// anchored at `0.0 dB` across core mids `45 Hz–4 kHz`).
///
/// Rationale: in constant-Q third-octave bands, pink noise (`1/f` PSD) is flat
/// (`0 dB` across all bands). Mastered full-range music follows a gently tilted
/// pink-noise contour: a modest sub-bass taper below 45 Hz (preventing rumble
/// bloat) and a gentle high-frequency air slope above 4 kHz (`~-0.4 dB/band`
/// down to `-3.0 dB` at 17.9 kHz, ~`-1.2 dB/octave`).
pub const AUTO_EQ_TARGET_CURVE_DB: [f32; EQ_BANDS] = [
    -3.0, -2.0, -1.0, -0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // bands 0..9   (22 Hz – 180 Hz)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // bands 10..19 (224 Hz – 2.24 kHz)
    0.0, 0.0, -0.2, -0.5, -0.8, -1.1, -1.5, -1.9, -2.3, -2.6, // bands 20..29 (2.8 kHz – 14.3 kHz)
    -3.0, // band 30 (17.9 kHz)
];

/// Geometric definition of one band in the locked shared 31-band layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandDef {
    /// Zero-based band index (`0..31`).
    pub index: usize,
    /// Lower edge frequency, Hz.
    pub low_hz: f32,
    /// Geometric center frequency `sqrt(low_hz * high_hz)`, Hz.
    pub center_hz: f32,
    /// Upper edge frequency, Hz.
    pub high_hz: f32,
}

/// Return the locked shared 31-band log-spaced definitions (`20 Hz..=20 kHz`).
pub fn band_definitions() -> [BandDef; EQ_BANDS] {
    let log_min = SPECTRUM_MIN_HZ.log10();
    let log_span = SPECTRUM_MAX_HZ.log10() - log_min;
    let n = EQ_BANDS as f32;
    let mut out = [BandDef {
        index: 0,
        low_hz: SPECTRUM_MIN_HZ,
        center_hz: SPECTRUM_MIN_HZ,
        high_hz: SPECTRUM_MIN_HZ,
    }; EQ_BANDS];
    for (k, slot) in out.iter_mut().enumerate() {
        let low = 10.0_f32.powf(log_min + log_span * (k as f32 / n));
        let high = 10.0_f32.powf(log_min + log_span * ((k + 1) as f32 / n));
        let center = (low * high).sqrt();
        *slot = BandDef {
            index: k,
            low_hz: low,
            center_hz: center,
            high_hz: high,
        };
    }
    out
}

/// Geometric center frequency (Hz) of band `index` (`0..31`).
///
/// # Panics
/// Panics if `index >= EQ_BANDS`.
pub fn band_center_hz(index: usize) -> f32 {
    assert!(index < EQ_BANDS, "band index out of range: {index}");
    let log_min = SPECTRUM_MIN_HZ.log10();
    let log_span = SPECTRUM_MAX_HZ.log10() - log_min;
    10.0_f32.powf(log_min + log_span * ((index as f32 + 0.5) / EQ_BANDS as f32))
}

/// Map a frequency in Hz to its locked 31-band index (`0..31`), or `None` if
/// outside `[SPECTRUM_MIN_HZ, SPECTRUM_MAX_HZ]`.
pub fn band_for_frequency(hz: f32) -> Option<usize> {
    if !hz.is_finite() || hz < SPECTRUM_MIN_HZ || hz > SPECTRUM_MAX_HZ {
        return None;
    }
    let log_min = SPECTRUM_MIN_HZ.log10();
    let log_span = SPECTRUM_MAX_HZ.log10() - log_min;
    let frac = (hz.log10() - log_min) / log_span;
    let idx = (frac * EQ_BANDS as f32).floor() as isize;
    Some(idx.clamp(0, (EQ_BANDS - 1) as isize) as usize)
}

/// Return the documented auto-EQ reference target curve (relative dB).
pub fn auto_eq_target_db() -> [f32; EQ_BANDS] {
    AUTO_EQ_TARGET_CURVE_DB
}

/// Estimated source encoding class inferred from spectral ceiling, shelf
/// shape, and independent lossy-codec corroboration.
///
/// A spectral ceiling alone never triggers a lossy accusation:
/// - A steep low ceiling **with** independent lossy-artifact corroboration
///   classifies into `Mp3320` / `Mp3192` / `Mp3128OrBelow` (`lossy_origin = true`).
/// - A steep low ceiling **without** lossy corroboration classifies as
///   [`OriginClass::BandLimited`] (`lossy_origin = false`) — "limited" is a
///   measured fact, not an accusation of lossy transcoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OriginClass {
    /// Abstention: insufficient evidence or ambiguous gentle acoustic roll-off.
    Unknown,
    /// Clear spectral ceiling / band-limiting detected without independent
    /// lossy-codec corroboration (e.g. lossless audio passed through a linear
    /// lowpass filter or band-limited master). `lossy_origin` is `false`.
    BandLimited,
    /// Corroborated lossy lowpass at or below ~128 kbps MP3 class (ceiling <= ~17.4 kHz).
    Mp3128OrBelow,
    /// Corroborated lossy lowpass in ~192 kbps MP3 class (~17.4–19.5 kHz).
    Mp3192,
    /// Corroborated high-bitrate lossy cutoff in ~320 kbps MP3 class (~19.5–20.9 kHz).
    Mp3320,
    /// Full-bandwidth content with no codec brickwall below 20.9 kHz.
    Lossless,
}

impl OriginClass {
    /// Numeric provenance rank (`None` for `Unknown` and `BandLimited`), useful
    /// for asserting that a classifier never over-claims above true provenance.
    pub fn quality_rank(self) -> Option<u8> {
        match self {
            OriginClass::Unknown | OriginClass::BandLimited => None,
            OriginClass::Mp3128OrBelow => Some(1),
            OriginClass::Mp3192 => Some(2),
            OriginClass::Mp3320 => Some(3),
            OriginClass::Lossless => Some(4),
        }
    }

    /// True when this class specifically indicates corroborated lossy origin.
    pub fn is_lossy(self) -> bool {
        matches!(
            self,
            OriginClass::Mp3128OrBelow | OriginClass::Mp3192 | OriginClass::Mp3320
        )
    }
}

/// One full-band reading (per-hop snapshot or track-level percentile summary).
#[derive(Debug, Clone, PartialEq)]
pub struct SpectrumReading {
    /// Per-band level in dBFS (negative or zero), `EQ_BANDS` entries.
    pub bands_db: [f32; EQ_BANDS],
    /// Integrated (or momentary) loudness, LUFS (negative).
    pub loudness_lufs: f32,
    /// Peak level in dBFS.
    pub peak_db: f32,
    /// Crest factor (peak minus RMS), dB — a dynamics indicator.
    pub crest_db: f32,
}

/// What the audio itself says about its own quality.
#[derive(Debug, Clone, PartialEq)]
pub struct QualityReport {
    /// Highest frequency with real content, Hz. A lowpass ceiling far
    /// below the format's capability is the fake-lossless tell.
    pub spectral_ceiling_hz: u32,
    /// Container sample rate of the source, Hz.
    pub sample_rate: u32,
    /// Inferred true content sample-rate class, Hz (never exceeds
    /// `sample_rate`; e.g. a 44.1→96 kHz upsample reports `44100`, not `96000`).
    pub content_rate: u32,
    /// True when the evidence says this source is lossy-origin,
    /// regardless of the container it arrived in.
    pub lossy_origin: bool,
    /// Detailed source-origin classification (with [`OriginClass::Unknown`]
    /// abstention when evidence is ambiguous).
    pub origin_class: OriginClass,
    /// Integrated gated loudness (ITU-R BS.1770-4 K-weighted approximation),
    /// LUFS.
    pub loudness_lufs: f32,
    /// Sample peak level, dBFS.
    pub peak_db: f32,
    /// Crest factor (peak minus active RMS), dB.
    pub crest_db: f32,
    /// Short-term dynamic range (P95 minus P10 of active 100 ms blocks), dB.
    pub dynamic_range_db: f32,
    /// Track-level accumulated 31-band median (50th-percentile) spectrum, dBFS.
    pub bands_db: [f32; EQ_BANDS],
    /// True when an "upgrade" claim checks out: processing measurably
    /// present in the signal vs. the raw source (set via [`verify_upgrade`]).
    pub upgrade_verified: bool,
    /// Confidence in this report.
    pub confidence: Confidence,
}

/// An auto-EQ curve computed by the engine for the Multimedia Engine to
/// apply: per-band gains in dB, `EQ_BANDS` entries.
#[derive(Debug, Clone, PartialEq)]
pub struct EqCurve {
    /// Per-band gain in dB (positive boosts, negative cuts), clamped to
    /// `±AUTO_EQ_MAX_GAIN_DB` with adjacent jumps bounded by
    /// `AUTO_EQ_MAX_ADJACENT_STEP_DB`.
    pub gains_db: [f32; EQ_BANDS],
}

impl Default for EqCurve {
    fn default() -> Self {
        Self {
            gains_db: [0.0; EQ_BANDS],
        }
    }
}

/// Result of comparing a `before` and `after` [`QualityReport`] to verify
/// whether claimed processing (upscaling / spectral enhancement / EQ) actually
/// occurred.
#[derive(Debug, Clone, PartialEq)]
pub struct UpgradeVerification {
    /// Conservative verdict: `true` only when positive measurable evidence
    /// passes all checks; `false` whenever in doubt.
    pub upgrade_verified: bool,
    /// Change in spectral ceiling (`after - before`), Hz.
    pub ceiling_delta_hz: i32,
    /// Mean energy change in bands above the `before` ceiling (or top bands),
    /// dB.
    pub high_band_delta_db: f32,
    /// Mean absolute change across active 31-band energies, dB.
    pub mean_band_delta_db: f32,
    /// Plain-language reasons explaining the verdict (especially why `false`).
    pub reasons: Vec<String>,
}

// ---------------------------------------------------------------------------
// ITU-R BS.1770-4 K-weighting biquad filters (std-only, any sample rate)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Stage 1 of BS.1770-4 K-weighting: +4.0 dB high-shelf around 1681.97 Hz
    /// (`Q = 0.7071752369554196`), bilinear-transformed for `fs`.
    fn k_weight_shelf(fs: f64) -> Self {
        let db = 3.999_843_853_973_347;
        let f0 = 1_681.974_450_955_533;
        let q = 0.707_175_236_955_419_6;
        let k = (std::f64::consts::PI * f0 / fs).tan();
        let vh = 10.0_f64.powf(db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Stage 2 of BS.1770-4 K-weighting: revised low-frequency B-weighting
    /// high-pass around 38.135 Hz (`Q = 0.5003270373238773`), bilinear for `fs`.
    fn k_weight_highpass(fs: f64) -> Self {
        let f0 = 38.135_470_876_024_44;
        let q = 0.500_327_037_323_877_3;
        let k = (std::f64::consts::PI * f0 / fs).tan();
        let a0 = 1.0 + k / q + k * k;
        Self {
            b0: 1.0 / a0,
            b1: -2.0 / a0,
            b2: 1.0 / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Streaming + Track-Level Spectrum & Quality Analyzer
// ---------------------------------------------------------------------------

/// Streaming 31-band spectrum, loudness/dynamics, and true-quality analyzer.
///
/// Consumes [`PcmBlock`]s with bounded memory (fixed-size STFT buffers and
/// compact dB percentile histograms — no unbounded growth on long tracks),
/// emits per-hop [`SpectrumReading`] snapshots, and produces track-level
/// percentile spectra, [`QualityReport`]s, and auto-EQ [`EqCurve`] suggestions.
#[derive(Debug, Clone)]
pub struct SpectrumAnalyzer {
    sample_rate: u32,
    channels: u16,
    bands: [BandDef; EQ_BANDS],

    // Pre-allocated 8192-point STFT buffers (reuses key batch's FFT).
    fft_ring: Box<[f32; FFT_SIZE]>,
    fft_write: usize,
    fft_filled: usize,
    hop_accum: usize,
    hann: Box<[f32; FFT_SIZE]>,
    hann_power_sum: f64,
    fft_re: Box<[f32; FFT_SIZE]>,
    fft_im: Box<[f32; FFT_SIZE]>,
    power: Box<[f32; HALF_BINS]>,

    // Track-level 31-band percentile histograms (active frames only).
    band_hist: Box<[[u32; BAND_HIST_BINS]; EQ_BANDS]>,
    active_hops: u64,

    // Track-level 200 Hz fine-grid percentile histograms for ceiling/shelf.
    fine_hist: Box<[[u32; FINE_HIST_BINS]; FINE_SLICES]>,

    // Short-window (~21–23 ms) STFT buffers and compact 128-hop x 512-bin
    // history for independent lossy-artifact corroboration.
    short_re: Box<[f32; SHORT_FFT_MAX]>,
    short_im: Box<[f32; SHORT_FFT_MAX]>,
    short_hann_1024: Box<[f32; 1024]>,
    short_hann_2048: Box<[f32; 2048]>,
    short_hop_db: Box<[[i8; SHORT_STORED_BINS]; SHORT_MAX_HOPS]>,
    short_hop_write: usize,
    short_hop_count: usize,

    // Per-channel BS.1770-4 K-weighting state (up to 2 stereo channels; extra
    // channels folded cleanly).
    k_shelf: [Biquad; 2],
    k_hp: [Biquad; 2],
    // 100 ms sub-block accumulator for 400 ms BS.1770-4 momentary blocks (4 x 100 ms).
    sub_block_samples: usize,
    sub_block_count: usize,
    sub_block_k_sq: f64,
    sub_block_raw_sq: f64,
    ring_100ms_k: [f64; 4],
    ring_100ms_pos: usize,
    ring_100ms_filled: usize,
    // Compact histogram of 400 ms momentary block LUFS (for exact BS.1770 gating
    // in O(1) memory: -120..=0 dB in 0.5 dB bins -> 241 bins).
    lufs_block_hist: [u32; LEVEL_HIST_BINS],
    // Compact histogram of active 100 ms raw RMS levels (for P95 - P10 spread).
    short_rms_hist: [u32; LEVEL_HIST_BINS],
    short_rms_active: u64,

    // Peak and active-RMS accumulators.
    peak_linear: f64,
    active_raw_sq_sum: f64,
    active_raw_blocks: u64,

    // Latest per-hop reading.
    last_reading: Option<SpectrumReading>,
}

impl SpectrumAnalyzer {
    /// Create a fresh analyzer with pre-allocated STFT and histogram buffers.
    pub fn new() -> Self {
        let mut hann = Box::new([0.0_f32; FFT_SIZE]);
        let mut power_sum = 0.0_f64;
        for (i, w) in hann.iter_mut().enumerate() {
            let val = 0.5 * (1.0 - (TAU * i as f32 / FFT_SIZE as f32).cos());
            *w = val;
            power_sum += f64::from(val) * f64::from(val);
        }
        let mut short_hann_1024 = Box::new([0.0_f32; 1024]);
        for (i, w) in short_hann_1024.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (TAU * i as f32 / 1024.0).cos());
        }
        let mut short_hann_2048 = Box::new([0.0_f32; 2048]);
        for (i, w) in short_hann_2048.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (TAU * i as f32 / 2048.0).cos());
        }
        Self {
            sample_rate: 0,
            channels: 0,
            bands: band_definitions(),
            fft_ring: Box::new([0.0; FFT_SIZE]),
            fft_write: 0,
            fft_filled: 0,
            hop_accum: 0,
            hann,
            hann_power_sum: power_sum,
            fft_re: Box::new([0.0; FFT_SIZE]),
            fft_im: Box::new([0.0; FFT_SIZE]),
            power: Box::new([0.0; HALF_BINS]),
            band_hist: Box::new([[0_u32; BAND_HIST_BINS]; EQ_BANDS]),
            active_hops: 0,
            fine_hist: Box::new([[0_u32; FINE_HIST_BINS]; FINE_SLICES]),
            short_re: Box::new([0.0; SHORT_FFT_MAX]),
            short_im: Box::new([0.0; SHORT_FFT_MAX]),
            short_hann_1024,
            short_hann_2048,
            short_hop_db: Box::new([[-120_i8; SHORT_STORED_BINS]; SHORT_MAX_HOPS]),
            short_hop_write: 0,
            short_hop_count: 0,
            k_shelf: [Biquad::identity(); 2],
            k_hp: [Biquad::identity(); 2],
            sub_block_samples: 4410,
            sub_block_count: 0,
            sub_block_k_sq: 0.0,
            sub_block_raw_sq: 0.0,
            ring_100ms_k: [0.0; 4],
            ring_100ms_pos: 0,
            ring_100ms_filled: 0,
            lufs_block_hist: [0; LEVEL_HIST_BINS],
            short_rms_hist: [0; LEVEL_HIST_BINS],
            short_rms_active: 0,
            peak_linear: 0.0,
            active_raw_sq_sum: 0.0,
            active_raw_blocks: 0,
            last_reading: None,
        }
    }

    /// Reset all accumulated track state (call on track change).
    pub fn reset(&mut self) {
        self.sample_rate = 0;
        self.channels = 0;
        self.fft_ring.fill(0.0);
        self.fft_write = 0;
        self.fft_filled = 0;
        self.hop_accum = 0;
        for row in self.band_hist.iter_mut() {
            row.fill(0);
        }
        self.active_hops = 0;
        for row in self.fine_hist.iter_mut() {
            row.fill(0);
        }
        for row in self.short_hop_db.iter_mut() {
            row.fill(-120);
        }
        self.short_hop_write = 0;
        self.short_hop_count = 0;
        for b in &mut self.k_shelf {
            b.reset();
        }
        for b in &mut self.k_hp {
            b.reset();
        }
        self.sub_block_count = 0;
        self.sub_block_k_sq = 0.0;
        self.sub_block_raw_sq = 0.0;
        self.ring_100ms_k = [0.0; 4];
        self.ring_100ms_pos = 0;
        self.ring_100ms_filled = 0;
        self.lufs_block_hist.fill(0);
        self.short_rms_hist.fill(0);
        self.short_rms_active = 0;
        self.peak_linear = 0.0;
        self.active_raw_sq_sum = 0.0;
        self.active_raw_blocks = 0;
        self.last_reading = None;
    }

    /// Push a block of interleaved PCM samples.
    ///
    /// Returns the most recent per-hop [`SpectrumReading`] if at least one STFT
    /// hop completed during this block (or the previous reading if one exists).
    pub fn push_pcm(&mut self, block: &PcmBlock) -> Option<SpectrumReading> {
        if block.sample_rate == 0 || block.channels == 0 || block.samples.is_empty() {
            return self.last_reading.clone();
        }
        if self.sample_rate != block.sample_rate {
            self.configure_rate(block.sample_rate, block.channels);
        } else {
            self.channels = block.channels;
        }

        let ch = usize::from(block.channels);
        let frames = block.samples.len() / ch;
        let inv_ch = 1.0_f32 / ch as f32;

        for f in 0..frames {
            let base = f * ch;
            let mut mono = 0.0_f32;
            let mut frame_raw_sq = 0.0_f64;

            for c in 0..ch {
                let s = block.samples[base + c];
                mono += s;
                let sf = f64::from(s);
                let abs_s = sf.abs();
                if abs_s > self.peak_linear {
                    self.peak_linear = abs_s;
                }
                frame_raw_sq += sf * sf;
            }
            mono *= inv_ch;

            // BS.1770-4 K-weighted mean square (mono = 1 channel, stereo = sum of
            // L^2 + R^2; for >2 channels, average down to L/R pair).
            let k_sq = if ch == 1 {
                let x = f64::from(block.samples[base]);
                let y = self.k_hp[0].process(self.k_shelf[0].process(x));
                y * y
            } else {
                let xl = f64::from(block.samples[base]);
                let xr = f64::from(block.samples[base + 1]);
                let yl = self.k_hp[0].process(self.k_shelf[0].process(xl));
                let yr = self.k_hp[1].process(self.k_shelf[1].process(xr));
                // BS.1770-4 sums L and R mean-square energies (weight G_i = 1.0 each).
                yl * yl + yr * yr
            };

            self.sub_block_k_sq += k_sq;
            self.sub_block_raw_sq += frame_raw_sq / ch as f64;
            self.sub_block_count += 1;

            if self.sub_block_count >= self.sub_block_samples {
                self.finish_100ms_subblock();
            }

            // Feed mono mix into STFT ring buffer.
            self.fft_ring[self.fft_write] = mono;
            self.fft_write = (self.fft_write + 1) % FFT_SIZE;
            if self.fft_filled < FFT_SIZE {
                self.fft_filled += 1;
            }
            self.hop_accum += 1;

            if self.fft_filled == FFT_SIZE && self.hop_accum >= FFT_HOP {
                self.hop_accum = 0;
                self.analyze_fft_hop();
            }
        }

        self.last_reading.clone()
    }

    fn configure_rate(&mut self, sr: u32, channels: u16) {
        self.sample_rate = sr;
        self.channels = channels;
        let fs = f64::from(sr);
        self.k_shelf = [Biquad::k_weight_shelf(fs), Biquad::k_weight_shelf(fs)];
        self.k_hp = [Biquad::k_weight_highpass(fs), Biquad::k_weight_highpass(fs)];
        self.sub_block_samples = ((sr as usize) / 10).max(1);
        self.sub_block_count = 0;
        self.sub_block_k_sq = 0.0;
        self.sub_block_raw_sq = 0.0;
        self.ring_100ms_k = [0.0; 4];
        self.ring_100ms_pos = 0;
        self.ring_100ms_filled = 0;
    }

    fn finish_100ms_subblock(&mut self) {
        let n = self.sub_block_count.max(1) as f64;
        let mean_k_sq = self.sub_block_k_sq / n;
        let mean_raw_sq = self.sub_block_raw_sq / n;
        self.sub_block_count = 0;
        self.sub_block_k_sq = 0.0;
        self.sub_block_raw_sq = 0.0;

        // Track active short-term RMS (100 ms blocks) for crest & P95-P10 spread.
        let raw_db = power_to_dbfs(mean_raw_sq) as f32;
        if raw_db >= ACTIVE_FRAME_MIN_DBFS {
            self.active_raw_sq_sum += mean_raw_sq;
            self.active_raw_blocks += 1;
            let bin = db_to_hist_bin(raw_db, LEVEL_HIST_BINS, BAND_HIST_STEP_DB);
            self.short_rms_hist[bin] = self.short_rms_hist[bin].saturating_add(1);
            self.short_rms_active += 1;
        }

        // Update 4 x 100 ms ring buffer -> 400 ms BS.1770-4 momentary block.
        self.ring_100ms_k[self.ring_100ms_pos] = mean_k_sq;
        self.ring_100ms_pos = (self.ring_100ms_pos + 1) % 4;
        if self.ring_100ms_filled < 4 {
            self.ring_100ms_filled += 1;
        }
        if self.ring_100ms_filled == 4 {
            let block_z = 0.25
                * (self.ring_100ms_k[0]
                    + self.ring_100ms_k[1]
                    + self.ring_100ms_k[2]
                    + self.ring_100ms_k[3]);
            let lufs = if block_z > 1e-18 {
                -0.691 + 10.0 * block_z.log10()
            } else {
                f64::from(MIN_DBFS)
            };
            if lufs >= LUFS_ABSOLUTE_GATE {
                let bin = db_to_hist_bin(lufs as f32, LEVEL_HIST_BINS, BAND_HIST_STEP_DB);
                self.lufs_block_hist[bin] = self.lufs_block_hist[bin].saturating_add(1);
            }
        }
    }

    fn analyze_fft_hop(&mut self) {
        let mut raw_sq = 0.0_f64;
        let mut hop_peak = 0.0_f32;
        for i in 0..FFT_SIZE {
            let idx = (self.fft_write + i) % FFT_SIZE;
            let s = self.fft_ring[idx];
            raw_sq += f64::from(s) * f64::from(s);
            let a = s.abs();
            if a > hop_peak {
                hop_peak = a;
            }
            self.fft_re[i] = s * self.hann[i];
            self.fft_im[i] = 0.0;
        }

        fft_in_place(&mut self.fft_re[..], &mut self.fft_im[..]);

        // Parseval-calibrated one-sided mean-square power spectrum:
        // sum_{k=0}^{N/2} power[k] == windowed signal RMS^2.
        let norm = (FFT_SIZE as f64) * self.hann_power_sum;
        for k in 0..HALF_BINS {
            let re = f64::from(self.fft_re[k]);
            let im = f64::from(self.fft_im[k]);
            let scale = if k == 0 || k == HALF_BINS - 1 { 1.0 } else { 2.0 };
            self.power[k] = (scale * (re * re + im * im) / norm) as f32;
        }

        let df = self.sample_rate as f32 / FFT_SIZE as f32;
        let nyquist = self.sample_rate as f32 * 0.5;

        // 1. Compute locked 31-band energies (dBFS).
        let mut bands_db = [MIN_DBFS; EQ_BANDS];
        for (b_idx, def) in self.bands.iter().enumerate() {
            if def.low_hz >= nyquist {
                bands_db[b_idx] = MIN_DBFS;
                continue;
            }
            let k_lo = (def.low_hz / df).ceil().max(1.0) as usize;
            let k_hi = ((def.high_hz.min(nyquist)) / df).floor() as usize;
            let p_sum: f64 = if k_lo <= k_hi && k_lo < HALF_BINS {
                let end = k_hi.min(HALF_BINS - 1);
                let mut acc = 0.0_f64;
                for k in k_lo..=end {
                    acc += f64::from(self.power[k]);
                }
                acc
            } else {
                // Sub-bin low band at high sample rates (e.g. 96 kHz band 1):
                // linearly interpolate power at geometric center frequency.
                let kf = (def.center_hz / df).clamp(1.0, (HALF_BINS - 2) as f32);
                let k0 = kf.floor() as usize;
                let frac = f64::from(kf - k0 as f32);
                f64::from(self.power[k0]) * (1.0 - frac) + f64::from(self.power[k0 + 1]) * frac
            };
            bands_db[b_idx] = power_to_dbfs(p_sum) as f32;
        }

        let hop_rms_db = power_to_dbfs(raw_sq / FFT_SIZE as f64) as f32;
        let hop_peak_db = linear_to_dbfs(f64::from(hop_peak)) as f32;
        let hop_crest_db = (hop_peak_db - hop_rms_db).max(0.0);

        // 2. Accumulate active hops into track-level percentile histograms.
        if hop_rms_db >= ACTIVE_FRAME_MIN_DBFS {
            self.active_hops += 1;
            for (b, &band_val) in bands_db.iter().enumerate() {
                let hbin = db_to_hist_bin(band_val, BAND_HIST_BINS, BAND_HIST_STEP_DB);
                self.band_hist[b][hbin] = self.band_hist[b][hbin].saturating_add(1);
            }

            // Fine 200 Hz slices up to Nyquist (total power per 200 Hz slice).
            let max_slices = ((nyquist / FINE_SLICE_HZ).floor() as usize).min(FINE_SLICES);
            for s in 0..max_slices {
                let f0 = s as f32 * FINE_SLICE_HZ;
                let f1 = f0 + FINE_SLICE_HZ;
                let k_lo = (f0 / df).ceil().max(1.0) as usize;
                let k_hi = (f1 / df).floor() as usize;
                let mut acc = 0.0_f64;
                if k_lo <= k_hi && k_lo < HALF_BINS {
                    let end = k_hi.min(HALF_BINS - 1);
                    for k in k_lo..=end {
                        acc += f64::from(self.power[k]);
                    }
                }
                let db = power_to_dbfs(acc) as f32;
                let hbin = db_to_hist_bin(db, FINE_HIST_BINS, FINE_HIST_STEP_DB);
                self.fine_hist[s][hbin] = self.fine_hist[s][hbin].saturating_add(1);
            }

            // Short-window (~21–23 ms) FFT on the trailing segment of fft_ring
            // for frame-resolved lossy-artifact corroboration.
            self.record_short_hop();
        }

        self.last_reading = Some(SpectrumReading {
            bands_db,
            loudness_lufs: self.integrated_lufs(),
            peak_db: hop_peak_db,
            crest_db: hop_crest_db,
        });
    }

    /// Most recent per-hop reading.
    pub fn last_reading(&self) -> Option<&SpectrumReading> {
        self.last_reading.as_ref()
    }

    /// Track-level accumulated 31-band spectrum at a requested percentile
    /// (`percentile` in `0.0..=1.0`, e.g. `0.50` for median, `0.90` for P90).
    ///
    /// Using percentiles ensures isolated transient peaks cannot speak for the
    /// whole track.
    pub fn percentile_bands_db(&self, percentile: f32) -> [f32; EQ_BANDS] {
        let mut out = [MIN_DBFS; EQ_BANDS];
        if self.active_hops == 0 {
            return out;
        }
        let p = percentile.clamp(0.0, 1.0);
        for (b, slot) in out.iter_mut().enumerate() {
            *slot = hist_percentile(&self.band_hist[b], self.active_hops, p, BAND_HIST_STEP_DB);
        }
        out
    }

    /// Track-level summary [`SpectrumReading`] using median (50th-percentile)
    /// band energies, integrated BS.1770-4 gated loudness, true sample peak, and
    /// track crest factor.
    pub fn track_reading(&self) -> SpectrumReading {
        let peak_db = linear_to_dbfs(self.peak_linear) as f32;
        let active_rms_db = self.active_rms_db();
        let crest_db = if self.active_raw_blocks > 0 {
            (peak_db - active_rms_db).max(0.0)
        } else {
            0.0
        };
        SpectrumReading {
            bands_db: self.percentile_bands_db(0.50),
            loudness_lufs: self.integrated_lufs(),
            peak_db,
            crest_db,
        }
    }

    /// Integrated gated loudness (ITU-R BS.1770-4 K-weighted approximation,
    /// absolute gate `-70 LUFS`, relative gate `-10 LU`), LUFS.
    pub fn integrated_lufs(&self) -> f32 {
        // Stage 1: absolute gate (> -70 LUFS already enforced on insert).
        let mut abs_count = 0_u64;
        let mut abs_z_sum = 0.0_f64;
        for (bin, &cnt) in self.lufs_block_hist.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let lufs = hist_bin_to_db(bin, BAND_HIST_STEP_DB);
            let z = 10.0_f64.powf((f64::from(lufs) + 0.691) / 10.0);
            abs_z_sum += z * f64::from(cnt);
            abs_count += u64::from(cnt);
        }
        if abs_count == 0 {
            return MIN_DBFS;
        }
        let ungated_lufs = -0.691 + 10.0 * (abs_z_sum / abs_count as f64).log10();
        let rel_threshold = ungated_lufs + LUFS_RELATIVE_GATE_OFFSET;

        // Stage 2: relative gate (keep blocks >= ungated_lufs - 10 LU).
        let mut rel_count = 0_u64;
        let mut rel_z_sum = 0.0_f64;
        for (bin, &cnt) in self.lufs_block_hist.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let lufs = f64::from(hist_bin_to_db(bin, BAND_HIST_STEP_DB));
            if lufs < rel_threshold {
                continue;
            }
            let z = 10.0_f64.powf((lufs + 0.691) / 10.0);
            rel_z_sum += z * f64::from(cnt);
            rel_count += u64::from(cnt);
        }
        if rel_count == 0 {
            return ungated_lufs as f32;
        }
        (-0.691 + 10.0 * (rel_z_sum / rel_count as f64).log10()) as f32
    }

    fn active_rms_db(&self) -> f32 {
        if self.active_raw_blocks == 0 {
            return MIN_DBFS;
        }
        power_to_dbfs(self.active_raw_sq_sum / self.active_raw_blocks as f64) as f32
    }

    /// Short-term dynamic range (`P95 - P10` of active 100 ms RMS blocks), dB.
    pub fn dynamic_range_db(&self) -> f32 {
        if self.short_rms_active < 4 {
            return 0.0;
        }
        let p95 = hist_percentile(
            &self.short_rms_hist,
            self.short_rms_active,
            0.95,
            BAND_HIST_STEP_DB,
        );
        let p10 = hist_percentile(
            &self.short_rms_hist,
            self.short_rms_active,
            0.10,
            BAND_HIST_STEP_DB,
        );
        (p95 - p10).max(0.0)
    }

    /// Produce the complete track-level [`QualityReport`] from all accumulated
    /// audio.
    pub fn quality_report(&self) -> QualityReport {
        let bands_db = self.percentile_bands_db(0.50);
        let loudness_lufs = self.integrated_lufs();
        let peak_db = linear_to_dbfs(self.peak_linear) as f32;
        let crest_db = if self.active_raw_blocks > 0 {
            (peak_db - self.active_rms_db()).max(0.0)
        } else {
            0.0
        };
        let dynamic_range_db = self.dynamic_range_db();

        if self.sample_rate == 0 || self.active_hops < 4 {
            return QualityReport {
                spectral_ceiling_hz: 0,
                sample_rate: self.sample_rate,
                content_rate: self.sample_rate,
                lossy_origin: false,
                origin_class: OriginClass::Unknown,
                loudness_lufs,
                peak_db,
                crest_db,
                dynamic_range_db,
                bands_db,
                upgrade_verified: false,
                confidence: Confidence::new(0.0),
            };
        }

        let nyquist = self.sample_rate as f32 * 0.5;
        let max_slices = ((nyquist / FINE_SLICE_HZ).floor() as usize).min(FINE_SLICES);
        let mut fine_p90 = [MIN_DBFS; FINE_SLICES];
        for (s, slot) in fine_p90.iter_mut().enumerate().take(max_slices) {
            *slot = hist_percentile(&self.fine_hist[s], self.active_hops, 0.90, FINE_HIST_STEP_DB);
        }

        // High-mid reference level: mean P90 power across 4–10 kHz (slices 20..50).
        // Fall back to 1–4 kHz (slices 5..20) if 4–10 kHz is near silence.
        let mut ref_db = slice_mean_db(&fine_p90, 20, 50.min(max_slices));
        if ref_db < -90.0 {
            ref_db = slice_mean_db(&fine_p90, 5, 20.min(max_slices));
        }
        if ref_db <= CEILING_ABS_FLOOR_DB + 6.0 {
            return QualityReport {
                spectral_ceiling_hz: 0,
                sample_rate: self.sample_rate,
                content_rate: self.sample_rate,
                lossy_origin: false,
                origin_class: OriginClass::Unknown,
                loudness_lufs,
                peak_db,
                crest_db,
                dynamic_range_db,
                bands_db,
                upgrade_verified: false,
                confidence: Confidence::new(0.0),
            };
        }

        let active_threshold = (ref_db - CEILING_DB_BELOW_REF).max(CEILING_ABS_FLOOR_DB);

        // Scan downward from Nyquist requiring two consecutive active 200 Hz
        // slices so isolated alias spurs cannot spoof a high ceiling.
        let mut ceiling_slice = 0_usize;
        for s in (1..max_slices).rev() {
            if fine_p90[s] >= active_threshold && fine_p90[s - 1] >= active_threshold {
                ceiling_slice = s + 1;
                break;
            }
        }

        // Refine resampler transition skirts (e.g. 44.1 -> 96 kHz Kaiser filter
        // rolling off from 20.5 kHz through -6 dB at 22.05 kHz into a dead band
        // above 25 kHz): if there is a deep dead band above `ceiling_slice`,
        // locate the -10 dB knee so the reported ceiling reflects the true
        // content cutoff rather than the filter's stopband skirt.
        if ceiling_slice < max_slices && ceiling_slice >= 10 {
            let dead_start = (ceiling_slice + 3).min(max_slices);
            let dead_end = (ceiling_slice + 15).min(max_slices);
            if dead_end > dead_start {
                let dead_db = slice_mean_db(&fine_p90, dead_start, dead_end);
                if ref_db - dead_db >= 28.0 {
                    let knee_threshold = (ref_db - 10.0).max(CEILING_ABS_FLOOR_DB);
                    let mut knee_slice = ceiling_slice;
                    let search_lo = ceiling_slice.saturating_sub(15).max(1);
                    for s in (search_lo..ceiling_slice).rev() {
                        if fine_p90[s] >= knee_threshold && fine_p90[s - 1] >= knee_threshold {
                            knee_slice = s + 1;
                            break;
                        }
                    }
                    // Only pull back when a genuine gradual skirt (> 600 Hz) exists.
                    if ceiling_slice.saturating_sub(knee_slice) >= 3 {
                        ceiling_slice = knee_slice;
                    }
                }
            }
        }

        let raw_ceiling_hz = ((ceiling_slice as f32) * FINE_SLICE_HZ).round() as u32;
        let spectral_ceiling_hz = raw_ceiling_hz.min(self.sample_rate / 2);

        // Measure shelf steepness right at the ceiling (when room exists below Nyquist).
        let (shelf_drop_db, dead_above_db) = if ceiling_slice + 4 <= max_slices {
            let below_lo = ceiling_slice.saturating_sub(5);
            let below_db = slice_mean_db(&fine_p90, below_lo, ceiling_slice);
            let above_hi = (ceiling_slice + 6).min(max_slices);
            let above_db = slice_mean_db(&fine_p90, ceiling_slice, above_hi);
            let far_lo = (ceiling_slice + 3).min(max_slices);
            let far_hi = (ceiling_slice + 15).min(max_slices);
            let dead_db = if far_hi > far_lo {
                slice_mean_db(&fine_p90, far_lo, far_hi) - ref_db
            } else {
                above_db - ref_db
            };
            (below_db - above_db, dead_db)
        } else {
            (0.0, 0.0)
        };

        // Infer true content sample-rate class (never exceeding container rate).
        let content_rate = infer_content_rate(
            self.sample_rate,
            spectral_ceiling_hz,
            &fine_p90,
            max_slices,
            ref_db,
        );

        // Classify source origin with strict corroboration discipline:
        // ceiling alone may report `BandLimited` (fact), never `Mp3*` (accusation).
        let corroboration = self.detect_lossy_corroboration(spectral_ceiling_hz);
        let (origin_class, confidence) = classify_origin(
            self.sample_rate,
            spectral_ceiling_hz,
            shelf_drop_db,
            dead_above_db,
            corroboration,
            self.active_hops,
        );

        QualityReport {
            spectral_ceiling_hz,
            sample_rate: self.sample_rate,
            content_rate,
            lossy_origin: origin_class.is_lossy(),
            origin_class,
            loudness_lufs,
            peak_db,
            crest_db,
            dynamic_range_db,
            bands_db,
            upgrade_verified: false,
            confidence,
        }
    }

    /// Compute a short-window (~21–23 ms) FFT on the trailing segment of
    /// `fft_ring` and record the first `SHORT_STORED_BINS` (512) bin magnitudes
    /// (1 dB quantized `i8`) for independent lossy-artifact corroboration.
    fn record_short_hop(&mut self) {
        let short_n = if self.sample_rate > 48_000 { 2048 } else { 1024 };
        let start_offset = FFT_SIZE - short_n;
        if short_n == 2048 {
            for i in 0..2048 {
                let idx = (self.fft_write + start_offset + i) % FFT_SIZE;
                self.short_re[i] = self.fft_ring[idx] * self.short_hann_2048[i];
                self.short_im[i] = 0.0;
            }
        } else {
            for i in 0..1024 {
                let idx = (self.fft_write + start_offset + i) % FFT_SIZE;
                self.short_re[i] = self.fft_ring[idx] * self.short_hann_1024[i];
                self.short_im[i] = 0.0;
            }
        }
        fft_in_place(&mut self.short_re[..short_n], &mut self.short_im[..short_n]);

        // Store 20 * log10(|X[k]| / short_n) clamped to [-120, 0] dB as i8.
        let inv_n = 1.0_f64 / short_n as f64;
        let row = &mut self.short_hop_db[self.short_hop_write];
        for (k, slot) in row.iter_mut().enumerate() {
            let re = f64::from(self.short_re[k]) * inv_n;
            let im = f64::from(self.short_im[k]) * inv_n;
            let p = re * re + im * im;
            let db = if p <= 1e-12 {
                -120.0
            } else {
                (10.0 * p.log10()).clamp(-120.0, 0.0)
            };
            *slot = db.round() as i8;
        }
        self.short_hop_write = (self.short_hop_write + 1) % SHORT_MAX_HOPS;
        if self.short_hop_count < SHORT_MAX_HOPS {
            self.short_hop_count += 1;
        }
    }

    /// Measure independent lossy-codec artifacts from the ~21–23 ms short-STFT
    /// history, separate from the spectral ceiling itself.
    ///
    /// ## What this detects
    /// 1. **Passband MDCT spectral holes & frame dropouts**: in MPEG-1 Layer III
    ///    and similar transform codecs, psychoacoustic masking zeroes out
    ///    individual high-frequency MDCT bins/scalefactor bands on a
    ///    frame-by-frame basis, raising the fraction of upper-passband bins
    ///    dropping `>= 18 dB` below the frame's band median (or `>= 25 dB` below
    ///    their own track P90) far above lossless baselines (clearly fires on
    ///    128 / 96 / 64 kbps MP3, even against a `-110 dB` brickwall FIR filter).
    /// 2. **Hard-zeroed transform-domain stopband floor**: linear lossless
    ///    lowpass filters (FIR, IIR/Butterworth, analog roll-off, resamplers)
    ///    attenuate stopband energy proportionally, so stopband level tracks
    ///    passband dynamics frame-by-frame (`corr ~0.89–0.97`, `std >= 2.8 dB`).
    ///    MP3 encoders hard-zero MDCT coefficients above the cutoff (`rzero`),
    ///    leaving only a flat, signal-independent synthesis/PCM rounding floor
    ///    (`corr < 0.35`, `std < 2.2 dB`; fires cleanly on 320 / 192 / 128 / 96 kbps).
    ///
    /// ## What this cannot detect (documented honest limitations)
    /// - A lossless file passed through an artificial `>= 100 dB` digital
    ///   brickwall FIR filter and truncated to 16-bit PCM pushes the filter
    ///   stopband completely below `-96 dBFS` 16-bit quantization noise, which
    ///   can mimic a hard-zeroed stopband floor (Signal 2).
    /// - A lossy file transcoded above 20.9 kHz or re-dithered with loud
    ///   passband-correlated shaped noise above the cutoff may fail to trigger
    ///   corroboration and will conservatively report `BandLimited` or `Unknown`.
    fn detect_lossy_corroboration(&self, spectral_ceiling_hz: u32) -> LossyCorroboration {
        let n_hops = self.short_hop_count;
        if n_hops < 8 || self.sample_rate == 0 || spectral_ceiling_hz < 5_000 {
            return LossyCorroboration::default();
        }
        let short_n = if self.sample_rate > 48_000 { 2048 } else { 1024 };
        let df = self.sample_rate as f32 / short_n as f32;
        let ceil = spectral_ceiling_hz as f32;

        // 1. Passband MDCT spectral-hole & frame-dropout density in
        //    [max(4000, ceil - 2500), ceil - 300] Hz.
        let edge_lo_hz = (ceil - 2_500.0).max(4_000.0);
        let edge_hi_hz = (ceil - 300.0).max(edge_lo_hz + 400.0);
        let e_lo = ((edge_lo_hz / df).floor() as usize).clamp(1, SHORT_STORED_BINS - 1);
        let e_hi = ((edge_hi_hz / df).ceil() as usize).clamp(e_lo + 1, SHORT_STORED_BINS);
        let e_bins = e_hi - e_lo;

        let mut hole_hits = 0_usize;
        let mut drop_hits = 0_usize;
        let mut total_cells = 0_usize;

        // Per-bin P90 across active hops in the edge band.
        let mut bin_p90 = vec![-120.0_f32; e_bins];
        let mut col_vals = Vec::with_capacity(n_hops);
        for (bi, p90_slot) in bin_p90.iter_mut().enumerate() {
            let k = e_lo + bi;
            col_vals.clear();
            for h in 0..n_hops {
                col_vals.push(f32::from(self.short_hop_db[h][k]));
            }
            col_vals.sort_by(|a, b| a.total_cmp(b));
            let p_idx = ((n_hops as f32 * 0.90).floor() as usize).min(n_hops - 1);
            *p90_slot = col_vals[p_idx];
        }

        let mut frame_vals = Vec::with_capacity(e_bins);
        for h in 0..n_hops {
            let row = &self.short_hop_db[h];
            frame_vals.clear();
            for &v in &row[e_lo..e_hi] {
                frame_vals.push(f32::from(v));
            }
            frame_vals.sort_by(|a, b| a.total_cmp(b));
            let f_med = frame_vals[e_bins / 2];
            for (bi, &v_i8) in row[e_lo..e_hi].iter().enumerate() {
                let v = f32::from(v_i8);
                total_cells += 1;
                if v < f_med - CORR_HOLE_DEPTH_DB {
                    hole_hits += 1;
                }
                if v < bin_p90[bi] - CORR_DROP_DEPTH_DB {
                    drop_hits += 1;
                }
            }
        }

        let hole_rate = if total_cells > 0 {
            hole_hits as f32 / total_cells as f32
        } else {
            0.0
        };
        let drop_rate = if total_cells > 0 {
            drop_hits as f32 / total_cells as f32
        } else {
            0.0
        };
        let passband_holes = hole_rate >= CORR_MIN_HOLE_RATE || drop_rate >= CORR_MIN_DROP_RATE;

        // 2. Hard-zeroed stopband temporal decorrelation & floor flatness:
        //    compare passband [max(4000, ceil - 4000), ceil - 600] vs
        //    stopband [ceil + 800, min(Nyquist - 200, ceil + 3500, 23_800)].
        let nyq = (self.sample_rate as f32 * 0.5).min(df * (SHORT_STORED_BINS - 1) as f32);
        let p_lo = (((ceil - 4_000.0).max(4_000.0)) / df).floor() as usize;
        let p_hi = (((ceil - 600.0).max(4_400.0)) / df).ceil() as usize;
        let s_lo = ((ceil + 800.0) / df).floor() as usize;
        let s_hi = (((ceil + 3_500.0).min(nyq - 200.0)) / df).ceil() as usize;

        let p_lo = p_lo.clamp(1, SHORT_STORED_BINS - 1);
        let p_hi = p_hi.clamp(p_lo + 1, SHORT_STORED_BINS);
        let s_lo = s_lo.min(SHORT_STORED_BINS);
        let s_hi = s_hi.min(SHORT_STORED_BINS);

        let (zeroed_stopband, stop_corr, stop_std) = if s_hi >= s_lo + 3 {
            let mut ep = Vec::with_capacity(n_hops);
            let mut es = Vec::with_capacity(n_hops);
            for h in 0..n_hops {
                let row = &self.short_hop_db[h];
                let mp = row[p_lo..p_hi].iter().map(|&v| f64::from(v)).sum::<f64>()
                    / (p_hi - p_lo) as f64;
                let ms = row[s_lo..s_hi].iter().map(|&v| f64::from(v)).sum::<f64>()
                    / (s_hi - s_lo) as f64;
                ep.push(mp);
                es.push(ms);
            }
            let mean_p = ep.iter().sum::<f64>() / n_hops as f64;
            let mean_s = es.iter().sum::<f64>() / n_hops as f64;
            let mut cov = 0.0_f64;
            let mut var_p = 0.0_f64;
            let mut var_s = 0.0_f64;
            for i in 0..n_hops {
                let dp = ep[i] - mean_p;
                let ds = es[i] - mean_s;
                cov += dp * ds;
                var_p += dp * dp;
                var_s += ds * ds;
            }
            let std_p = (var_p / n_hops as f64).sqrt();
            let std_s = (var_s / n_hops as f64).sqrt();
            let corr = if std_p > 1e-6 && std_s > 1e-6 {
                (cov / (var_p * var_s).sqrt()) as f32
            } else {
                0.0
            };
            let std_s_f32 = std_s as f32;
            // Require meaningful passband variation (std_p >= 1.5 dB) so a
            // completely static test tone cannot falsely appear decorrelated.
            let is_zeroed = std_p >= 1.5
                && corr < CORR_MAX_ZEROED_STOP_CORR
                && std_s_f32 < CORR_MAX_ZEROED_STOP_STD_DB;
            (is_zeroed, corr, std_s_f32)
        } else {
            (false, 1.0, 9.99)
        };

        LossyCorroboration {
            corroborated: passband_holes || zeroed_stopband,
            passband_holes,
            zeroed_stopband,
            hole_rate,
            drop_rate,
            stop_corr,
            stop_std,
        }
    }

    /// Compute a smoothed, clamped auto-EQ [`EqCurve`] suggestion from the
    /// track's accumulated median 31-band spectrum.
    pub fn suggest_auto_eq(&self) -> EqCurve {
        suggest_auto_eq(&self.percentile_bands_db(0.50))
    }
}

impl Default for SpectrumAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

/// Compute a clamped, adjacent-band-smoothed auto-EQ [`EqCurve`] suggestion
/// that moves `bands_db` toward [`AUTO_EQ_TARGET_CURVE_DB`].
///
/// Guarantees:
/// - Every gain is within `[-AUTO_EQ_MAX_GAIN_DB, +AUTO_EQ_MAX_GAIN_DB]` (±12 dB).
/// - Every adjacent pair satisfies `|g[i+1] - g[i]| <= AUTO_EQ_MAX_ADJACENT_STEP_DB` (3 dB).
/// - Completely silent spectra return a flat 0 dB curve.
pub fn suggest_auto_eq(bands_db: &[f32; EQ_BANDS]) -> EqCurve {
    // Reference loudness anchor across core musical mids (bands 7..=21, ~100 Hz..3.5 kHz).
    let mut mid_vals = [0.0_f32; 15];
    let mut active_mids = 0_usize;
    for b in 7..=21 {
        if bands_db[b] > MIN_DBFS + 5.0 {
            mid_vals[active_mids] = bands_db[b] - AUTO_EQ_TARGET_CURVE_DB[b];
            active_mids += 1;
        }
    }
    if active_mids == 0 {
        return EqCurve::default();
    }
    mid_vals[..active_mids].sort_by(|a, b| a.total_cmp(b));
    let ref_offset = mid_vals[active_mids / 2];

    // Gentle proportional correction (0.70 strength) clamped to ±12 dB.
    const STRENGTH: f32 = 0.70;
    let mut raw = [0.0_f32; EQ_BANDS];
    for i in 0..EQ_BANDS {
        let delta = AUTO_EQ_TARGET_CURVE_DB[i] - (bands_db[i] - ref_offset);
        raw[i] = (delta * STRENGTH).clamp(-AUTO_EQ_MAX_GAIN_DB, AUTO_EQ_MAX_GAIN_DB);
    }

    // Smooth with a single 3-tap `[0.25, 0.50, 0.25]` pass to avoid sharp comb
    // artifacts.
    let mut g = [0.0_f32; EQ_BANDS];
    for i in 0..EQ_BANDS {
        let left = if i > 0 { raw[i - 1] } else { raw[i] };
        let right = if i + 1 < EQ_BANDS { raw[i + 1] } else { raw[i] };
        g[i] = 0.25 * left + 0.50 * raw[i] + 0.25 * right;
    }

    // Enforce the adjacent-band step limit via bidirectional slew clamping
    // (guaranteed exact convergence in 1 forward + 1 backward pass).
    let step = AUTO_EQ_MAX_ADJACENT_STEP_DB;
    for i in 1..EQ_BANDS {
        g[i] = g[i].clamp(g[i - 1] - step, g[i - 1] + step);
    }
    for i in (0..EQ_BANDS - 1).rev() {
        g[i] = g[i].clamp(g[i + 1] - step, g[i + 1] + step);
    }
    for v in &mut g {
        *v = v.clamp(-AUTO_EQ_MAX_GAIN_DB, AUTO_EQ_MAX_GAIN_DB);
    }

    EqCurve { gains_db: g }
}

/// Apply an [`EqCurve`] mathematically to a 31-band spectrum (for test
/// verification and target-distance evaluation; does NOT filter audio).
pub fn apply_eq_to_spectrum(bands_db: &[f32; EQ_BANDS], curve: &EqCurve) -> [f32; EQ_BANDS] {
    let mut out = [MIN_DBFS; EQ_BANDS];
    for i in 0..EQ_BANDS {
        out[i] = (bands_db[i] + curve.gains_db[i]).clamp(MIN_DBFS, 0.0);
    }
    out
}

/// Root-mean-square spectral distance (dB) between a level-aligned 31-band
/// spectrum and [`AUTO_EQ_TARGET_CURVE_DB`].
pub fn distance_to_target_db(bands_db: &[f32; EQ_BANDS]) -> f32 {
    let mut mid_vals = [0.0_f32; 15];
    let mut active_mids = 0_usize;
    for b in 7..=21 {
        if bands_db[b] > MIN_DBFS + 5.0 {
            mid_vals[active_mids] = bands_db[b] - AUTO_EQ_TARGET_CURVE_DB[b];
            active_mids += 1;
        }
    }
    if active_mids == 0 {
        return 0.0;
    }
    mid_vals[..active_mids].sort_by(|a, b| a.total_cmp(b));
    let ref_offset = mid_vals[active_mids / 2];

    let mut sq_sum = 0.0_f64;
    for i in 0..EQ_BANDS {
        let diff = f64::from((bands_db[i] - ref_offset) - AUTO_EQ_TARGET_CURVE_DB[i]);
        sq_sum += diff * diff;
    }
    (sq_sum / EQ_BANDS as f64).sqrt() as f32
}

/// Conservatively compare `before` and `after` [`QualityReport`]s to verify
/// whether claimed upgrade processing (e.g. bandwidth extension / upscaling)
/// measurably occurred.
///
/// Conservative by design: when in doubt, returns `upgrade_verified: false`
/// with plain-language `reasons`.
pub fn verify_upgrade(before: &QualityReport, after: &QualityReport) -> UpgradeVerification {
    let ceiling_delta_hz = after.spectral_ceiling_hz as i32 - before.spectral_ceiling_hz as i32;
    let defs = band_definitions();

    // Mean absolute band change across non-silent bands.
    let mut abs_sum = 0.0_f32;
    let mut abs_cnt = 0_usize;
    for i in 0..EQ_BANDS {
        if before.bands_db[i] > MIN_DBFS + 5.0 || after.bands_db[i] > MIN_DBFS + 5.0 {
            abs_sum += (after.bands_db[i] - before.bands_db[i]).abs();
            abs_cnt += 1;
        }
    }
    let mean_band_delta_db = if abs_cnt > 0 {
        abs_sum / abs_cnt as f32
    } else {
        0.0
    };

    // High-band energy delta above `before.spectral_ceiling_hz` (or top 3 bands
    // if `before` ceiling is already near/above 16 kHz).
    let mut hi_sum = 0.0_f32;
    let mut hi_cnt = 0_usize;
    let hi_cutoff = (before.spectral_ceiling_hz as f32 * 0.90).min(15_000.0);
    for (i, d) in defs.iter().enumerate() {
        if d.center_hz >= hi_cutoff {
            hi_sum += after.bands_db[i] - before.bands_db[i];
            hi_cnt += 1;
        }
    }
    let high_band_delta_db = if hi_cnt > 0 {
        hi_sum / hi_cnt as f32
    } else {
        0.0
    };

    let mut reasons = Vec::new();

    if !before.confidence.meets(MIN_QUALITY_CONFIDENCE)
        || !after.confidence.meets(MIN_QUALITY_CONFIDENCE)
        || before.spectral_ceiling_hz == 0
        || after.spectral_ceiling_hz == 0
    {
        reasons.push(
            "insufficient measurement confidence in before or after quality report".to_string(),
        );
    }

    if ceiling_delta_hz < -500 {
        reasons.push(format!(
            "spectral ceiling decreased by {} Hz after processing",
            -ceiling_delta_hz
        ));
    }

    if after.sample_rate > before.sample_rate
        && ceiling_delta_hz < 1000
        && after.content_rate <= before.content_rate
    {
        reasons.push(format!(
            "container sample rate increased ({} -> {} Hz) without measurable ceiling or content-rate extension",
            before.sample_rate, after.sample_rate
        ));
    }

    if after.crest_db < 2.0 && before.crest_db >= 4.0 {
        reasons.push(format!(
            "dynamics severely degraded after processing (crest {:.1} -> {:.1} dB)",
            before.crest_db, after.crest_db
        ));
    }

    let ceiling_extended = ceiling_delta_hz >= 1000 && high_band_delta_db >= 3.0;
    let content_rate_extended =
        after.content_rate > before.content_rate && ceiling_delta_hz >= 1000;

    if !ceiling_extended && !content_rate_extended {
        if ceiling_delta_hz < 1000 {
            reasons.push(format!(
                "spectral ceiling did not extend meaningfully (delta = {ceiling_delta_hz:+} Hz, need >= +1000 Hz)"
            ));
        } else {
            reasons.push(format!(
                "high-band energy did not increase meaningfully (delta = {high_band_delta_db:+.1} dB, need >= +3.0 dB)"
            ));
        }
    }

    let verified = reasons.is_empty();
    if verified {
        reasons.push(format!(
            "verified: spectral ceiling extended by +{ceiling_delta_hz} Hz with {high_band_delta_db:+.1} dB high-band gain"
        ));
    }

    UpgradeVerification {
        upgrade_verified: verified,
        ceiling_delta_hz,
        high_band_delta_db,
        mean_band_delta_db,
        reasons,
    }
}

/// Conservatively verify whether a claimed [`EqCurve`] was measurably applied
/// between `before` and `after` (band energies moved in the claimed direction).
pub fn verify_eq_upgrade(
    before: &QualityReport,
    after: &QualityReport,
    claimed_eq: &EqCurve,
) -> UpgradeVerification {
    let ceiling_delta_hz = after.spectral_ceiling_hz as i32 - before.spectral_ceiling_hz as i32;
    let mut reasons = Vec::new();

    if !before.confidence.meets(MIN_QUALITY_CONFIDENCE)
        || !after.confidence.meets(MIN_QUALITY_CONFIDENCE)
    {
        reasons.push(
            "insufficient measurement confidence in before or after quality report".to_string(),
        );
    }

    // Align overall level drift so a uniform gain change does not spoof EQ.
    let mut delta_all = [0.0_f32; EQ_BANDS];
    let mut active_abs_sum = 0.0_f32;
    let mut active_cnt = 0_usize;
    for (i, d_slot) in delta_all.iter_mut().enumerate() {
        *d_slot = after.bands_db[i] - before.bands_db[i];
        if before.bands_db[i] > MIN_DBFS + 5.0 || after.bands_db[i] > MIN_DBFS + 5.0 {
            active_abs_sum += d_slot.abs();
            active_cnt += 1;
        }
    }
    let mean_band_delta_db = if active_cnt > 0 {
        active_abs_sum / active_cnt as f32
    } else {
        0.0
    };

    let mut checked = 0_usize;
    let mut matched = 0_usize;
    let mut hi_sum = 0.0_f32;
    let mut hi_cnt = 0_usize;
    for (i, &claimed) in claimed_eq.gains_db.iter().enumerate() {
        if i >= 26 {
            hi_sum += delta_all[i];
            hi_cnt += 1;
        }
        if claimed.abs() >= 2.0 && before.bands_db[i] > MIN_DBFS + 10.0 {
            checked += 1;
            let actual = delta_all[i];
            if actual.signum() == claimed.signum() && actual.abs() >= claimed.abs() * 0.40 {
                matched += 1;
            }
        }
    }
    let high_band_delta_db = if hi_cnt > 0 {
        hi_sum / hi_cnt as f32
    } else {
        0.0
    };

    if checked == 0 {
        reasons.push("claimed EQ curve has no active bands >= 2.0 dB to verify".to_string());
    } else if (matched as f32 / checked as f32) < 0.70 {
        reasons.push(format!(
            "only {matched}/{checked} active EQ bands moved in the claimed direction"
        ));
    }

    let verified = reasons.is_empty();
    if verified {
        reasons.push(format!(
            "verified: {matched}/{checked} active EQ bands moved in the claimed direction"
        ));
    }

    UpgradeVerification {
        upgrade_verified: verified,
        ceiling_delta_hz,
        high_band_delta_db,
        mean_band_delta_db,
        reasons,
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
struct LossyCorroboration {
    corroborated: bool,
    passband_holes: bool,
    zeroed_stopband: bool,
    hole_rate: f32,
    drop_rate: f32,
    stop_corr: f32,
    stop_std: f32,
}

/// Smallest standard sample rate whose Nyquist (`rate / 2`) covers `ceiling_hz`,
/// respecting the container's 44.1 kHz vs. 48 kHz family when the ceiling sits
/// inside that band, and never exceeding `container_rate`.
fn standard_rate_for_ceiling(ceiling_hz: u32, container_rate: u32) -> u32 {
    if ceiling_hz == 0 || container_rate == 0 {
        return container_rate;
    }
    let is_44k_family = container_rate.is_multiple_of(11_025);
    let rate = if ceiling_hz <= 4_000 {
        8_000
    } else if ceiling_hz <= 5_512 {
        11_025
    } else if ceiling_hz <= 8_000 {
        16_000
    } else if ceiling_hz <= 11_025 {
        22_050
    } else if ceiling_hz <= 12_000 {
        24_000
    } else if ceiling_hz <= 16_000 {
        32_000
    } else if ceiling_hz <= 22_050 {
        if is_44k_family { 44_100 } else { 48_000 }
    } else if ceiling_hz <= 24_000 {
        48_000
    } else if ceiling_hz <= 44_100 {
        if is_44k_family { 88_200 } else { 96_000 }
    } else if ceiling_hz <= 48_000 {
        96_000
    } else if ceiling_hz <= 88_200 {
        if is_44k_family { 176_400 } else { 192_000 }
    } else {
        192_000
    };
    rate.min(container_rate)
}

fn infer_content_rate(
    sample_rate: u32,
    spectral_ceiling_hz: u32,
    fine_p90: &[f32; FINE_SLICES],
    max_slices: usize,
    ref_db: f32,
) -> u32 {
    if spectral_ceiling_hz == 0 || sample_rate == 0 {
        return sample_rate;
    }

    // Any ceiling <= 16 kHz maps directly to the smallest standard rate whose
    // Nyquist covers it (<= 32,000 Hz), regardless of container rate (e.g. a
    // 12.2 kHz lowpassed 96 kHz file reads 32,000, never 44,100 or 96,000).
    if spectral_ceiling_hz <= 16_000 {
        return standard_rate_for_ceiling(spectral_ceiling_hz, sample_rate);
    }

    if sample_rate <= 44_100 {
        return standard_rate_for_ceiling(spectral_ceiling_hz, sample_rate);
    }

    if sample_rate <= 48_000 {
        if spectral_ceiling_hz <= 21_600 {
            return 44_100;
        }
        return standard_rate_for_ceiling(spectral_ceiling_hz, sample_rate);
    }

    // High-rate container (> 48 kHz, e.g. 88.2 / 96 / 192 kHz):
    // Require sustained real content above 24.5 kHz (slices 123..160 = 24.6..32 kHz)
    // to confirm genuine hi-res content.
    let hi_lo = 123.min(max_slices);
    let hi_hi = 160.min(max_slices);
    let has_ultrasonic = hi_hi > hi_lo
        && spectral_ceiling_hz >= 25_000
        && slice_mean_db(fine_p90, hi_lo, hi_hi) >= (ref_db - 24.0).max(CEILING_ABS_FLOOR_DB);

    if has_ultrasonic {
        return standard_rate_for_ceiling(spectral_ceiling_hz, sample_rate);
    }

    // No ultrasonic content: distinguish 44.1 kHz vs 48 kHz original content.
    // A 44.1 kHz source upsampled to 96 kHz rolls off across 21.6–23.8 kHz
    // relative to 18–20 kHz, whereas a true 48 kHz source stays flat to ~23.5 kHz.
    let pass_18_20 = slice_mean_db(fine_p90, 90.min(max_slices), 100.min(max_slices));
    let band_22_23 = slice_mean_db(fine_p90, 110.min(max_slices), 118.min(max_slices));
    if spectral_ceiling_hz <= 22_600 || (pass_18_20 - band_22_23) >= 6.0 {
        44_100
    } else {
        48_000
    }
}

fn classify_origin(
    sample_rate: u32,
    spectral_ceiling_hz: u32,
    shelf_drop_db: f32,
    dead_above_db: f32,
    corroboration: LossyCorroboration,
    active_hops: u64,
) -> (OriginClass, Confidence) {
    let hop_factor = ((active_hops as f32) / 24.0).clamp(0.4, 1.0);
    let nyquist = sample_rate / 2;

    let is_brickwall = shelf_drop_db >= SHELF_MIN_DROP_DB && dead_above_db <= -25.0;

    // 1. Steep spectral ceiling below 20.9 kHz:
    //    - WITH independent lossy corroboration -> MP3-class accusation.
    //    - WITHOUT independent lossy corroboration -> honest `BandLimited`
    //      (`lossy_origin = false`). Ceiling alone never accuses.
    if is_brickwall && spectral_ceiling_hz <= 20_900 {
        let shelf_conf = ((shelf_drop_db - SHELF_MIN_DROP_DB) / 25.0).clamp(0.0, 1.0);
        if corroboration.corroborated {
            let bonus = if corroboration.passband_holes && corroboration.zeroed_stopband {
                0.04
            } else {
                0.0
            };
            let conf = (0.72 + 0.22 * shelf_conf + bonus) * hop_factor;
            let class = if spectral_ceiling_hz <= 17_400 {
                OriginClass::Mp3128OrBelow
            } else if spectral_ceiling_hz <= 19_500 {
                OriginClass::Mp3192
            } else {
                OriginClass::Mp3320
            };
            return (class, Confidence::new(conf));
        } else {
            // Clear band-limiting, no independent lossy evidence -> BandLimited.
            let conf = (0.70 + 0.20 * shelf_conf) * hop_factor;
            return (OriginClass::BandLimited, Confidence::new(conf));
        }
    }

    // 2. Full-bandwidth content up to >= 21.0 kHz (or within 1 kHz of 44.1 kHz
    //    Nyquist) with no codec brickwall below 20.9 kHz -> Lossless.
    if spectral_ceiling_hz >= 21_000 || (nyquist <= 22_050 && spectral_ceiling_hz >= 21_000) {
        let conf = 0.90 * hop_factor;
        return (OriginClass::Lossless, Confidence::new(conf));
    }

    // 3. Low ceiling without a clear brickwall shelf (e.g. warm acoustic track
    //    or gentle analog roll-off): abstain rather than over-claiming Lossless
    //    or falsely accusing a warm recording of being lossy.
    (OriginClass::Unknown, Confidence::new(0.30 * hop_factor))
}

#[inline]
fn power_to_dbfs(power: f64) -> f64 {
    if power <= 1e-12 {
        f64::from(MIN_DBFS)
    } else {
        (10.0 * power.log10()).clamp(f64::from(MIN_DBFS), 0.0)
    }
}

#[inline]
fn linear_to_dbfs(amp: f64) -> f64 {
    if amp <= 1e-6 {
        f64::from(MIN_DBFS)
    } else {
        (20.0 * amp.log10()).clamp(f64::from(MIN_DBFS), 0.0)
    }
}

#[inline]
fn db_to_hist_bin(db: f32, n_bins: usize, step_db: f32) -> usize {
    let clamped = db.clamp(MIN_DBFS, 0.0);
    let idx = ((clamped - MIN_DBFS) / step_db).round() as isize;
    idx.clamp(0, (n_bins - 1) as isize) as usize
}

#[inline]
fn hist_bin_to_db(bin: usize, step_db: f32) -> f32 {
    (MIN_DBFS + bin as f32 * step_db).clamp(MIN_DBFS, 0.0)
}

fn hist_percentile(hist: &[u32], total: u64, percentile: f32, step_db: f32) -> f32 {
    if total == 0 {
        return MIN_DBFS;
    }
    let target = ((total as f64) * f64::from(percentile)).ceil().max(1.0) as u64;
    let mut accum = 0_u64;
    for (bin, &cnt) in hist.iter().enumerate() {
        accum += u64::from(cnt);
        if accum >= target {
            return hist_bin_to_db(bin, step_db);
        }
    }
    0.0
}

fn slice_mean_db(slices: &[f32], start: usize, end: usize) -> f32 {
    if end <= start {
        return MIN_DBFS;
    }
    let mut sum = 0.0_f64;
    for &v in &slices[start..end] {
        sum += f64::from(v);
    }
    (sum / (end - start) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_31_bands_partition_20hz_to_20khz_log_spaced() {
        let defs = band_definitions();
        assert_eq!(defs.len(), EQ_BANDS);
        assert!((defs[0].low_hz - 20.0).abs() < 1e-3);
        assert!((defs[EQ_BANDS - 1].high_hz - 20_000.0).abs() < 1e-1);
        // Band 15 is exact geometric midpoint of [20, 20_000] = sqrt(400_000) ≈ 632.46 Hz.
        let expected_mid = (20.0_f32 * 20_000.0).sqrt();
        assert!((defs[15].center_hz - expected_mid).abs() < 1e-2);
        assert!((band_center_hz(15) - expected_mid).abs() < 1e-2);

        // Equal log width across all 31 bands, contiguous with zero gaps.
        let expected_ratio = (20_000.0_f32 / 20.0).powf(1.0 / EQ_BANDS as f32);
        for i in 0..EQ_BANDS {
            let ratio = defs[i].high_hz / defs[i].low_hz;
            assert!((ratio - expected_ratio).abs() < 1e-4);
            if i + 1 < EQ_BANDS {
                assert!((defs[i].high_hz - defs[i + 1].low_hz).abs() < 1e-2);
            }
            assert_eq!(band_for_frequency(defs[i].center_hz), Some(i));
        }
        assert_eq!(band_for_frequency(19.9), None);
        assert_eq!(band_for_frequency(20_000.1), None);
        assert_eq!(band_for_frequency(20.0), Some(0));
        assert_eq!(band_for_frequency(20_000.0), Some(EQ_BANDS - 1));
    }

    #[test]
    fn auto_eq_clamps_smooths_and_moves_lowpassed_spectrum_toward_target() {
        // Simulate a 12 kHz lowpassed spectrum: flat around -30 dBFS up to band 27,
        // then dropping sharply to -75 dBFS in bands 28..30.
        let mut spec = [-30.0_f32; EQ_BANDS];
        spec[28] = -55.0;
        spec[29] = -72.0;
        spec[30] = -78.0;

        let curve = suggest_auto_eq(&spec);
        for &g in &curve.gains_db {
            assert!(
                (-AUTO_EQ_MAX_GAIN_DB..=AUTO_EQ_MAX_GAIN_DB).contains(&g),
                "gain out of clamp: {g}"
            );
        }
        for w in curve.gains_db.windows(2) {
            assert!(
                (w[1] - w[0]).abs() <= AUTO_EQ_MAX_ADJACENT_STEP_DB + 1e-4,
                "adjacent jump too large: {} -> {}",
                w[0],
                w[1]
            );
        }

        let before_dist = distance_to_target_db(&spec);
        let after_spec = apply_eq_to_spectrum(&spec, &curve);
        let after_dist = distance_to_target_db(&after_spec);
        assert!(
            after_dist < before_dist - 1.0,
            "expected EQ to reduce distance to target: before={before_dist:.2}, after={after_dist:.2}"
        );
    }

    #[test]
    fn verify_upgrade_rejects_placebo_and_accepts_real_ceiling_extension() {
        let mut before = QualityReport {
            spectral_ceiling_hz: 12_200,
            sample_rate: 44_100,
            content_rate: 44_100,
            lossy_origin: true,
            origin_class: OriginClass::Mp3128OrBelow,
            loudness_lufs: -14.0,
            peak_db: -1.0,
            crest_db: 12.0,
            dynamic_range_db: 8.0,
            bands_db: [-30.0; EQ_BANDS],
            upgrade_verified: false,
            confidence: Confidence::new(0.9),
        };
        before.bands_db[28] = -70.0;
        before.bands_db[29] = -75.0;
        before.bands_db[30] = -78.0;

        // Placebo / unchanged -> false
        let placebo = verify_upgrade(&before, &before);
        assert!(!placebo.upgrade_verified);
        assert!(!placebo.reasons.is_empty());

        // Fake container upsample (44.1 -> 96 kHz with no ceiling gain) -> false
        let mut fake_up = before.clone();
        fake_up.sample_rate = 96_000;
        let fake_v = verify_upgrade(&before, &fake_up);
        assert!(!fake_v.upgrade_verified);

        // Genuine ceiling + high-band energy extension -> true
        let mut real_up = before.clone();
        real_up.spectral_ceiling_hz = 19_600;
        real_up.bands_db[28] = -36.0;
        real_up.bands_db[29] = -38.0;
        real_up.bands_db[30] = -42.0;
        let real_v = verify_upgrade(&before, &real_up);
        assert!(real_v.upgrade_verified, "reasons: {:?}", real_v.reasons);
    }

    #[test]
    fn silence_and_gentle_natural_rolloff_abstain_as_unknown() {
        // 1. Pure silence abstains cleanly.
        let mut a = SpectrumAnalyzer::new();
        let silent = PcmBlock {
            start: 0.0,
            sample_rate: 44_100,
            channels: 1,
            samples: vec![0.0; 44_100],
        };
        a.push_pcm(&silent);
        let rep = a.quality_report();
        assert_eq!(rep.origin_class, OriginClass::Unknown);
        assert!(!rep.lossy_origin);
        assert_eq!(rep.confidence.score(), 0.0);

        // 2. Warm acoustic harmonic spectrum (harmonics decaying smoothly across
        //    200 Hz–14 kHz with gentle natural taper, no codec brickwall cliff).
        //    Must abstain as Unknown rather than over-claiming Lossless or
        //    falsely accusing a warm acoustic recording of being lossy.
        let mut b = SpectrumAnalyzer::new();
        let sr = 44_100_u32;
        let n = sr as usize * 3;
        let mut samples = vec![0.0_f32; n];
        for (i, slot) in samples.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let mut v = 0.0_f32;
            // Dense harmonics spaced 200 Hz all the way to 21.6 kHz with smooth
            // exponential acoustic roll-off (~-2.7 dB/kHz, NO brickwall cliff):
            // crosses -20 dB below 4–10 kHz around ~14 kHz while continuing to
            // fade gently rather than dropping off a codec cliff.
            for h in 2..=108 {
                let f = 200.0 * h as f32;
                let gain = 0.08 * (-f / 3200.0).exp();
                v += (TAU * f * t + h as f32 * 0.7).sin() * gain;
            }
            *slot = v.clamp(-0.9, 0.9);
        }
        for (idx, chunk) in samples.chunks(1024).enumerate() {
            b.push_pcm(&PcmBlock {
                start: (idx * 1024) as f64 / f64::from(sr),
                sample_rate: sr,
                channels: 1,
                samples: chunk.to_vec(),
            });
        }
        let warm = b.quality_report();
        assert_eq!(
            warm.origin_class,
            OriginClass::Unknown,
            "gentle roll-off should abstain as Unknown, got {:?} (ceil={}Hz, conf={:.2})",
            warm.origin_class,
            warm.spectral_ceiling_hz,
            warm.confidence.score()
        );
        assert!(!warm.lossy_origin);
    }

    #[test]
    fn content_rate_derives_smallest_standard_rate_covering_ceiling() {
        assert_eq!(standard_rate_for_ceiling(12_200, 96_000), 32_000);
        assert_eq!(standard_rate_for_ceiling(11_200, 44_100), 24_000);
        assert_eq!(standard_rate_for_ceiling(15_200, 44_100), 32_000);
        assert_eq!(standard_rate_for_ceiling(16_800, 44_100), 44_100);
        assert_eq!(standard_rate_for_ceiling(22_000, 44_100), 44_100);
        assert_eq!(standard_rate_for_ceiling(22_000, 48_000), 48_000);
        assert_eq!(standard_rate_for_ceiling(40_000, 96_000), 96_000);
        assert_eq!(standard_rate_for_ceiling(40_000, 88_200), 88_200);
        assert_eq!(standard_rate_for_ceiling(7_500, 48_000), 16_000);
    }
}
