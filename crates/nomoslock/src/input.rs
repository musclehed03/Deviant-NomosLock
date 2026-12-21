//! Input adapters: how sound (or sound-derived data) enters the engine.
//!
//! The core is input-agnostic. Each host builds adapters for the sources
//! it supports — file playback, microphone, stream, system/app audio
//! capture, MIDI clock, host spectrum feed — and every adapter produces
//! the same two frame types on one monotonic time domain.

use crate::types::Seconds;

/// One block of interleaved PCM samples from an audio source.
#[derive(Debug, Clone)]
pub struct PcmBlock {
    /// Media time of the first sample in this block.
    pub start: Seconds,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count (>= 1).
    pub channels: u16,
    /// Interleaved samples, normalized to -1.0..=1.0.
    pub samples: Vec<f32>,
}

impl PcmBlock {
    /// Duration of this block in seconds.
    pub fn duration(&self) -> Seconds {
        if self.sample_rate == 0 || self.channels == 0 {
            return 0.0;
        }
        let frames = self.samples.len() / usize::from(self.channels);
        f64::from(frames as u32) / f64::from(self.sample_rate)
    }
}

/// One frame of pre-analyzed energy data, for hosts that already compute
/// a spectrum (e.g. Flow's visualizer feed) or for MIDI-clock hosts that
/// supply tempo externally.
#[derive(Debug, Clone)]
pub struct EnergyFrame {
    /// Media time of this frame.
    pub at: Seconds,
    /// Low / mid / high band energies, 0.0..=1.0 each.
    pub bands: [f32; 3],
    /// Overall RMS level, 0.0..=1.0.
    pub rms: f32,
}

/// What an input adapter can feed the engine.
#[derive(Debug, Clone)]
pub enum InputFrame {
    /// Raw audio.
    Pcm(PcmBlock),
    /// Pre-analyzed energy (host feed).
    Energy(EnergyFrame),
    /// An external tempo claim (e.g. MIDI clock): BPM observed at a time.
    ExternalTempo {
        /// Media time the claim applies to.
        at: Seconds,
        /// Beats per minute claimed by the external source.
        bpm: f64,
    },
}

/// The adapter contract. Implementations must be non-blocking and hand
/// over bounded batches; the engine never waits on an adapter.
pub trait InputAdapter {
    /// Drain whatever frames are available right now (may be empty).
    fn poll(&mut self) -> Vec<InputFrame>;
}
