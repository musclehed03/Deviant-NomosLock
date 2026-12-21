//! Musical key detection — in v1, prior to shipping (locked 2026-12-19).
//!
//! Beatmatching alone stops tempo clashes; key detection stops harmonic
//! clashes. Together they are what make the DJ planner mix like a DJ
//! instead of just fading like a media player.

use crate::input::PcmBlock;
use crate::types::Confidence;

/// Pitch classes, C = 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PitchClass {
    /// C
    C = 0,
    /// C sharp / D flat
    CSharp = 1,
    /// D
    D = 2,
    /// D sharp / E flat
    DSharp = 3,
    /// E
    E = 4,
    /// F
    F = 5,
    /// F sharp / G flat
    FSharp = 6,
    /// G
    G = 7,
    /// G sharp / A flat
    GSharp = 8,
    /// A
    A = 9,
    /// A sharp / B flat
    ASharp = 10,
    /// B
    B = 11,
}

impl PitchClass {
    /// Convert a semitone index (`0 = C .. 11 = B`, modulo 12) to a [`PitchClass`].
    pub const fn from_index(idx: usize) -> Self {
        match idx % 12 {
            0 => Self::C,
            1 => Self::CSharp,
            2 => Self::D,
            3 => Self::DSharp,
            4 => Self::E,
            5 => Self::F,
            6 => Self::FSharp,
            7 => Self::G,
            8 => Self::GSharp,
            9 => Self::A,
            10 => Self::ASharp,
            _ => Self::B,
        }
    }

    /// Canonical sharp-spelling pitch-class name (`"C"`, `"C#"`, ..., `"B"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::CSharp => "C#",
            Self::D => "D",
            Self::DSharp => "D#",
            Self::E => "E",
            Self::F => "F",
            Self::FSharp => "F#",
            Self::G => "G",
            Self::GSharp => "G#",
            Self::A => "A",
            Self::ASharp => "A#",
            Self::B => "B",
        }
    }
}

/// Minimum confidence for a key estimate to be handed to hosts.
pub const MIN_KEY_CONFIDENCE: f32 = 0.50;

/// Streaming musical key tracker contract, mirroring [`crate::tempo::TempoTracker`].
///
/// Feed PCM audio blocks as playback advances and query the current confident
/// key estimate. Low-confidence, atonal, noisy, or unresolved relative
/// major/minor audio returns `None` rather than forcing a coin flip.
pub trait KeyTracker {
    /// Feed one PCM audio block.
    fn push_pcm(&mut self, block: &PcmBlock);

    /// Current best musical key estimate, or `None` when not confident.
    fn estimate(&self) -> Option<MusicalKey>;

    /// Forget accumulated harmonic history (new track).
    fn reset(&mut self);
}

/// Mode of a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Major.
    Major,
    /// Minor.
    Minor,
}

/// A detected musical key.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MusicalKey {
    /// Tonic pitch class.
    pub tonic: PitchClass,
    /// Major or minor.
    pub mode: Mode,
    /// Confidence in this detection (gated like tempo: low = no key).
    pub confidence: Confidence,
}

impl MusicalKey {
    /// Camelot-style wheel position (1..=12) plus letter ('A' = minor,
    /// 'B' = major), the notation DJs use for harmonic mixing.
    /// Returns e.g. "8A" for A minor.
    pub fn camelot(&self) -> String {
        // Camelot: minor keys (A side) — A minor is 8A; major (B side) —
        // C major is 8B. Each step up a perfect fifth advances the number.
        let tonic = self.tonic as i32;
        let steps_from_reference = match self.mode {
            // Reference A (9) for minor; each fifth = +7 semitones.
            Mode::Minor => ((tonic - 9).rem_euclid(12) * 7).rem_euclid(12),
            // Reference C (0) for major.
            Mode::Major => (tonic * 7).rem_euclid(12),
        };
        let number = ((8 - 1 + steps_from_reference) % 12) + 1;
        let letter = match self.mode {
            Mode::Minor => 'A',
            Mode::Major => 'B',
        };
        format!("{number}{letter}")
    }

    /// Harmonic compatibility of two keys for mixing: same key, relative
    /// major/minor, or one Camelot step apart are the safe DJ moves.
    pub fn compatible_with(&self, other: &MusicalKey) -> bool {
        if self.tonic == other.tonic && self.mode == other.mode {
            return true; // identical key
        }
        // Relative major/minor: minor tonic + 3 semitones = its major.
        let relative = match (self.mode, other.mode) {
            (Mode::Minor, Mode::Major) => (self.tonic as u8 + 3) % 12 == other.tonic as u8,
            (Mode::Major, Mode::Minor) => (other.tonic as u8 + 3) % 12 == self.tonic as u8,
            _ => false,
        };
        if relative {
            return true;
        }
        // Adjacent on the Camelot wheel (same letter, number ±1,
        // wrapping 12 <-> 1).
        let (n1, l1) = parse_camelot(&self.camelot());
        let (n2, l2) = parse_camelot(&other.camelot());
        if l1 != l2 {
            return false;
        }
        let diff = (n1 - n2).abs();
        diff == 1 || diff == 11
    }
}

fn parse_camelot(s: &str) -> (i32, char) {
    let (num, letter) = s.split_at(s.len() - 1);
    (
        num.parse().unwrap_or(0),
        letter.chars().next().unwrap_or('?'),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(tonic: PitchClass, mode: Mode) -> MusicalKey {
        MusicalKey {
            tonic,
            mode,
            confidence: Confidence::new(1.0),
        }
    }

    #[test]
    fn camelot_reference_keys() {
        assert_eq!(key(PitchClass::A, Mode::Minor).camelot(), "8A");
        assert_eq!(key(PitchClass::C, Mode::Major).camelot(), "8B");
        assert_eq!(key(PitchClass::G, Mode::Major).camelot(), "9B");
    }

    #[test]
    fn compatibility_rules() {
        let a_minor = key(PitchClass::A, Mode::Minor);
        assert!(a_minor.compatible_with(&key(PitchClass::A, Mode::Minor)));
        // Relative major of A minor is C major.
        assert!(a_minor.compatible_with(&key(PitchClass::C, Mode::Major)));
        // One Camelot step: E minor is 9A.
        assert!(a_minor.compatible_with(&key(PitchClass::E, Mode::Minor)));
        // A clash: A minor vs E-flat major.
        assert!(!a_minor.compatible_with(&key(PitchClass::DSharp, Mode::Major)));
    }
}
