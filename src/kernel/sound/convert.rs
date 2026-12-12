//! Samples between the guest's formats and the console's signed 16-bit
//! little-endian stream ([`crate::console::AudioFormat`]).
//!
//! Playback keeps the device's rate (a frontend resamples if it must:
//! the VNC server converts to what its viewer asked for) and its channels
//! when there are one or two; more are folded into two, each front channel
//! with half of the mean of the rest. Capture fans the frontend's mono or
//! stereo out to the guest's channels (the first two; the rest silent).
//! Volume is a linear gain in percent.

use super::params::{
    FORMAT_FLOAT_LE, FORMAT_S8, FORMAT_S16_LE, FORMAT_S24_3LE, FORMAT_S24_LE, FORMAT_S32_LE,
    FORMAT_U8,
};

/// One sample of `format` at the start of `b`, as 16 bits.
#[must_use]
pub fn sample_to_s16(format: u32, b: &[u8]) -> i16 {
    match format {
        FORMAT_S8 => i16::from(b[0] as i8) << 8,
        FORMAT_U8 => (i16::from(b[0]) - 128) << 8,
        FORMAT_S16_LE => i16::from_le_bytes([b[0], b[1]]),
        FORMAT_S24_LE => ((i32::from_le_bytes([b[0], b[1], b[2], 0]) << 8) >> 16) as i16,
        FORMAT_S24_3LE => ((i32::from_le_bytes([0, b[0], b[1], b[2]])) >> 16) as i16,
        FORMAT_S32_LE => (i32::from_le_bytes([b[0], b[1], b[2], b[3]]) >> 16) as i16,
        FORMAT_FLOAT_LE => {
            let f = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if f.is_nan() {
                0
            } else {
                (f * 32768.0).round().clamp(-32768.0, 32767.0) as i16
            }
        }
        _ => 0,
    }
}

/// One 16-bit sample as `format`, into the start of `b`.
pub fn s16_to_sample(format: u32, v: i16, b: &mut [u8]) {
    match format {
        FORMAT_S8 => b[0] = (v >> 8) as u8,
        FORMAT_U8 => b[0] = ((v >> 8) + 128) as u8,
        FORMAT_S16_LE => b[..2].copy_from_slice(&v.to_le_bytes()),
        FORMAT_S24_LE => b[..4].copy_from_slice(&(i32::from(v) << 8).to_le_bytes()),
        FORMAT_S24_3LE => b[..3].copy_from_slice(&(i32::from(v) << 8).to_le_bytes()[..3]),
        FORMAT_S32_LE => b[..4].copy_from_slice(&(i32::from(v) << 16).to_le_bytes()),
        FORMAT_FLOAT_LE => b[..4].copy_from_slice(&(f32::from(v) / 32768.0).to_le_bytes()),
        _ => {}
    }
}

/// The silent sample of `format` (unsigned ones sit at mid-scale).
#[must_use]
pub const fn silence_byte(format: u32) -> u8 {
    if format == FORMAT_U8 { 0x80 } else { 0 }
}

/// The console's channels for a device stream of `channels`.
#[must_use]
pub const fn console_channels(channels: u32) -> u16 {
    if channels == 1 { 1 } else { 2 }
}

/// Fold one frame of `channels` 16-bit samples into the console's one or
/// two, with `gain` (percent, per side) applied.
pub fn fold(frame: &[i16], gain: [u32; 2], out: &mut Vec<u8>) {
    let scale = |v: i32, g: u32| -> i16 { (v * g as i32 / 100).clamp(-32768, 32767) as i16 };
    match frame.len() {
        1 => out.extend_from_slice(&scale(i32::from(frame[0]), gain[0]).to_le_bytes()),
        2 => {
            out.extend_from_slice(&scale(i32::from(frame[0]), gain[0]).to_le_bytes());
            out.extend_from_slice(&scale(i32::from(frame[1]), gain[1]).to_le_bytes());
        }
        n => {
            let rest: i32 = frame[2..].iter().map(|&s| i32::from(s)).sum::<i32>() / (n as i32 - 2);
            let l = (i32::from(frame[0]) + rest / 2).clamp(-32768, 32767);
            let r = (i32::from(frame[1]) + rest / 2).clamp(-32768, 32767);
            out.extend_from_slice(&scale(l, gain[0]).to_le_bytes());
            out.extend_from_slice(&scale(r, gain[1]).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_round_trip_16_bits() {
        for f in [
            FORMAT_S16_LE,
            FORMAT_S24_LE,
            FORMAT_S24_3LE,
            FORMAT_S32_LE,
            FORMAT_FLOAT_LE,
        ] {
            for v in [i16::MIN, -1234, -1, 0, 1, 777, i16::MAX] {
                let mut b = [0u8; 4];
                s16_to_sample(f, v, &mut b);
                assert_eq!(sample_to_s16(f, &b), v, "format {f}");
            }
        }
        for f in [FORMAT_S8, FORMAT_U8] {
            let mut b = [0u8; 1];
            s16_to_sample(f, 0x1200, &mut b);
            assert_eq!(sample_to_s16(f, &b), 0x1200);
        }
        assert_eq!(sample_to_s16(FORMAT_FLOAT_LE, &1.5f32.to_le_bytes()), 32767);
        assert_eq!(sample_to_s16(FORMAT_U8, &[0x80]), 0);
    }

    #[test]
    fn folding_keeps_stereo_and_mixes_the_rest() {
        let mut out = Vec::new();
        fold(&[100, -100], [100, 50], &mut out);
        assert_eq!(out, [100, 0, 0xce, 0xff]);
        out.clear();
        fold(&[0, 0, 400, 0, 0, 0], [100, 100], &mut out);
        assert_eq!(
            out,
            [50, 0, 50, 0],
            "the mean of the rest, halved, each side"
        );
    }
}
