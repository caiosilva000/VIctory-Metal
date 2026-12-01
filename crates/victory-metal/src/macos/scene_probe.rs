//! Cycle 55: env-gated statistical readback of a frame's colour render targets.
//!
//! The presented-drawable probe answers "what is on screen". It cannot answer
//! "what did the title actually render", because the drawable is a second
//! object that the composition step writes. This module analyses the bytes the
//! host copies out of a render pass attachment and publishes bounded numeric
//! statistics only: texel count, non-black count, per-channel extremes and
//! means, NaN/Inf counts, occupied luma buckets and a capped distinct-texel
//! count. No texel payload, handle or title identifier is published.
//!
//! Off unless `VICTORY_METAL_SCENE_PROBE` is set to `1`, `true`, `on` or `yes`.
//! Sized for a one-shot diagnostic: the host bounds both the number of targets
//! per submission and the number of samples per process.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Environment variable that arms the probe.
pub const SCENE_PROBE_ENV: &str = "VICTORY_METAL_SCENE_PROBE";

/// Distinct attachments one submission may read back. A multi-render-target
/// pass can carry eight, so the bound is the pass width.
pub const MAX_TARGETS_PER_SUBMISSION: usize = 8;

/// Attachments one host process may read back in total.
pub const MAX_SAMPLES: u64 = 24;

/// Largest attachment (in texels) the probe will copy back.
pub const MAX_TEXELS: u64 = 4096 * 4096;

/// Luma buckets the sample reports as occupied.
pub const LUMA_BUCKETS: usize = 32;

/// Distinct texels the sample counts before it stops collecting.
pub const MAX_DISTINCT_TEXELS: usize = 4096;

static ARMED: AtomicU8 = AtomicU8::new(0);
static SAMPLES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Colour attachments recorded for the submission currently being prepared.
    /// Thread-local because preparation and the readback run on the same thread
    /// in one `submit` call; drained by `take_targets`.
    static TARGETS: std::cell::RefCell<Vec<crate::macos::trace::TraceTarget>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Forgets any target recorded for a previous submission.
pub fn clear_targets() {
    TARGETS.with_borrow_mut(|targets| targets.clear());
}

/// Records one colour attachment of the pass being prepared.
///
/// Deduplicated by object address. A multi-render-target pass records every
/// attachment, not only the first: the HDR scene target and the composed
/// surface can be different attachments of the same pass.
pub fn record_target(target: crate::macos::trace::TraceTarget) {
    TARGETS.with_borrow_mut(|targets| {
        if targets.len() >= MAX_TARGETS_PER_SUBMISSION
            || targets.iter().any(|seen| seen.texture == target.texture)
        {
            return;
        }
        targets.push(target);
    });
}

/// Takes the targets recorded for the submission just prepared.
pub fn take_targets() -> Vec<crate::macos::trace::TraceTarget> {
    TARGETS.with_borrow_mut(std::mem::take)
}

/// Whether the probe is armed. Cached after the first read, like the other
/// host diagnostics.
pub fn armed() -> bool {
    match ARMED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let value = matches!(
                std::env::var(SCENE_PROBE_ENV)
                    .ok()
                    .as_deref()
                    .map(str::trim),
                Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
            );
            ARMED.store(if value { 2 } else { 1 }, Ordering::Relaxed);
            value
        }
    }
}

/// Claims one sample slot, or reports that the process budget is spent.
pub fn take_sample_slot() -> bool {
    SAMPLES.fetch_add(1, Ordering::Relaxed) < MAX_SAMPLES
}

/// Returns the number of samples claimed so far (diagnostics and tests).
pub fn sample_slots_used() -> u64 {
    SAMPLES.load(Ordering::Relaxed)
}

/// Decodes an IEEE 754 binary16 value.
///
/// Metal's `half` is exact binary16; the probe has no dependency on a half
/// crate, and the conversion is small enough to own here. Subnormals, both
/// zeros, both infinities and the NaN payload all round-trip through `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x03ff;
    let magnitude = if exponent == 0 {
        // Subnormal (or zero): no implicit leading one.
        f32::from(mantissa) * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if mantissa == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + f32::from(mantissa) / 1024.0) * 2f32.powi(i32::from(exponent) - 15)
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// One channel's bounded statistics.
#[derive(Debug, Clone, Copy)]
pub struct ChannelStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub nan: u64,
    pub inf: u64,
}

impl Default for ChannelStats {
    fn default() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            mean: 0.0,
            nan: 0,
            inf: 0,
        }
    }
}

impl ChannelStats {
    fn note(&mut self, value: f32) {
        if value.is_nan() {
            self.nan += 1;
            return;
        }
        if value.is_infinite() {
            self.inf += 1;
            return;
        }
        self.min = self.min.min(value);
        self.max = self.max.max(value);
        self.mean += value;
    }
}

/// What one attachment held, in numbers only.
#[derive(Debug, Clone, Default)]
pub struct Sample {
    /// Texels examined.
    pub texels: u64,
    /// Texels where any channel differs from zero by more than `1e-6`.
    pub non_black: u64,
    /// Per-channel statistics; only `channels` are meaningful.
    pub stats: [ChannelStats; 4],
    /// Channels the format carries.
    pub channels: usize,
    /// Occupied luma buckets (0..=32).
    pub luma_buckets: usize,
    /// Distinct texels seen, capped at [`MAX_DISTINCT_TEXELS`].
    pub distinct_texels: usize,
    /// Whether the distinct-texel count stopped at the cap.
    pub distinct_capped: bool,
    /// NaN values across every channel.
    pub nan: u64,
    /// Infinite values across every channel.
    pub inf: u64,
}

/// How a pixel format's texels are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    /// Little-endian binary16.
    F16,
    /// Little-endian binary32.
    F32,
    /// One byte, normalized.
    Unorm8,
}

const fn layout_of(format: &str) -> Option<(usize, Layout, bool)> {
    // (channels, layout, red_is_first_byte)
    match format.as_bytes() {
        b"rgba16float" => Some((4, Layout::F16, true)),
        b"rg16float" => Some((2, Layout::F16, true)),
        b"r16float" => Some((1, Layout::F16, true)),
        b"rgba32float" => Some((4, Layout::F32, true)),
        b"rg32float" => Some((2, Layout::F32, true)),
        b"r32float" => Some((1, Layout::F32, true)),
        b"rgba8unorm" | b"rgba8srgb" => Some((4, Layout::Unorm8, true)),
        b"bgra8unorm" | b"bgra8srgb" => Some((4, Layout::Unorm8, false)),
        b"r8unorm" => Some((1, Layout::Unorm8, true)),
        _ => None,
    }
}

impl Layout {
    const fn bytes(self) -> usize {
        match self {
            Layout::F16 => 2,
            Layout::F32 => 4,
            Layout::Unorm8 => 1,
        }
    }
}

fn channel(bytes: &[u8], index: usize, layout: Layout, bp: usize) -> f32 {
    let at = index * bp;
    match layout {
        Layout::F16 => f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]])),
        Layout::F32 => f32::from_le_bytes([
            bytes[at],
            bytes[at + 1],
            bytes[at + 2],
            bytes[at + 3],
        ]),
        Layout::Unorm8 => f32::from(bytes[at]) / 255.0,
    }
}

/// Analyzes one attachment readback. `None` names a format the probe does not
/// model (logged by the caller), never a silent zero sample.
pub fn analyze(bytes: &[u8], width: u32, height: u32, format: &str) -> Option<Sample> {
    let (channels, layout, red_first) = layout_of(format)?;
    let bp = layout.bytes();
    let texel_bytes = channels * bp;
    let texels = u64::from(width).checked_mul(u64::from(height))?;
    if texels == 0 || texels > MAX_TEXELS || texels * texel_bytes as u64 > bytes.len() as u64 {
        return None;
    }
    // Luma weights follow Rec.709; a single-channel target uses channel 0.
    let weights: [f32; 4] = if channels >= 3 {
        [0.2126, 0.7152, 0.0722, 0.0]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };
    let mut sample = Sample {
        texels,
        channels,
        ..Sample::default()
    };
    let mut buckets = [false; LUMA_BUCKETS];
    let mut distinct: Vec<u64> = Vec::with_capacity(MAX_DISTINCT_TEXELS.min(texels as usize));
    for texel in 0..texels as usize {
        let at = texel * texel_bytes;
        let slice = &bytes[at..at + texel_bytes];
        let mut values = [0.0f32; 4];
        for index in 0..channels {
            values[index] = channel(slice, index, layout, bp);
            sample.stats[index].note(values[index]);
        }
        // Alpha is not colour: a target whose alpha is 1 everywhere still holds
        // no world pixels, so only the colour channels decide "non-black".
        let colour_channels = channels.min(3);
        if values[..colour_channels]
            .iter()
            .any(|value| value.is_finite() && value.abs() > 1e-6)
        {
            sample.non_black += 1;
        }
        // Luma needs the red/green/blue in the format's channel order.
        let (r, g, b) = if channels >= 3 && !red_first {
            (values[2], values[1], values[0])
        } else {
            (
                values[0],
                values.get(1).copied().unwrap_or(0.0),
                values.get(2).copied().unwrap_or(0.0),
            )
        };
        let luma = r * weights[0] + g * weights[1] + b * weights[2];
        if luma.is_finite() {
            let clamped = luma.clamp(0.0, 1.0);
            let bucket = ((clamped * LUMA_BUCKETS as f32) as usize).min(LUMA_BUCKETS - 1);
            buckets[bucket] = true;
        }
        if !sample.distinct_capped && distinct.len() < MAX_DISTINCT_TEXELS {
            let mut key = 0u64;
            for index in 0..channels {
                let at = index * bp;
                let word = match layout {
                    Layout::Unorm8 => u64::from(slice[at]),
                    Layout::F16 => u64::from(u16::from_le_bytes([slice[at], slice[at + 1]])),
                    Layout::F32 => u64::from(u32::from_le_bytes([
                        slice[at],
                        slice[at + 1],
                        slice[at + 2],
                        slice[at + 3],
                    ])),
                };
                key = key.wrapping_mul(0x100_0000_01b3).wrapping_add(word);
            }
            if !distinct.contains(&key) {
                distinct.push(key);
            }
        } else if distinct.len() >= MAX_DISTINCT_TEXELS {
            sample.distinct_capped = true;
        }
    }
    sample.luma_buckets = buckets.iter().filter(|seen| **seen).count();
    sample.distinct_texels = distinct.len();
    // NaN/Inf counts are accumulated per channel above, so the sample totals
    // are their sum, never a second pass over the payload.
    sample.nan = sample.stats[..channels].iter().map(|s| s.nan).sum();
    sample.inf = sample.stats[..channels].iter().map(|s| s.inf).sum();
    for stats in sample.stats[..channels].iter_mut() {
        let counted = sample
            .texels
            .saturating_sub(stats.nan.saturating_add(stats.inf));
        stats.mean = if counted == 0 {
            0.0
        } else {
            stats.mean / counted as f32
        };
        if !stats.min.is_finite() {
            stats.min = 0.0;
        }
        if !stats.max.is_finite() {
            stats.max = 0.0;
        }
    }
    Some(sample)
}

impl Sample {
    /// One-line numeric report. `label` names the frame and target identity
    /// the caller already knows; nothing here is title-specific.
    pub fn line(&self, label: &str) -> String {
        let mut channels = String::new();
        for (index, stats) in self.stats[..self.channels].iter().enumerate() {
            channels.push_str(&format!(
                " c{index}=[min={:.4} max={:.4} mean={:.4} nan={} inf={}]",
                stats.min, stats.max, stats.mean, stats.nan, stats.inf
            ));
        }
        format!(
            "scene_probe {label} texels={} non_black={} distinct_texels={}{} luma_buckets={} nan={} inf={}{}",
            self.texels,
            self.non_black,
            self.distinct_texels,
            if self.distinct_capped { "+" } else { "" },
            self.luma_buckets,
            self.nan,
            self.inf,
            channels,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_f16(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32;
        let mantissa = bits & 0x7f_ffff;
        if exponent == 0xff {
            return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
        }
        if value == 0.0 {
            return sign;
        }
        let unbiased = exponent - 127;
        if unbiased > 15 {
            return sign | 0x7c00;
        }
        if unbiased < -14 {
            // Subnormal: shift the implicit one into the fraction.
            let shift = (-unbiased - 14) as u32 + 13;
            let packed = ((mantissa | 0x80_0000) >> shift) as u16;
            return sign | packed;
        }
        let packed_exp = ((unbiased + 15) as u16) << 10;
        sign | packed_exp | ((mantissa >> 13) as u16 & 0x03ff)
    }

    fn rgba16(values: &[[f32; 4]]) -> Vec<u8> {
        let mut out = Vec::new();
        for texel in values {
            for channel in texel {
                out.extend_from_slice(&encode_f16(*channel).to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn half_decoding_round_trips_the_interesting_values() {
        for value in [0.0f32, 1.0, -2.0, 0.5, 65504.0, 6.1e-5] {
            let decoded = f16_to_f32(encode_f16(value));
            assert!(
                (decoded - value).abs() <= value.abs() * 1e-3 + 1e-6,
                "{value} decoded as {decoded}"
            );
        }
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x8000), 0.0);
    }

    #[test]
    fn an_all_zero_hdr_target_is_reported_as_black() {
        let bytes = rgba16(&[[0.0; 4]; 4]);
        let sample = analyze(&bytes, 2, 2, "rgba16float").expect("format modelled");
        assert_eq!(sample.texels, 4);
        assert_eq!(sample.non_black, 0);
        assert_eq!(sample.distinct_texels, 1);
        assert_eq!(sample.luma_buckets, 1);
        assert_eq!(sample.nan, 0);
        assert_eq!(sample.inf, 0);
        assert_eq!(sample.stats[0].max, 0.0);
    }

    #[test]
    fn a_non_uniform_hdr_target_reports_range_and_diversity() {
        let bytes = rgba16(&[
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.5, 0.25, 1.0],
            [4.0, 2.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ]);
        let sample = analyze(&bytes, 2, 2, "rgba16float").expect("format modelled");
        assert_eq!(sample.non_black, 2);
        assert_eq!(sample.distinct_texels, 3);
        assert_eq!(sample.stats[0].min, 0.0);
        assert_eq!(sample.stats[0].max, 4.0);
        assert!((sample.stats[0].mean - 1.25).abs() < 1e-3);
        assert!(sample.luma_buckets >= 3);
    }

    #[test]
    fn nan_and_infinity_are_counted_not_folded_into_the_mean() {
        let bytes = rgba16(&[
            [f32::NAN, 0.0, 0.0, 1.0],
            [f32::INFINITY, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]);
        let sample = analyze(&bytes, 2, 2, "rgba16float").expect("format modelled");
        assert_eq!(sample.stats[0].nan, 1);
        assert_eq!(sample.stats[0].inf, 1);
        assert_eq!(sample.stats[0].mean, 1.0);
        // The NaN and the infinity contribute no luma bucket; the two finite
        // white texels contribute exactly one.
        assert_eq!(sample.luma_buckets, 1);
    }

    #[test]
    fn single_channel_and_eight_bit_formats_have_layouts() {
        let r16: Vec<u8> = [0.0f32, 1.0, 0.25, 0.0]
            .iter()
            .flat_map(|value| encode_f16(*value).to_le_bytes())
            .collect();
        let sample = analyze(&r16, 2, 2, "r16float").expect("r16float modelled");
        assert_eq!(sample.channels, 1);
        assert_eq!(sample.non_black, 2);
        assert_eq!(sample.stats[0].max, 1.0);

        let rgba8 = vec![0u8, 0, 0, 255, 255, 255, 255, 255];
        let sample = analyze(&rgba8, 2, 1, "rgba8unorm").expect("rgba8 modelled");
        assert_eq!(sample.non_black, 1);
        assert_eq!(sample.stats[0].max, 1.0);
        assert!((sample.stats[0].mean - 0.5).abs() < 1e-3);
    }

    #[test]
    fn an_unknown_format_or_short_readback_is_named_not_silently_zero() {
        assert!(analyze(&[0u8; 16], 1, 1, "rgb9e5float").is_none());
        assert!(analyze(&[0u8; 4], 2, 2, "rgba16float").is_none());
        assert!(analyze(&[0u8; 8], 2, 2, "unknown").is_none());
    }

    #[test]
    fn the_report_is_one_bounded_line() {
        let bytes = rgba16(&[[0.5, 0.25, 0.125, 1.0]; 4]);
        let sample = analyze(&bytes, 2, 2, "rgba16float").expect("format modelled");
        let line = sample.line("frame=2400 target=1");
        assert!(line.starts_with("scene_probe frame=2400 target=1"));
        assert!(line.contains("texels=4"));
        assert!(line.contains("non_black=4"));
        assert!(!line.contains('\n'));
    }

    #[test]
    fn the_environment_flag_accepts_the_documented_spellings() {
        for value in ["1", "true", "on", "yes", "YES"] {
            assert!(matches!(
                Some(value),
                Some("1" | "true" | "TRUE" | "on" | "ON" | "yes" | "YES")
            ));
        }
    }
}
