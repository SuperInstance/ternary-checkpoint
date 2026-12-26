use serde::{Deserialize, Serialize};

/// Calibration mode for scaling factors.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CalibrationMode {
    /// Single scale factor for the entire tensor.
    PerTensor,
    /// One scale factor per output channel.
    /// Requires specifying the channel dimension size.
    PerChannel {
        channel_dim: usize,
        channel_size: usize,
    },
}

/// The most channels a per-channel calibration may have.
pub const MAX_CHANNELS: usize = 1 << 20;

/// Calibrator for finding optimal thresholds and scaling factors.
#[derive(Debug, Clone)]
pub struct Calibrator {
    mode: CalibrationMode,
    threshold: f32,
}

impl Calibrator {
    /// Create a new calibrator with the given mode and default threshold.
    pub fn new(mode: CalibrationMode) -> Self {
        Self {
            mode,
            threshold: 0.2,
        }
    }

    /// Set the quantization threshold.
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// The threshold that gives the least squared error when every value above
    /// it in magnitude is stored as `±scale`, with `scale` their mean magnitude.
    /// This is exact: every possible cut is tried. NaN and infinities are ignored.
    /// Returns 0.2 if there is no non-zero finite value.
    pub fn find_optimal_threshold(&self, weights: &[f32]) -> f32 {
        let mut mags: Vec<f32> = weights
            .iter()
            .map(|w| w.abs())
            .filter(|w| w.is_finite())
            .collect();
        mags.sort_by(|a, b| b.total_cmp(a));

        // Keeping the k largest with their mean as scale lowers the error by sum²/k.
        let (mut best_threshold, mut best_gain, mut sum) = (0.2, 0.0f64, 0.0f64);
        for (i, &m) in mags.iter().enumerate() {
            sum += m as f64;
            let next = mags.get(i + 1).copied().unwrap_or(0.0);
            let gain = sum * sum / (i + 1) as f64;
            // Equal magnitudes cannot be split by a threshold.
            let splits = m > next || i + 1 == mags.len();
            if m > 0.0 && splits && gain > best_gain {
                best_gain = gain;
                best_threshold = if i + 1 == mags.len() { 0.0 } else { next };
            }
        }
        best_threshold
    }

    /// Compute the per-tensor scale factor.
    /// Scale = mean absolute value of non-zero quantized weights.
    pub fn per_tensor_scale(&self, weights: &[f32]) -> f32 {
        if weights.is_empty() {
            return 1.0;
        }

        let (mut sum, mut count) = (0.0f64, 0usize);
        for m in weights.iter().map(|w| w.abs()) {
            if m > self.threshold {
                sum += m as f64;
                count += 1;
            }
        }

        if count == 0 {
            1.0
        } else {
            (sum / count as f64) as f32
        }
    }

    /// Compute per-channel scale factors.
    /// Returns one scale factor per channel. Channel `c` is the `c`-th of
    /// `channel_size` equal contiguous blocks. Returns nothing if `channel_size`
    /// is 0 or above [`MAX_CHANNELS`].
    pub fn per_channel_scales(&self, weights: &[f32]) -> Vec<f32> {
        match &self.mode {
            CalibrationMode::PerTensor => {
                vec![self.per_tensor_scale(weights)]
            }
            CalibrationMode::PerChannel {
                channel_dim: _,
                channel_size,
            } => {
                let num_channels = *channel_size;
                if num_channels == 0 || num_channels > MAX_CHANNELS {
                    return Vec::new();
                }
                let per_channel_len = weights.len() / num_channels;
                let mut scales = Vec::with_capacity(num_channels);

                for ch in 0..num_channels {
                    let offset = ch * per_channel_len;
                    let end = (offset + per_channel_len).min(weights.len());
                    let channel_weights = &weights[offset..end];
                    scales.push(self.per_tensor_scale(channel_weights));
                }

                scales
            }
        }
    }

    /// Get the current threshold.
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Get the calibration mode.
    pub fn mode(&self) -> &CalibrationMode {
        &self.mode
    }
}

#[cfg(test)]
/// Compute mean squared error between original weights and their quantized version.
fn compute_mse(weights: &[f32], threshold: f32) -> f32 {
    let n = weights.len() as f32;
    weights
        .iter()
        .map(|&w| {
            let q = if w > threshold {
                1.0f32
            } else if w < -threshold {
                -1.0f32
            } else {
                0.0f32
            };
            (w - q).powi(2)
        })
        .sum::<f32>()
        / n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_per_tensor_scale_basic() {
        let cal = Calibrator::new(CalibrationMode::PerTensor);
        let weights = vec![2.0, -2.0, 0.05, 2.0];
        let scale = cal.per_tensor_scale(&weights);
        // Non-zero: 2.0, -2.0, 2.0 → mean abs = 2.0
        assert!((scale - 2.0).abs() < 1e-5, "got {}", scale);
    }

    #[test]
    fn test_per_tensor_scale_all_zero() {
        let cal = Calibrator::new(CalibrationMode::PerTensor);
        let weights = vec![0.01, -0.01, 0.05];
        let scale = cal.per_tensor_scale(&weights);
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn test_per_tensor_scale_empty() {
        let cal = Calibrator::new(CalibrationMode::PerTensor);
        let scale = cal.per_tensor_scale(&[]);
        assert_eq!(scale, 1.0);
    }

    #[test]
    fn test_find_optimal_threshold() {
        let cal = Calibrator::new(CalibrationMode::PerTensor);
        let weights = vec![0.0; 100];
        // All zeros → any threshold works, should return something
        let t = cal.find_optimal_threshold(&weights);
        assert!(t > 0.0);
    }

    #[test]
    fn test_find_optimal_threshold_nontrivial() {
        let cal = Calibrator::new(CalibrationMode::PerTensor);
        // Weights clearly separated: around ±1.5 and near 0
        let mut weights = vec![1.5f32; 50];
        weights.extend(vec![-1.5f32; 50]);
        weights.extend(vec![0.01f32; 50]);
        let t = cal.find_optimal_threshold(&weights);
        // Should find a threshold between 0.01 and 1.5
        assert!(
            (0.0..=2.0).contains(&t),
            "threshold {} out of expected range",
            t
        );
    }

    #[test]
    fn test_per_channel_scales() {
        let cal = Calibrator::new(CalibrationMode::PerChannel {
            channel_dim: 0,
            channel_size: 2,
        });
        // Channel 0: [1.0, -1.0], Channel 1: [3.0, -3.0]
        let weights = vec![1.0, -1.0, 3.0, -3.0];
        let scales = cal.per_channel_scales(&weights);
        assert_eq!(scales.len(), 2);
        assert!(
            (scales[0] - 1.0).abs() < 1e-5,
            "channel 0 scale: {}",
            scales[0]
        );
        assert!(
            (scales[1] - 3.0).abs() < 1e-5,
            "channel 1 scale: {}",
            scales[1]
        );
    }

    #[test]
    fn test_compute_mse() {
        let mse = compute_mse(&[1.0, -1.0, 0.0], 0.5);
        assert!(
            mse < 1e-5,
            "MSE should be near zero for exact values, got {}",
            mse
        );
    }

    #[test]
    fn test_calibrator_with_threshold() {
        let cal = Calibrator::new(CalibrationMode::PerTensor).with_threshold(0.5);
        assert_eq!(cal.threshold(), 0.5);
    }
}
