use super::Reduction;
use alloc::vec::Vec;
use burn::config::Config;
use burn::module::{Content, DisplaySettings, Module, ModuleDisplay};
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData, activation::relu};
use burn_core as burn;

/// Configuration to create a [Pinball loss](PinballLoss) using the [init function](PinballLossConfig::init).
///
/// Pinball (quantile) loss estimates conditional quantiles of a target distribution by applying
/// asymmetric linear penalties to under-prediction and over-prediction.
///
/// # Example
///
/// ```ignore
/// use burn_nn::loss::{PinballLossConfig, Reduction};
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::default();
/// let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
///
/// // Multi-quantile forecasts `[batch_size, num_quantiles]` against `[batch_size, 1]` targets.
/// let predictions: Tensor<2> = Tensor::from_floats([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], &device);
/// let targets: Tensor<1> = Tensor::from_floats([2.5, 4.5], &device);
/// let value = loss.forward(predictions, targets.unsqueeze_dim::<2>(1), Reduction::Mean);
/// ```
#[derive(Config, Debug)]
pub struct PinballLossConfig {
    /// Quantile levels in `[0.0, 1.0]`. Must be non-empty.
    ///
    /// Pass a single-element collection (e.g. `[0.9]`) for single-quantile regression or
    /// multiple levels (e.g. `[0.1, 0.5, 0.9]`) for multi-quantile forecasting.
    #[config(into)]
    pub quantiles: Vec<f32>,
}

impl PinballLossConfig {
    /// Initializes a [Pinball loss](PinballLoss) module on the given compute device.
    ///
    /// Quantile levels are stored in `f32` precision on `device` so low-precision default devices
    /// (such as `f16` or `bf16`) do not round tail quantiles away from `0.0` or `1.0`.
    ///
    /// # Panics
    ///
    /// Panics if `quantiles` is empty or if any quantile is outside `[0.0, 1.0]` (including `NaN`
    /// and infinities).
    pub fn init(&self, device: &Device) -> PinballLoss {
        self.assertions();
        let quantiles = Tensor::<1>::from_data(
            TensorData::new(self.quantiles.clone(), [self.quantiles.len()]),
            (device, DType::F32),
        );
        PinballLoss { quantiles }
    }

    fn assertions(&self) {
        assert!(!self.quantiles.is_empty(), "Quantiles must not be empty.");
        for &q in &self.quantiles {
            assert!(
                (0.0..=1.0).contains(&q),
                "Each quantile must be in the interval [0.0, 1.0]. Got {q}"
            );
        }
    }
}

/// Computes the Pinball (quantile) loss between predictions and targets.
///
/// Should be created using [PinballLossConfig].
///
/// # Mathematical Definition
///
/// For a quantile level `q ∈ [0, 1]`, target `y`, prediction `ŷ`, and residual `e = y - ŷ`:
///
/// `L_q(y, ŷ) = q · relu(e) + (1 - q) · relu(-e)`
///
/// For finite residuals, this equals `max(q · e, (q - 1) · e)`, with special cases:
/// - `q = 0.5`: `0.5 · |y - ŷ|` (half of L1 loss)
/// - `q = 0.0`: `relu(ŷ - y)` (penalizes only over-prediction)
/// - `q = 1.0`: `relu(y - ŷ)` (penalizes only under-prediction)
///
/// # Device and Precision
///
/// The criterion should live on the same compute device as `predictions` and `targets` (use
/// `Module::to_device` to move it). Half-precision inputs (`f16`, `bf16`, `flex32`) are widened to
/// `f32` during residual, weighting, and reduction arithmetic to preserve tail quantile signals and
/// prevent reduction overflow, then cast back to the input floating-point dtype.
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct PinballLoss {
    quantiles: Tensor<1>,
}

impl ModuleDisplay for PinballLoss {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content.add("quantiles", &self.quantiles).optional()
    }
}

impl PinballLoss {
    /// Compute the pinball loss element-wise for predictions and targets, then reduce to a single
    /// scalar tensor.
    ///
    /// - `Reduction::Mean` / `Reduction::Auto`: averages over **all** elements (both observations
    ///   and quantiles).
    /// - `Reduction::Sum`: raw sum over all elements (no division by the number of quantiles).
    ///
    /// # Shapes
    ///
    /// - Single quantile (`Q == 1`):
    ///   - `predictions`: `[...dims]`
    ///   - `targets`: `[...dims]` (must match `predictions` exactly)
    ///   - output: `[1]`
    /// - Multiple quantiles (`Q > 1`):
    ///   - `predictions`: `[...leading_dims, Q]` (rank-1 `[Q]` represents a single observation)
    ///   - `targets`: `[...leading_dims, 1]` or `[...leading_dims, Q]`
    ///   - output: `[1]`
    ///
    /// # Panics
    ///
    /// Panics if shapes do not satisfy the contract above, if input floating-point dtypes differ,
    /// or if `reduction` is unsupported (such as `Reduction::BatchMean`).
    pub fn forward<const D: usize>(
        &self,
        predictions: Tensor<D>,
        targets: Tensor<D>,
        reduction: Reduction,
    ) -> Tensor<1> {
        let (loss, orig_dtype) = self.compute_loss(predictions, targets);
        let reduced = match reduction {
            Reduction::Mean | Reduction::Auto => loss.mean(),
            Reduction::Sum => loss.sum(),
            other => panic!("{other:?} reduction is not supported"),
        };

        if reduced.dtype() != orig_dtype {
            reduced.cast(orig_dtype)
        } else {
            reduced
        }
    }

    /// Compute the unreduced element-wise pinball loss for predictions and targets.
    ///
    /// # Shapes
    ///
    /// - Single quantile (`Q == 1`):
    ///   - `predictions`: `[...dims]`
    ///   - `targets`: `[...dims]` (must match `predictions` exactly)
    ///   - output: `[...dims]`
    /// - Multiple quantiles (`Q > 1`):
    ///   - `predictions`: `[...leading_dims, Q]` (rank-1 `[Q]` represents a single observation)
    ///   - `targets`: `[...leading_dims, 1]` or `[...leading_dims, Q]`
    ///   - output: `[...leading_dims, Q]`
    ///
    /// # Panics
    ///
    /// Panics if shapes do not satisfy the contract above or if input floating-point dtypes differ.
    pub fn forward_no_reduction<const D: usize>(
        &self,
        predictions: Tensor<D>,
        targets: Tensor<D>,
    ) -> Tensor<D> {
        let (loss, orig_dtype) = self.compute_loss(predictions, targets);
        if loss.dtype() != orig_dtype {
            loss.cast(orig_dtype)
        } else {
            loss
        }
    }

    fn compute_loss<const D: usize>(
        &self,
        predictions: Tensor<D>,
        targets: Tensor<D>,
    ) -> (Tensor<D>, DType) {
        let predictions = if matches!(predictions.dtype(), DType::QFloat(_)) {
            predictions.dequantize()
        } else {
            predictions
        };
        let targets = if matches!(targets.dtype(), DType::QFloat(_)) {
            targets.dequantize()
        } else {
            targets
        };

        let pred_dtype = predictions.dtype();
        let target_dtype = targets.dtype();
        assert_eq!(
            pred_dtype, target_dtype,
            "Predictions dtype ({pred_dtype:?}) must match targets dtype ({target_dtype:?})."
        );

        let num_quantiles = self.quantiles.dims()[0];
        let pred_dims = predictions.dims();
        let target_dims = targets.dims();

        if num_quantiles == 1 {
            assert_eq!(
                pred_dims, target_dims,
                "Predictions shape ({pred_dims:?}) must match targets shape ({target_dims:?}) for single-quantile pinball loss."
            );
        } else {
            assert_eq!(
                pred_dims[D - 1],
                num_quantiles,
                "Predictions last dimension ({}) must match the number of quantiles ({num_quantiles}); got predictions shape {pred_dims:?}.",
                pred_dims[D - 1]
            );
            assert_eq!(
                pred_dims[..D - 1],
                target_dims[..D - 1],
                "Leading dimensions of predictions ({pred_dims:?}) and targets ({target_dims:?}) must match."
            );
            assert!(
                target_dims[D - 1] == 1 || target_dims[D - 1] == num_quantiles,
                "Targets last dimension ({}) must be 1 or match the number of quantiles ({num_quantiles}); got targets shape {target_dims:?}.",
                target_dims[D - 1]
            );
        }

        let widen = matches!(pred_dtype, DType::F16 | DType::BF16 | DType::Flex32);
        let (predictions, targets, work_dtype) = if widen {
            (
                predictions.cast(FloatDType::F32),
                targets.cast(FloatDType::F32),
                DType::F32,
            )
        } else {
            (predictions, targets, pred_dtype)
        };

        let residuals = targets - predictions;
        // Strip any autodiff wrapper from the constant quantiles so it combines cleanly with
        // tracked predictions regardless of the caller's autodiff checkpointing strategy.
        let q = self
            .quantiles
            .clone()
            .without_autodiff()
            .cast(work_dtype)
            .unsqueeze::<D>();
        let one_minus_q = q.clone().neg().add_scalar(1.0);
        let loss = relu(residuals.clone()).mul(q) + relu(residuals.neg()).mul(one_minus_q);

        (loss, pred_dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loss::LpLossConfig;
    use burn::tensor::{TensorData, Tolerance};
    type FT = f32;

    #[test]
    fn test_pinball_loss_single_quantile() {
        let device = Default::default();
        let predictions = Tensor::<1>::from_data(TensorData::from([8.0, 10.0, 12.0]), &device);
        let targets = Tensor::<1>::from_data(TensorData::from([10.0, 10.0, 10.0]), &device);

        let loss = PinballLossConfig::new([0.9]).init(&device);

        let unreduced = loss.forward_no_reduction(predictions.clone(), targets.clone());
        let mean = loss.forward(predictions.clone(), targets.clone(), Reduction::Mean);
        let auto = loss.forward(predictions.clone(), targets.clone(), Reduction::Auto);
        let sum = loss.forward(predictions, targets, Reduction::Sum);

        unreduced
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([1.8, 0.0, 0.2]), Tolerance::default());
        mean.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([2.0 / 3.0]), Tolerance::default());
        auto.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([2.0 / 3.0]), Tolerance::default());
        sum.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([2.0]), Tolerance::default());
    }

    #[test]
    fn test_pinball_loss_multi_quantile_broadcast() {
        let device = Default::default();
        // Predictions shape [2, 3], quantiles [0.1, 0.5, 0.9]
        // Row 0: target = 10, preds = [8, 10, 12] -> residuals [2, 0, -2]
        //   losses = [0.1*2, 0.5*0, 0.1*2] = [0.2, 0.0, 0.2]
        // Row 1: target = 4, preds = [6, 2, 1] -> residuals [-2, 2, 3]
        //   losses = [0.9*2, 0.5*2, 0.9*3] = [1.8, 1.0, 2.7]
        // Sum = 5.9, Mean = 5.9 / 6
        let predictions = Tensor::<2>::from_data(
            TensorData::from([[8.0, 10.0, 12.0], [6.0, 2.0, 1.0]]),
            &device,
        );
        let targets_col = Tensor::<2>::from_data(TensorData::from([[10.0], [4.0]]), &device);
        let targets_full = Tensor::<2>::from_data(
            TensorData::from([[10.0, 10.0, 10.0], [4.0, 4.0, 4.0]]),
            &device,
        );

        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
        let expected_unreduced = TensorData::from([[0.2, 0.0, 0.2], [1.8, 1.0, 2.7]]);

        loss.forward_no_reduction(predictions.clone(), targets_col.clone())
            .into_data()
            .assert_approx_eq::<FT>(&expected_unreduced, Tolerance::default());
        loss.forward_no_reduction(predictions.clone(), targets_full)
            .into_data()
            .assert_approx_eq::<FT>(&expected_unreduced, Tolerance::default());

        loss.forward(predictions.clone(), targets_col.clone(), Reduction::Sum)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([5.9]), Tolerance::default());
        loss.forward(predictions, targets_col, Reduction::Mean)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([5.9 / 6.0]), Tolerance::default());
    }

    #[test]
    fn test_pinball_loss_rank_one_multi_quantile() {
        let device = Default::default();
        let predictions = Tensor::<1>::from_data(TensorData::from([8.0, 10.0, 12.0]), &device);
        let targets = Tensor::<1>::from_data(TensorData::from([10.0]), &device);

        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
        loss.forward_no_reduction(predictions, targets)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.2, 0.0, 0.2]), Tolerance::default());
    }

    #[test]
    fn test_pinball_loss_median_matches_half_l1() {
        let device = Default::default();
        let predictions = Tensor::<2>::from_data(
            TensorData::from([[-3.5, 0.0, 2.25], [1.0, -1.0, 4.0]]),
            &device,
        );
        let targets = Tensor::<2>::from_data(
            TensorData::from([[1.5, 0.0, -0.75], [1.0, 2.5, 1.0]]),
            &device,
        );

        let pinball = PinballLossConfig::new([0.5]).init(&device);
        let l1 = LpLossConfig::l1();

        let actual = pinball.forward_no_reduction(predictions.clone(), targets.clone());
        let expected = l1
            .forward_no_reduction(predictions, targets)
            .mul_scalar(0.5);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn test_pinball_loss_boundary_quantiles() {
        let device = Default::default();
        let predictions = Tensor::<1>::from_data(TensorData::from([8.0, 10.0, 12.0]), &device);
        let targets = Tensor::<1>::from_data(TensorData::from([10.0, 10.0, 10.0]), &device);

        // q = 0.0 penalizes only over-prediction: relu(pred - target)
        let loss_zero = PinballLossConfig::new([0.0]).init(&device);
        loss_zero
            .forward_no_reduction(predictions.clone(), targets.clone())
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.0, 0.0, 2.0]), Tolerance::default());

        // q = 1.0 penalizes only under-prediction: relu(target - pred)
        let loss_one = PinballLossConfig::new([1.0]).init(&device);
        loss_one
            .forward_no_reduction(predictions, targets)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([2.0, 0.0, 0.0]), Tolerance::default());
    }

    #[test]
    fn test_pinball_loss_empty_batch() {
        let device = Default::default();
        let predictions = Tensor::<2>::empty([0, 3], &device);
        let targets = Tensor::<2>::empty([0, 1], &device);

        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);

        let unreduced = loss.forward_no_reduction(predictions.clone(), targets.clone());
        assert_eq!(unreduced.dims(), [0, 3]);

        let sum = loss.forward(predictions.clone(), targets.clone(), Reduction::Sum);
        sum.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.0]), Tolerance::default());

        let mean = loss.forward(predictions, targets, Reduction::Mean);
        let mean_vals = mean.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(mean_vals.len(), 1);
        assert!(mean_vals[0].is_nan());
    }

    #[test]
    fn test_pinball_loss_f64_dtype() {
        let device = Device::default();
        if !device.supports_dtype(DType::F64) {
            return;
        }
        let predictions =
            Tensor::<1>::from_data(TensorData::from([8.0_f64, 12.0_f64]), (&device, DType::F64));
        let targets = Tensor::<1>::from_data(
            TensorData::from([10.0_f64, 10.0_f64]),
            (&device, DType::F64),
        );

        let loss = PinballLossConfig::new([0.9]).init(&device);
        let unreduced = loss.forward_no_reduction(predictions.clone(), targets.clone());
        let reduced = loss.forward(predictions, targets, Reduction::Mean);

        assert_eq!(unreduced.dtype(), DType::F64);
        assert_eq!(reduced.dtype(), DType::F64);
        unreduced.into_data().assert_approx_eq::<f64>(
            &TensorData::from([1.8_f64, 0.2_f64]),
            Tolerance::rel_abs(1e-6, 1e-6),
        );
        reduced
            .into_data()
            .assert_approx_eq::<f64>(&TensorData::from([1.0_f64]), Tolerance::rel_abs(1e-6, 1e-6));
    }

    #[test]
    fn test_pinball_loss_f16_preserves_tail_quantile_and_large_residuals() {
        let device = Device::default();
        if !device.supports_dtype(DType::F16) {
            return;
        }
        let predictions =
            Tensor::<1>::from_data(TensorData::from([1.0_f32]), (&device, DType::F16));
        let targets = Tensor::<1>::from_data(TensorData::from([0.0_f32]), (&device, DType::F16));

        // 0.9999 rounds to 1.0 in f16; storing quantiles in f32 and computing in f32 keeps
        // (1 - q) = 1e-4 nonzero.
        let loss = PinballLossConfig::new([0.9999]).init(&device);
        assert_eq!(loss.quantiles.dtype(), DType::F32);
        let unreduced = loss.forward_no_reduction(predictions.clone(), targets.clone());
        let reduced = loss.forward(predictions, targets, Reduction::Mean);

        assert_eq!(unreduced.dtype(), DType::F16);
        assert_eq!(reduced.dtype(), DType::F16);

        let val = unreduced
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            val > 5e-5 && val < 2e-4,
            "Expected ~1e-4 tail loss, got {val}"
        );

        // Residual 40_000 - (-40_000) = 80_000 overflows f16 (> 65_504), but the median loss
        // 0.5 * 80_000 = 40_000 is representable in f16 when widened before subtraction.
        let big_pred =
            Tensor::<1>::from_data(TensorData::from([-40_000.0_f32]), (&device, DType::F16));
        let big_target =
            Tensor::<1>::from_data(TensorData::from([40_000.0_f32]), (&device, DType::F16));
        let median = PinballLossConfig::new([0.5]).init(&device);
        let big_unreduced = median.forward_no_reduction(big_pred.clone(), big_target.clone());
        let big_mean = median.forward(big_pred, big_target, Reduction::Mean);

        assert_eq!(big_unreduced.dtype(), DType::F16);
        assert_eq!(big_mean.dtype(), DType::F16);
        big_unreduced
            .cast(FloatDType::F32)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([40_000.0]), Tolerance::rel_abs(1e-2, 1.0));
        big_mean
            .cast(FloatDType::F32)
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([40_000.0]), Tolerance::rel_abs(1e-2, 1.0));
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_pinball_ad_loss() {
        let device = Device::default().autodiff();
        // Sum reduction gives raw element-wise slopes:
        // under-prediction -> -q, exact -> 0, over-prediction -> 1 - q
        let predictions =
            Tensor::<2>::from_data(TensorData::from([[8.0, 10.0, 12.0]]), &device).require_grad();
        let targets = Tensor::<2>::from_data(TensorData::from([[10.0]]), &device);

        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
        let value = loss.forward(predictions.clone(), targets.clone(), Reduction::Sum);
        let grads = value.backward();
        let grad_pred = predictions.grad(&grads).unwrap();

        grad_pred
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([[-0.1, 0.0, 0.1]]), Tolerance::default());

        // Mean reduction scales slopes by 1 / (batch * Q) = 1 / 3
        let predictions_mean =
            Tensor::<2>::from_data(TensorData::from([[8.0, 10.0, 12.0]]), &device).require_grad();
        let value_mean = loss.forward(predictions_mean.clone(), targets, Reduction::Mean);
        let grads_mean = value_mean.backward();
        predictions_mean
            .grad(&grads_mean)
            .unwrap()
            .into_data()
            .assert_approx_eq::<FT>(
                &TensorData::from([[-0.1 / 3.0, 0.0, 0.1 / 3.0]]),
                Tolerance::default(),
            );
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_pinball_ad_f16_tail_gradient() {
        let device = Device::default().autodiff();
        if !device.supports_dtype(DType::F16) {
            return;
        }
        let predictions =
            Tensor::<1>::from_data(TensorData::from([1.0_f32]), (&device, DType::F16))
                .require_grad();
        let targets = Tensor::<1>::from_data(TensorData::from([0.0_f32]), (&device, DType::F16));

        let loss = PinballLossConfig::new([0.9999]).init(&device);
        let value = loss.forward(predictions.clone(), targets, Reduction::Sum);
        let grads = value.backward();
        let grad = predictions
            .grad(&grads)
            .unwrap()
            .cast(FloatDType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];

        assert!(
            grad > 5e-5 && grad < 2e-4,
            "Expected nonzero ~1e-4 tail gradient in f16, got {grad}"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn test_pinball_ad_mismatched_checkpointing_strategy() {
        let plain_ad = Device::default().autodiff();
        let checkpointed_ad = Device::default().autodiff().gradient_checkpointing();

        // Criterion initialized on a plain autodiff device must still work with checkpointed
        // predictions because `quantiles` strips its autodiff wrapper in forward.
        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&plain_ad);
        let predictions =
            Tensor::<2>::from_data(TensorData::from([[8.0, 10.0, 12.0]]), &checkpointed_ad)
                .require_grad();
        let targets = Tensor::<2>::from_data(TensorData::from([[10.0]]), &checkpointed_ad);

        let value = loss.forward(predictions.clone(), targets, Reduction::Sum);
        let grads = value.backward();
        predictions
            .grad(&grads)
            .unwrap()
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([[-0.1, 0.0, 0.1]]), Tolerance::default());
    }

    #[test]
    #[should_panic(expected = "Quantiles must not be empty.")]
    fn test_pinball_empty_quantiles_panics() {
        let device = Default::default();
        let _ = PinballLossConfig::new(Vec::<f32>::new()).init(&device);
    }

    #[test]
    #[should_panic(expected = "Each quantile must be in the interval [0.0, 1.0].")]
    fn test_pinball_negative_quantile_panics() {
        let device = Default::default();
        let _ = PinballLossConfig::new([-0.1]).init(&device);
    }

    #[test]
    #[should_panic(expected = "Each quantile must be in the interval [0.0, 1.0].")]
    fn test_pinball_gt_one_quantile_panics() {
        let device = Default::default();
        let _ = PinballLossConfig::new([1.1]).init(&device);
    }

    #[test]
    #[should_panic(expected = "Each quantile must be in the interval [0.0, 1.0].")]
    fn test_pinball_nan_quantile_panics() {
        let device = Default::default();
        let _ = PinballLossConfig::new([f32::NAN]).init(&device);
    }

    #[test]
    #[should_panic(expected = "BatchMean reduction is not supported")]
    fn test_pinball_batch_mean_panics() {
        let device = Default::default();
        let predictions = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let targets = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let loss = PinballLossConfig::new([0.5]).init(&device);
        let _ = loss.forward(predictions, targets, Reduction::BatchMean);
    }

    #[test]
    #[should_panic(expected = "must match targets shape")]
    fn test_pinball_single_quantile_cross_broadcast_panics() {
        let device = Default::default();
        let predictions = Tensor::<2>::zeros([2, 1], &device);
        let targets = Tensor::<2>::zeros([1, 2], &device);
        let loss = PinballLossConfig::new([0.5]).init(&device);
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    #[test]
    #[should_panic(expected = "Leading dimensions of predictions")]
    fn test_pinball_multi_quantile_leading_broadcast_panics() {
        let device = Default::default();
        let predictions = Tensor::<3>::zeros([2, 1, 3], &device);
        let targets = Tensor::<3>::zeros([2, 4, 1], &device);
        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    #[test]
    #[should_panic(expected = "Predictions last dimension")]
    fn test_pinball_multi_quantile_wrong_last_dim_panics() {
        let device = Default::default();
        let predictions = Tensor::<2>::zeros([2, 4], &device);
        let targets = Tensor::<2>::zeros([2, 1], &device);
        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    #[test]
    #[should_panic(expected = "Predictions dtype")]
    fn test_pinball_mismatched_dtype_panics() {
        let device = Device::default();
        let other_dtype = [DType::F64, DType::F16, DType::BF16]
            .into_iter()
            .find(|&d| device.supports_dtype(d))
            .expect("Expected at least one non-F32 float dtype to be supported");
        let predictions =
            Tensor::<1>::from_data(TensorData::from([1.0_f32]), (&device, DType::F32));
        let targets = Tensor::<1>::from_data(TensorData::from([1.0_f32]), (&device, other_dtype));
        let loss = PinballLossConfig::new([0.5]).init(&device);
        let _ = loss.forward_no_reduction(predictions, targets);
    }

    #[test]
    fn test_pinball_loss_quantized_inputs() {
        use burn::tensor::quantization::QuantValue;

        let device = Device::default();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        // Use a last dimension divisible by 4 so packed-u32 quantization works on GPU backends.
        let pred_f32 = Tensor::<2>::from_data(
            TensorData::from([[8.0_f32, 10.0, 12.0, 9.0], [6.0, 2.0, 1.0, 5.0]]),
            &device,
        );
        let target_f32 = Tensor::<2>::from_data(
            TensorData::from([[10.0_f32, 10.0, 10.0, 10.0], [4.0, 4.0, 4.0, 4.0]]),
            &device,
        );

        let pred_q = pred_f32.clone().quantize_dynamic(&scheme);
        let target_q = target_f32.clone().quantize_dynamic(&scheme);

        let loss = PinballLossConfig::new([0.1, 0.25, 0.75, 0.9]).init(&device);
        let expected = loss.forward(pred_f32, target_f32, Reduction::Mean);
        let actual = loss.forward(pred_q, target_q, Reduction::Mean);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::rel_abs(5e-2, 5e-2));
    }

    #[test]
    fn display() {
        let device = Default::default();
        let loss = PinballLossConfig::new([0.1, 0.5, 0.9]).init(&device);
        assert_eq!(
            alloc::format!("{loss}"),
            "PinballLoss {quantiles: Tensor {rank: 1, shape: [3]}}"
        );
    }
}
