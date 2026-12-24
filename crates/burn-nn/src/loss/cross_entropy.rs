use burn_core as burn;
use burn_core::tensor::IndexingUpdateOp;

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use burn::module::{Content, DisplaySettings, ModuleDisplay};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Bool, DType, Device, FloatDType, Int, IntDType, Tensor, assert_shape};
use burn::{config::Config, module::Module};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

/// Configuration to create a [Cross-entropy loss](CrossEntropyLoss) using the [init function](CrossEntropyLossConfig::init).
#[derive(Config, Debug)]
pub struct CrossEntropyLossConfig {
    /// Create padded cross entropy.
    ///
    /// Positions matching a pad token are excluded, even if the token is outside the class range.
    /// A token outside the target dtype's range matches no positions.
    ///
    /// An entirely padded batch returns NaN, since the mean has no valid samples.
    pub pad_tokens: Option<Vec<usize>>,
    /// Target value that marks a position to ignore, like PyTorch's `ignore_index`.
    ///
    /// Positions whose target equals this value are excluded from both the loss and the
    /// normalizer, together with any `pad_tokens`. Unlike `pad_tokens` it may be negative, so the
    /// `-100` sentinel used by PyTorch and ONNX can be passed as is.
    /// A value outside the target dtype's range matches no positions. For example,
    /// `-100` matches no unsigned targets.
    ///
    /// Nothing is ignored by default: the sentinel must be set here for its positions to be
    /// excluded. Without it, a `-100` target is treated like any other out-of-range target, which
    /// is not validated.
    ///
    /// An entirely ignored batch returns NaN, since the mean has no valid samples.
    pub ignore_index: Option<i64>,
    /// Create weighted cross-entropy.
    ///
    /// The loss of a specific sample will simply be given by: weight * log(p(x)) * 1,
    ///
    /// # Pre-conditions
    ///   - The order of the weight vector should correspond to the label integer assignment.
    ///   - Targets assigned negative Int's will not be allowed, except for `ignore_index`.
    pub weights: Option<Vec<f32>>,

    /// Create cross-entropy with label smoothing.
    ///
    /// Hard labels {0, 1} will be changed to y_smoothed = y(1 - a) + a / nr_classes.
    /// Alpha = 0 would be the same as default.
    pub smoothing: Option<f32>,

    /// Create cross-entropy with probabilities as input instead of logits.
    ///
    #[config(default = true)]
    pub logits: bool,
}

impl CrossEntropyLossConfig {
    /// Initialize [Cross-entropy loss](CrossEntropyLoss).
    pub fn init(&self, device: &Device) -> CrossEntropyLoss {
        self.assertions();
        CrossEntropyLoss {
            pad_tokens: self.pad_tokens.clone(),
            ignore_index: self.ignore_index,
            weights: self
                .weights
                .as_ref()
                .map(|e| Tensor::<1>::from_floats(e.as_slice(), device)),
            smoothing: self.smoothing,
            logits: self.logits,
        }
    }

    fn assertions(&self) {
        if let Some(alpha) = self.smoothing {
            assert!(
                (0.0..=1.).contains(&alpha),
                "Alpha of Cross-entropy loss with smoothed labels should be in interval [0, 1]. Got {alpha}"
            );
        };
        if let Some(weights) = self.weights.as_ref() {
            assert!(
                weights.iter().all(|e| e > &0.),
                "Weights of cross-entropy have to be positive."
            );
        }
    }
}

/// Calculate the cross entropy loss from the input logits and the targets.
///
/// Should be created using [CrossEntropyLossConfig]
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct CrossEntropyLoss {
    /// Pad tokens to ignore in the loss calculation.
    pub pad_tokens: Option<Vec<usize>>,
    /// Target value to ignore in the loss calculation.
    pub ignore_index: Option<i64>,
    /// Weights for cross-entropy.
    pub weights: Option<Tensor<1>>,
    /// Label smoothing factor.
    pub smoothing: Option<f32>,
    /// Use logits as input.
    pub logits: bool,
}

impl ModuleDisplay for CrossEntropyLoss {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        let pad_tokens = if let Some(pad_tokens) = &self.pad_tokens {
            alloc::format!("Vec<0..{}>", pad_tokens.len())
        } else {
            "None".to_string()
        };

        content
            .add("pad_tokens", &pad_tokens)
            .add("ignore_index", &self.ignore_index)
            .add("weights", &self.weights)
            .add("smoothing", &self.smoothing)
            .add("logits", &self.logits)
            .optional()
    }
}

impl CrossEntropyLoss {
    /// For backward compatibility.
    pub fn new(pad_index: Option<usize>, device: &Device) -> Self {
        CrossEntropyLossConfig::new()
            .with_pad_tokens(pad_index.map(|e| vec![e]))
            .init(device)
    }

    /// Compute the criterion on the input tensor.
    ///
    /// # Shapes
    ///
    /// - logits: `[batch_size, num_targets]`
    /// - targets: `[batch_size]`
    pub fn forward(&self, logits: Tensor<2>, targets: Tensor<1, Int>) -> Tensor<1> {
        Self::assertions(logits.clone(), targets.clone());
        let mask = self.padding_mask(&targets);
        // Gather and scatter need an in-range class even for rows excluded from the mean.
        let targets = match &mask {
            Some(mask) => targets.mask_fill(mask.clone(), 0),
            None => targets,
        };
        match self.smoothing {
            Some(alpha) => self.forward_smoothed(logits, targets, mask, alpha),
            _ => self.forward_default(logits, targets, mask),
        }
    }

    fn forward_smoothed(
        &self,
        logits: Tensor<2>,
        targets: Tensor<1, Int>,
        mask: Option<Tensor<1, Bool>>,
        alpha: f32,
    ) -> Tensor<1> {
        let tensor = if self.logits {
            log_softmax(logits, 1)
        } else {
            Self::clamp_probs(logits).log()
        };
        let [batch_size, nr_classes] = tensor.dims();
        let tensor = tensor
            * Self::compute_smoothed_targets([batch_size, nr_classes], targets.clone(), alpha);

        let (tensor, weights) = match &self.weights {
            Some(weights) => {
                let tensor = tensor
                    * weights
                        .clone()
                        .reshape([1, nr_classes])
                        .repeat_dim(0, batch_size);
                let weights = weights.clone().gather(0, targets);
                (tensor, Some(weights))
            }
            None => (tensor, None),
        };

        let tensor = tensor.sum_dim(1).squeeze_dim::<1>(1);
        Self::reduce_mean(tensor, weights, mask)
    }

    fn forward_default(
        &self,
        logits: Tensor<2>,
        targets: Tensor<1, Int>,
        mask: Option<Tensor<1, Bool>>,
    ) -> Tensor<1> {
        let [batch_size] = targets.dims();

        let target_indices = targets.clone().reshape([batch_size, 1]);
        let tensor = if self.logits {
            log_softmax(logits, 1).gather(1, target_indices)
        } else {
            Self::clamp_probs(logits).gather(1, target_indices).log()
        };

        let tensor = tensor.reshape([batch_size]);
        let (tensor, weights) = match &self.weights {
            Some(weights) => {
                let weights = weights.clone().gather(0, targets);
                (tensor * weights.clone(), Some(weights))
            }
            None => (tensor, None),
        };

        Self::reduce_mean(tensor, weights, mask)
    }

    /// Clamps probabilities away from zero so their log stays finite.
    fn clamp_probs(probs: Tensor<2>) -> Tensor<2> {
        // TODO: finfo stable eps
        let finfo = probs.dtype().finfo().unwrap();
        let eps = finfo.min_positive.sqrt();
        probs.clamp_min(eps)
    }

    fn compute_smoothed_targets(
        shape: [usize; 2],
        targets: Tensor<1, Int>,
        alpha: f32,
    ) -> Tensor<2> {
        let [batch_size, nr_classes] = shape;
        let device = &targets.device();
        let targets_matrix = Tensor::<2>::zeros(shape, device).scatter(
            1,
            targets.reshape([batch_size, 1]),
            Tensor::ones([batch_size, 1], device),
            IndexingUpdateOp::Add,
        );
        targets_matrix * (1. - alpha) + alpha / nr_classes as f32
    }

    fn padding_mask(&self, targets: &Tensor<1, Int>) -> Option<Tensor<1, Bool>> {
        self.pad_tokens
            .iter()
            .flatten()
            .map(|&token| token as i128)
            .chain(self.ignore_index.map(i128::from))
            .filter_map(|value| Self::target_value_mask(targets.clone(), value))
            .reduce(|mask, value_mask| mask.bool_or(value_mask))
    }

    fn target_value_mask(targets: Tensor<1, Int>, value: i128) -> Option<Tensor<1, Bool>> {
        Some(match IntDType::from(targets.dtype()) {
            IntDType::I8 => targets.equal_scalar(i8::try_from(value).ok()?),
            IntDType::I16 => targets.equal_scalar(i16::try_from(value).ok()?),
            IntDType::I32 => targets.equal_scalar(i32::try_from(value).ok()?),
            IntDType::I64 => targets.equal_scalar(i64::try_from(value).ok()?),
            IntDType::U8 => targets.equal_scalar(u8::try_from(value).ok()?),
            IntDType::U16 => targets.equal_scalar(u16::try_from(value).ok()?),
            IntDType::U32 => targets.equal_scalar(u32::try_from(value).ok()?),
            IntDType::U64 => targets.equal_scalar(u64::try_from(value).ok()?),
        })
    }

    fn reduce_mean(
        tensor: Tensor<1>,
        weights: Option<Tensor<1>>,
        mask: Option<Tensor<1, Bool>>,
    ) -> Tensor<1> {
        if weights.is_none() && mask.is_none() {
            return tensor.mean().neg();
        }

        let normalizer = weights.unwrap_or_else(|| tensor.ones_like());
        let tensor = Self::apply_mask(tensor, mask.clone());
        let normalizer = Self::apply_mask(normalizer, mask);

        // Either sum can overflow in low precision even when their ratio is finite.
        let dtype = tensor.dtype();
        if matches!(dtype, DType::F16 | DType::BF16 | DType::Flex32) {
            let numerator = tensor.cast(FloatDType::F32).sum().neg();
            let denominator = normalizer.cast(FloatDType::F32).sum();
            return (numerator / denominator).cast(dtype);
        }

        tensor.sum().neg() / normalizer.sum()
    }

    fn apply_mask(mut tensor: Tensor<1>, mask: Option<Tensor<1, Bool>>) -> Tensor<1> {
        if let Some(mask) = mask {
            tensor = tensor.mask_fill(mask, 0);
        }

        tensor
    }

    fn assertions(logits: Tensor<2>, targets: Tensor<1, Int>) {
        let [batch_size, _] = logits.dims();
        assert_shape!(targets, [batch_size]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tolerance;
    use burn::tensor::{Distribution, TensorData, loss::cross_entropy_with_logits};
    type FT = f32;

    macro_rules! setup {
        () => {{
            let [batch_size, num_targets] = [4, 5];
            let device = Default::default();
            let logits = Tensor::<2>::random(
                [batch_size, num_targets],
                Distribution::Normal(0., 1.0),
                &device,
            );
            let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, 1]), &device);
            let targets_logits = Tensor::<2>::from_data(
                TensorData::from([
                    [0.0, 0.0, 1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0],
                ]),
                &device,
            );
            (logits, targets, targets_logits)
        }};
    }

    macro_rules! setup_padded {
        () => {{
            let [batch_size, num_targets, pad_index] = [4, 5, 1];
            let device = Default::default();
            let logits = Tensor::<2>::random(
                [batch_size, num_targets],
                Distribution::Normal(0., 1.0),
                &device,
            );
            let targets =
                Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, pad_index as i64]), &device);
            let targets_logits = Tensor::<2>::from_data(
                TensorData::from([
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                ]),
                &device,
            );
            (logits, targets, targets_logits)
        }};
    }

    #[test]
    #[should_panic(expected = "assert_shape!(targets, [batch_size]): axis 0 expected 4, got 3")]
    fn test_cross_entropy_loss_targets_must_match_batch_size() {
        let (logits, _, _) = setup!();
        let device = logits.device();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4]), &device);
        let _ = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits, targets);
    }

    #[test]
    fn test_cross_entropy_loss_with_weights() {
        let (logits, targets, targets_logits) = setup!();
        let weights = vec![1.0, 2., 3., 4., 5.];
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .with_weights(Some(weights.clone()))
            .init(&device)
            .forward(logits.clone(), targets);
        let tensor = log_softmax(logits, 1);
        let loss_2 = tensor
            * targets_logits
            * Tensor::<1>::from_floats(weights.as_slice(), &device)
                .unsqueeze()
                .repeat_dim(0, 4);
        let loss_2 = loss_2.sum().neg() / (1. + 2. + 3. + 5.);
        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_with_weights_and_alpha_zero() {
        let (logits, targets, _) = setup!();
        let device = Default::default();
        let weights = vec![1.0, 2., 3., 4., 5.];
        let loss_1 = CrossEntropyLossConfig::new()
            .with_weights(Some(weights.clone()))
            .init(&device)
            .forward(logits.clone(), targets.clone());
        let loss_2 = CrossEntropyLossConfig::new()
            .with_weights(Some(weights.clone()))
            .with_smoothing(Some(0.))
            .init(&device)
            .forward(logits.clone(), targets);
        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_cross_entropy_loss() {
        let (logits, targets, targets_logits) = setup!();
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets);
        let loss_2 = cross_entropy_with_logits(logits, targets_logits);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_alpha_equal_zero() {
        let (logits, targets, _) = setup!();
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets.clone());
        let loss_2 = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.))
            .init(&device)
            .forward(logits, targets);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_cross_entropy_loss_with_pad_token() {
        let (logits, targets, targets_logits) = setup_padded!();
        let device = logits.device();
        let pad_index = 1;

        let loss_1 = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![pad_index, 2]))
            .init(&device)
            .forward(logits.clone(), targets);
        let valid_indices = Tensor::<1, Int>::from_data(TensorData::from([1i64, 2]), &device);
        let loss_2 = cross_entropy_with_logits(
            logits.select(0, valid_indices.clone()),
            targets_logits.select(0, valid_indices),
        );

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_with_zero_alpha_and_pad_token() {
        let (logits, targets, _) = setup_padded!();
        let pad_index = 1;

        let loss_1 = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![pad_index, 2]))
            .init(&logits.device())
            .forward(logits.clone(), targets.clone());
        let loss_2 = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![pad_index, 2]))
            .with_smoothing(Some(0.))
            .init(&logits.device())
            .forward(logits.clone(), targets);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing_target_conversion() {
        let (logits, targets, _) = setup!();
        let smoothed_targets =
            CrossEntropyLoss::compute_smoothed_targets(logits.dims(), targets, 0.05);
        let targets_logits = Tensor::<2>::from_data(
            TensorData::from([
                [0.01, 0.01, 0.96, 0.01, 0.01],
                [0.96, 0.01, 0.01, 0.01, 0.01],
                [0.01, 0.01, 0.01, 0.01, 0.96],
                [0.01, 0.96, 0.01, 0.01, 0.01],
            ]),
            &Default::default(),
        );
        smoothed_targets
            .into_data()
            .assert_approx_eq::<FT>(&targets_logits.into_data(), Tolerance::default());
    }

    #[test]
    fn test_label_smoothing() {
        let (logits, targets, _) = setup!();
        let device = Default::default();
        let loss_1 = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.05))
            .init(&device)
            .forward(logits.clone(), targets);
        let targets_logits = Tensor::<2>::from_data(
            TensorData::from([
                [0.01, 0.01, 0.96, 0.01, 0.01],
                [0.96, 0.01, 0.01, 0.01, 0.01],
                [0.01, 0.01, 0.01, 0.01, 0.96],
                [0.01, 0.96, 0.01, 0.01, 0.01],
            ]),
            &device,
        );

        let x = log_softmax(logits, 1);
        let loss_2 = (x * targets_logits).sum_dim(1).mean().neg();

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[test]
    fn test_logits_flag_affects_output() {
        let device = Default::default();

        let probs = Tensor::<2>::from_data(
            TensorData::from([
                [0.1, 0.2, 0.7, 0.0, 0.0],
                [0.7, 0.1, 0.1, 0.1, 0.0],
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.0, 0.3, 0.3, 0.2, 0.2],
            ]),
            &device,
        );

        let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, 1]), &device);

        let loss_logits = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(probs.clone(), targets.clone());

        let loss_probs = CrossEntropyLossConfig::new()
            .with_logits(false)
            .init(&device)
            .forward(probs, targets);

        // They must differ if logits flag is implemented correctly
        let loss_logits = loss_logits.into_data();
        let loss_probs = loss_probs.into_data();

        loss_logits.assert_approx_eq::<f32>(&TensorData::from([1.354197]), Tolerance::default());
        loss_probs.assert_approx_eq::<f32>(&TensorData::from([0.88169014]), Tolerance::default());

        assert_ne!(
            loss_logits.as_slice::<f32>().unwrap(),
            loss_probs.as_slice::<f32>().unwrap(),
            "logits flag should change computation (log_softmax vs log)"
        );
    }

    #[test]
    fn test_label_smoothing_with_zero_probabilities() {
        let device = Default::default();

        let probs = Tensor::<2>::from_data(
            TensorData::from([
                [0.1, 0.2, 0.7, 0.0, 0.0],
                [0.7, 0.1, 0.1, 0.1, 0.0],
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.0, 0.3, 0.3, 0.2, 0.2],
            ]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2, 0, 4, 1]), &device);

        let loss_default = CrossEntropyLossConfig::new()
            .with_logits(false)
            .init(&device)
            .forward(probs.clone(), targets.clone());
        let loss_no_smoothing = CrossEntropyLossConfig::new()
            .with_logits(false)
            .with_smoothing(Some(0.0))
            .init(&device)
            .forward(probs.clone(), targets.clone());
        let loss_smoothed = CrossEntropyLossConfig::new()
            .with_logits(false)
            .with_smoothing(Some(0.1))
            .init(&device)
            .forward(probs, targets);

        // Zero probabilities are clamped like in the non-smoothed path, so alpha = 0
        // matches it and alpha > 0 stays finite.
        loss_no_smoothing
            .into_data()
            .assert_approx_eq::<FT>(&loss_default.into_data(), Tolerance::default());
        loss_smoothed
            .into_data()
            .assert_approx_eq::<FT>(&TensorData::from([1.7929223]), Tolerance::default());
    }

    fn assert_padding_invariant(weights: Option<Vec<f32>>, smoothing: Option<f32>, logits: bool) {
        let device = Default::default();
        let valid_input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.7, 0.2]]),
            &device,
        );
        let valid_targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 1]), &device);
        let padded_input = Tensor::<2>::from_data(
            TensorData::from([
                [0.7f32, 0.2, 0.1],
                [0.1, 0.7, 0.2],
                [0.2, 0.3, 0.5],
                [0.3, 0.2, 0.5],
            ]),
            &device,
        );
        let padded_targets =
            Tensor::<1, Int>::from_data(TensorData::from([0i64, 1, 2, 2]), &device);

        let create_loss = || {
            CrossEntropyLossConfig::new()
                .with_pad_tokens(Some(vec![2]))
                .with_weights(weights.clone())
                .with_smoothing(smoothing)
                .with_logits(logits)
                .init(&device)
        };
        let expected = create_loss().forward(valid_input, valid_targets);
        let actual = create_loss().forward(padded_input, padded_targets);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn padding_does_not_change_default_loss() {
        assert_padding_invariant(None, None, true);
    }

    #[test]
    fn padding_does_not_change_weighted_loss() {
        assert_padding_invariant(Some(vec![1.0, 2.0, 4.0]), None, true);
    }

    #[test]
    fn padding_does_not_change_smoothed_loss() {
        assert_padding_invariant(None, Some(0.1), true);
    }

    #[test]
    fn padding_does_not_change_smoothed_weighted_loss() {
        assert_padding_invariant(Some(vec![1.0, 2.0, 4.0]), Some(0.1), true);
    }

    #[test]
    fn padding_does_not_change_probability_loss() {
        assert_padding_invariant(None, None, false);
    }

    #[test]
    fn multiple_pad_tokens_are_excluded_from_normalization() {
        let device = Default::default();
        let valid_input = Tensor::<2>::from_data(TensorData::from([[0.7f32, 0.2, 0.1]]), &device);
        let valid_targets = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
        let padded_input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]]),
            &device,
        );
        let padded_targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 1, 2]), &device);

        let create_loss = || {
            CrossEntropyLossConfig::new()
                .with_pad_tokens(Some(vec![1, 2]))
                .init(&device)
        };
        let expected = create_loss().forward(valid_input, valid_targets);
        let actual = create_loss().forward(padded_input, padded_targets);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn empty_pad_token_list_behaves_like_no_padding() {
        let device = Default::default();
        let input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.7, 0.2]]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 1]), &device);

        let expected = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(input.clone(), targets.clone());
        let actual = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![]))
            .init(&device)
            .forward(input, targets);

        actual
            .into_data()
            .assert_approx_eq::<FT>(&expected.into_data(), Tolerance::default());
    }

    #[test]
    fn entirely_padded_batch_returns_nan() {
        let device = Default::default();
        let input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.2, 0.7]]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2i64, 2]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![2]))
            .init(&device)
            .forward(input, targets)
            .into_scalar::<FT>();

        assert!(loss.is_nan());
    }

    #[test]
    fn ignore_index_excludes_position_from_numerator_and_denominator() {
        let device = Default::default();
        let logits = Tensor::<2>::from_data(
            TensorData::from([[0.0f32, 1.0, 0.5, 0.25], [2.0, 0.0, 0.0, 0.0]]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([1i64, -100]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_ignore_index(Some(-100))
            .init(&device)
            .forward(logits, targets);

        // Loss of the first row alone.
        loss.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.894_771_5_f32]), Tolerance::default());
    }

    #[test]
    fn ignore_index_matches_selecting_valid_rows() {
        let (logits, _, _) = setup!();
        let device = logits.device();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2i64, -100, 4, 1]), &device);
        let valid_indices = Tensor::<1, Int>::from_data(TensorData::from([0i64, 2, 3]), &device);
        let valid_targets = Tensor::<1, Int>::from_data(TensorData::from([2i64, 4, 1]), &device);
        let weights = vec![1.0, 2., 3., 4., 5.];

        for smoothing in [None, Some(0.1)] {
            for weights in [None, Some(weights.clone())] {
                let config = CrossEntropyLossConfig::new()
                    .with_smoothing(smoothing)
                    .with_weights(weights);
                let loss_1 = config
                    .clone()
                    .with_ignore_index(Some(-100))
                    .init(&device)
                    .forward(logits.clone(), targets.clone());
                let loss_2 = config.init(&device).forward(
                    logits.clone().select(0, valid_indices.clone()),
                    valid_targets.clone(),
                );

                loss_1
                    .into_data()
                    .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
            }
        }
    }

    #[test]
    fn ignore_index_and_pad_tokens_exclude_their_union() {
        let (logits, _, _) = setup!();
        let device = logits.device();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([2i64, -1, 5, 1]), &device);
        let valid_indices = Tensor::<1, Int>::from_data(TensorData::from([0i64, 3]), &device);
        let valid_targets = Tensor::<1, Int>::from_data(TensorData::from([2i64, 1]), &device);

        let loss_1 = CrossEntropyLossConfig::new()
            .with_ignore_index(Some(-1))
            .with_pad_tokens(Some(vec![5]))
            .init(&device)
            .forward(logits.clone(), targets);
        let loss_2 = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.select(0, valid_indices), valid_targets);

        loss_1
            .into_data()
            .assert_approx_eq::<FT>(&loss_2.into_data(), Tolerance::default());
    }

    #[rstest::rstest]
    #[case::negative_sentinel_on_unsigned_targets(IntDType::U32, -100)]
    #[case::sentinel_would_wrap_to_class_zero(IntDType::I32, 1_i64 << 32)]
    fn unrepresentable_ignore_index_matches_no_targets(
        #[case] dtype: IntDType,
        #[case] value: i64,
    ) {
        let device = Default::default();
        let logits = Tensor::<2>::from_data([[2.0, 0.0], [2.0, 0.0]], &device);
        let targets = Tensor::<1, Int>::from_data([0, 1], (&device, dtype.into()));
        let loss = CrossEntropyLossConfig::new()
            .with_ignore_index(Some(value))
            .init(&device)
            .forward(logits, targets);

        loss.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([1.126_928_f32]), Tolerance::default());
    }

    #[test]
    fn masked_f16_mean_preserves_large_loss_sums_and_valid_counts() {
        let device = Default::default();
        let num_targets = 65_536;
        let probs = Tensor::<2>::from_data([[0.25, 0.75]], (&device, DType::F16))
            .repeat_dim(0, num_targets);
        let targets = Tensor::<1, Int>::zeros([num_targets], &device);
        let loss = CrossEntropyLossConfig::new()
            .with_logits(false)
            .with_ignore_index(Some(-100))
            .init(&device)
            .forward(probs, targets);

        assert_eq!(loss.dtype(), DType::F16);
        assert!((loss.into_scalar::<f32>() - core::f32::consts::LN_2 * 2.0).abs() < 1e-3);
    }

    #[test]
    fn entirely_ignored_batch_returns_nan() {
        let device = Default::default();
        let input = Tensor::<2>::from_data(
            TensorData::from([[0.7f32, 0.2, 0.1], [0.1, 0.2, 0.7]]),
            &device,
        );
        let targets = Tensor::<1, Int>::from_data(TensorData::from([-100i64, -100]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_ignore_index(Some(-100))
            .init(&device)
            .forward(input, targets)
            .into_scalar::<FT>();

        assert!(loss.is_nan());
    }

    #[cfg(feature = "std")]
    #[test]
    fn ignored_targets_have_zero_gradient() {
        let device = Device::default().autodiff();
        let logits = Tensor::<2>::from_data(
            TensorData::from([[2.0f32, 0.0, -1.0], [0.0, 0.0, 0.0]]),
            &device,
        )
        .require_grad();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, -100]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_ignore_index(Some(-100))
            .init(&device)
            .forward(logits.clone(), targets);
        let grads = loss.backward();
        let grads_logits = logits.grad(&grads).unwrap();

        let expected = TensorData::from([[-0.1562053f32, 0.1141952, 0.04201007], [0.0, 0.0, 0.0]]);
        grads_logits
            .into_data()
            .assert_approx_eq::<FT>(&expected, Tolerance::relative(1e-4));
    }

    #[cfg(feature = "std")]
    #[test]
    fn padded_targets_have_zero_gradient_without_scaling_valid_gradients() {
        let device = Device::default().autodiff();
        let logits = Tensor::<2>::from_data(
            TensorData::from([[2.0f32, 0.0, -1.0], [0.0, 0.0, 0.0]]),
            &device,
        )
        .require_grad();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64, 2]), &device);

        let loss = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![2]))
            .init(&device)
            .forward(logits.clone(), targets);
        let grads = loss.backward();
        let grads_logits = logits.grad(&grads).unwrap();

        let expected = TensorData::from([[-0.1562053f32, 0.1141952, 0.04201007], [0.0, 0.0, 0.0]]);
        grads_logits
            .into_data()
            .assert_approx_eq::<FT>(&expected, Tolerance::relative(1e-4));
    }

    #[test]
    fn display() {
        let config = CrossEntropyLossConfig::new()
            .with_weights(Some(alloc::vec![3., 7., 0.9]))
            .with_smoothing(Some(0.5));
        let loss = config.init(&Default::default());

        assert_eq!(
            alloc::format!("{loss}"),
            "CrossEntropyLoss {pad_tokens: None, ignore_index: None, weights: Tensor {rank: 1, shape: [3]}, smoothing: 0.5, logits: true}"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn high_confidence_preserves_loss_and_zero_sum_gradient() {
        let device = Device::default().autodiff();
        let data = TensorData::from([[9.0f32, -9.0, -9.0]]);

        let log_probs = log_softmax(Tensor::<2>::from_data(data.clone(), &device), 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_p_other = (-18.0f64).exp() / (1.0 + 2.0 * (-18.0f64).exp());
        let expected_loss = (2.0 * (-18.0f64).exp()).ln_1p() as f32;
        assert!(
            (log_probs[0] - (-expected_loss)).abs() < 1e-11,
            "log_softmax[0] collapsed: got {:?}, expected {}",
            log_probs,
            -expected_loss
        );

        let logits = Tensor::<2>::from_data(data, &device).require_grad();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets);
        let loss_val = loss.clone().into_scalar::<f32>();
        let grads = loss.backward();
        let grad = logits
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        assert!(
            (loss_val - expected_loss).abs() < 1e-11,
            "loss collapsed: got {loss_val:e}, expected {expected_loss:e}"
        );
        let expected_grad = [
            -(2.0 * expected_p_other) as f32,
            expected_p_other as f32,
            expected_p_other as f32,
        ];
        for (i, (&actual, &exp)) in grad.iter().zip(&expected_grad).enumerate() {
            assert!(
                (actual - exp).abs() < 1e-11,
                "grad[{i}] mismatch: got {actual:e} (full {grad:?}), expected {exp:e}"
            );
        }
        let grad_sum: f32 = grad.iter().sum();
        assert!(
            grad_sum.abs() < 1e-12,
            "gradient must sum to zero: got {grad_sum:e} for {grad:?}"
        );
    }

    #[cfg(feature = "std")]
    #[rstest::rstest]
    #[case::margin_20(10.0f32, -10.0f32)]
    #[case::margin_30(15.0f32, -15.0f32)]
    #[case::margin_50(25.0f32, -25.0f32)]
    fn high_confidence_f32_large_margins_preserve_loss_and_grad(#[case] hi: f32, #[case] lo: f32) {
        let device = Device::default().autodiff();
        let margin = (hi - lo) as f64;
        let expected_loss = (2.0 * (-margin).exp()).ln_1p();
        let expected_p_other = (-margin).exp() / (1.0 + 2.0 * (-margin).exp());
        let expected_grad = [
            -(2.0 * expected_p_other),
            expected_p_other,
            expected_p_other,
        ];

        let logits =
            Tensor::<2>::from_data(TensorData::from([[hi, lo, lo]]), &device).require_grad();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets);
        let loss_val = loss.clone().into_scalar::<f32>() as f64;
        let grads = loss.backward();
        let grad = logits
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        assert!(
            ((loss_val - expected_loss) / expected_loss).abs() < 1e-5,
            "margin {margin}: loss {loss_val:e} vs expected {expected_loss:e}"
        );
        for (i, (&actual, &exp)) in grad.iter().zip(&expected_grad).enumerate() {
            assert!(
                ((actual as f64 - exp) / exp).abs() < 1e-5,
                "margin {margin} grad[{i}]: got {actual:e}, expected {exp:e}"
            );
        }
        let grad_sum: f64 = grad.iter().map(|&v| v as f64).sum();
        assert!(
            grad_sum.abs() < expected_p_other * 1e-5,
            "margin {margin}: grad sum {grad_sum:e} for {grad:?}"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn high_confidence_wrong_prediction_preserves_loss_and_grad() {
        let device = Device::default().autodiff();
        // Margin 20 with target != argmax (argmax is class 0, target is class 1).
        let logits = Tensor::<2>::from_data(TensorData::from([[10.0f32, -10.0, -10.0]]), &device)
            .require_grad();
        let targets = Tensor::<1, Int>::from_data(TensorData::from([1i64]), &device);

        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(logits.clone(), targets);
        let expected_loss = (20.0 + (2.0 * (-20.0f64).exp()).ln_1p()) as f32;
        assert!(
            (loss.clone().into_scalar::<f32>() - expected_loss).abs() < 1e-5,
            "wrong-prediction loss mismatch"
        );

        let grads = loss.backward();
        let grad = logits
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let p_other = (-20.0f64).exp() / (1.0 + 2.0 * (-20.0f64).exp());
        let expected_grad = [
            (1.0 - 2.0 * p_other) as f32,
            (p_other - 1.0) as f32,
            p_other as f32,
        ];
        assert!((grad[0] - expected_grad[0]).abs() < 1e-6);
        assert!((grad[1] - expected_grad[1]).abs() < 1e-6);
        assert!(((grad[2] as f64 - p_other) / p_other).abs() < 1e-4);
    }

    #[cfg(feature = "std")]
    #[test]
    fn high_confidence_f64_bf16_f16_preserve_loss_and_grad() {
        let device = Device::default().autodiff();

        // f64 past its ~36.7 cliff (margin 40).
        let z64 = Tensor::<2>::from_data(
            TensorData::from([[20.0f64, -20.0, -20.0]]),
            (&device, DType::F64),
        )
        .require_grad();
        let t = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
        let loss64 = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(z64.clone(), t.clone());
        let expected_loss64 = (2.0 * (-40.0f64).exp()).ln_1p();
        let loss64_val = loss64.clone().into_scalar::<f64>();
        assert!(
            ((loss64_val - expected_loss64) / expected_loss64).abs() < 1e-12,
            "f64 loss {loss64_val:e} vs {expected_loss64:e}"
        );
        let grads64 = loss64.backward();
        let grad64 = z64
            .grad(&grads64)
            .unwrap()
            .into_data()
            .try_to_vec::<f64>()
            .unwrap();
        let p_other64 = (-40.0f64).exp() / (1.0 + 2.0 * (-40.0f64).exp());
        assert!(((grad64[0] - (-2.0 * p_other64)) / (-2.0 * p_other64)).abs() < 1e-12);
        assert!(((grad64[1] - p_other64) / p_other64).abs() < 1e-12);
        assert!((grad64.iter().sum::<f64>()).abs() < 1e-28);

        // bf16 past its ~5.5 cliff (margin 8) and f16 past its ~7.6 cliff (margin 8).
        for dtype in [DType::BF16, DType::F16] {
            let z =
                Tensor::<2>::from_data(TensorData::from([[4.0f32, -4.0, -4.0]]), (&device, dtype))
                    .require_grad();
            let loss = CrossEntropyLossConfig::new()
                .init(&device)
                .forward(z.clone(), t.clone());
            let loss_val = loss.clone().into_scalar::<f32>() as f64;
            let expected_loss = (2.0 * (-8.0f64).exp()).ln_1p();
            let p_other = (-8.0f64).exp() / (1.0 + 2.0 * (-8.0f64).exp());
            assert!(
                ((loss_val - expected_loss) / expected_loss).abs() < 2e-2,
                "{dtype:?} loss {loss_val:e} vs {expected_loss:e}"
            );
            let grads = loss.backward();
            let grad = z
                .grad(&grads)
                .unwrap()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                ((grad[0] as f64 - (-2.0 * p_other)) / (-2.0 * p_other)).abs() < 2e-2,
                "{dtype:?} grad {grad:?}"
            );
            assert!(((grad[1] as f64 - p_other) / p_other).abs() < 2e-2);
            assert!((grad.iter().map(|&v| v as f64).sum::<f64>()).abs() < p_other * 2e-2);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn high_confidence_with_masked_logits_ties_weights_padding_and_smoothing() {
        let device = Device::default().autodiff();

        // 1. All non-target logits masked to -inf: loss = 0, grad = [0, 0, 0], no NaN.
        let z_all_masked = Tensor::<2>::from_data(
            TensorData::from([[5.0f32, f32::NEG_INFINITY, f32::NEG_INFINITY]]),
            &device,
        )
        .require_grad();
        let t0 = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(z_all_masked.clone(), t0.clone());
        assert_eq!(loss.clone().into_scalar::<f32>(), 0.0);
        let grads = loss.backward();
        let grad = z_all_masked
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(grad, vec![0.0, 0.0, 0.0]);

        // 2. Partial mask + ignored row whose class 0 is -inf: no NaN gradients!
        let z_mixed = Tensor::<2>::from_data(
            TensorData::from([
                [9.0f32, -9.0, f32::NEG_INFINITY],
                [f32::NEG_INFINITY, 1.0, 2.0],
            ]),
            &device,
        )
        .require_grad();
        let t_mixed = Tensor::<1, Int>::from_data(TensorData::from([0i64, -100]), &device);
        let loss = CrossEntropyLossConfig::new()
            .with_ignore_index(Some(-100))
            .init(&device)
            .forward(z_mixed.clone(), t_mixed);
        let expected_loss = ((-18.0f64).exp()).ln_1p() as f32;
        assert!((loss.clone().into_scalar::<f32>() - expected_loss).abs() < 1e-11);
        let grads = loss.backward();
        let grad = z_mixed
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(!grad.iter().any(|v| v.is_nan()), "NaN grad: {grad:?}");
        let p1 = ((-18.0f64).exp() / (1.0 + (-18.0f64).exp())) as f32;
        assert!((grad[0] - (-p1)).abs() < 1e-11);
        assert!((grad[1] - p1).abs() < 1e-11);
        assert_eq!(grad[2], 0.0);
        assert_eq!(&grad[3..6], &[0.0, 0.0, 0.0]);

        // 3. Target itself is -inf while another class is finite: loss = +inf, finite grad.
        let z_neg_inf_target =
            Tensor::<2>::from_data(TensorData::from([[f32::NEG_INFINITY, 1.0, 2.0]]), &device)
                .require_grad();
        let loss = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(z_neg_inf_target.clone(), t0.clone());
        assert!(loss.clone().into_scalar::<f32>().is_infinite());
        let grads = loss.backward();
        let grad = z_neg_inf_target
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(!grad.iter().any(|v| v.is_nan()), "NaN grad: {grad:?}");
        assert!((grad[0] - (-1.0)).abs() < 1e-6);

        // 4. Tied maxima at high confidence: [9.0, 9.0, -9.0], target 0 and target 1.
        for target in [0i64, 1i64] {
            let z_tied = Tensor::<2>::from_data(TensorData::from([[9.0f32, 9.0, -9.0]]), &device)
                .require_grad();
            let tt = Tensor::<1, Int>::from_data(TensorData::from([target]), &device);
            let loss = CrossEntropyLossConfig::new()
                .init(&device)
                .forward(z_tied.clone(), tt);
            let expected_tie = (2.0 + (-18.0f64).exp()).ln() as f32;
            assert!((loss.clone().into_scalar::<f32>() - expected_tie).abs() < 1e-6);
            let grads = loss.backward();
            let grad = z_tied
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let sum: f32 = grad.iter().sum();
            assert!(sum.abs() < 1e-6, "tied grad sum {sum:e} for {grad:?}");
            assert!((grad[target as usize] - (-0.5)).abs() < 1e-5);
        }

        // 5. Weighted + pad_tokens at high confidence.
        let z_wp = Tensor::<2>::from_data(
            TensorData::from([[9.0f32, -9.0, -9.0], [-9.0, 9.0, -9.0]]),
            &device,
        )
        .require_grad();
        let t_wp = Tensor::<1, Int>::from_data(TensorData::from([0i64, 2]), &device);
        let loss_wp = CrossEntropyLossConfig::new()
            .with_pad_tokens(Some(vec![2]))
            .with_weights(Some(vec![2.0, 1.0, 1.0]))
            .init(&device)
            .forward(z_wp.clone(), t_wp);
        let expected_ce = (2.0 * (-18.0f64).exp()).ln_1p() as f32;
        assert!((loss_wp.clone().into_scalar::<f32>() - expected_ce).abs() < 1e-11);
        let grads_wp = loss_wp.backward();
        let grad_wp = z_wp
            .grad(&grads_wp)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let p_other = ((-18.0f64).exp() / (1.0 + 2.0 * (-18.0f64).exp())) as f32;
        assert!((grad_wp[0] - (-2.0 * p_other)).abs() < 1e-11);
        assert!((grad_wp[1] - p_other).abs() < 1e-11);
        assert!((grad_wp[2] - p_other).abs() < 1e-11);
        assert_eq!(&grad_wp[3..6], &[0.0, 0.0, 0.0]);

        // 6. Single-class axis (dim_size == 1): loss = 0, grad = 0.
        let z_one = Tensor::<2>::from_data(TensorData::from([[7.0f32]]), &device).require_grad();
        let loss_one = CrossEntropyLossConfig::new()
            .init(&device)
            .forward(z_one.clone(), t0.clone());
        assert_eq!(loss_one.clone().into_scalar::<f32>(), 0.0);
        let grads_one = loss_one.backward();
        let grad_one = z_one
            .grad(&grads_one)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(grad_one, vec![0.0]);

        // 7. Smoothing alpha = 0.0 matches default even at high confidence, and alpha = 0.1 stays finite.
        let z_sm = Tensor::<2>::from_data(TensorData::from([[9.0f32, -9.0, -9.0]]), &device)
            .require_grad();
        let loss_sm0 = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.0))
            .init(&device)
            .forward(z_sm.clone(), t0.clone());
        assert!((loss_sm0.into_scalar::<f32>() - expected_ce).abs() < 1e-11);

        let loss_sm = CrossEntropyLossConfig::new()
            .with_smoothing(Some(0.1))
            .init(&device)
            .forward(z_sm.clone(), t0);
        assert!(loss_sm.clone().into_scalar::<f32>().is_finite());
        let grads_sm = loss_sm.backward();
        let grad_sm = z_sm
            .grad(&grads_sm)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(!grad_sm.iter().any(|v| v.is_nan()));
        assert!((grad_sm.iter().sum::<f32>()).abs() < 1e-6);
    }

    #[cfg(feature = "std")]
    #[test]
    fn bf16_softmax_wide_uniform_normalization_autodiff() {
        use burn::tensor::activation::softmax;

        let device = Device::default().autodiff();
        let n = 32_768usize;
        let z = Tensor::<2>::zeros([1, n], (&device, DType::BF16)).require_grad();
        let probs = softmax(z.clone(), 1);
        let sum = probs
            .clone()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap()
            .into_iter()
            .sum::<f32>();
        assert_eq!(sum, 1.0f32, "bf16 autodiff softmax sum drifted: {sum}");

        // Backward stays finite and sums to zero.
        let grads = probs.slice([0..1, 0..1]).backward();
        let grad = z
            .grad(&grads)
            .unwrap()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(!grad.iter().any(|v| v.is_nan()));
    }

    #[test]
    fn cross_entropy_pos_inf_logit_returns_nan() {
        use burn::tensor::activation::{log_softmax, softmax};

        // Test both the fused backend path (`Device::default()`) and the default
        // `burn-backend` decomposition (`Device::default().autodiff()`).
        for device in [Device::default(), Device::default().autodiff()] {
            for row in [
                [f32::INFINITY, 1.0],
                [1.0, f32::INFINITY],
                [f32::INFINITY, f32::INFINITY],
                [f32::NEG_INFINITY, f32::NEG_INFINITY],
            ] {
                let logits = Tensor::<2>::from_data(TensorData::from([row]), &device);

                let sm = softmax(logits.clone(), 1)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                assert!(sm.iter().all(|v| v.is_nan()), "softmax({row:?}) = {sm:?}");

                let lsm = log_softmax(logits.clone(), 1)
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                assert!(
                    lsm.iter().all(|v| v.is_nan()),
                    "log_softmax({row:?}) = {lsm:?}"
                );

                let targets = Tensor::<1, Int>::from_data(TensorData::from([0i64]), &device);
                let loss = CrossEntropyLossConfig::new()
                    .init(&device)
                    .forward(logits, targets)
                    .into_scalar::<FT>();
                assert!(loss.is_nan(), "cross_entropy({row:?}) = {loss}");
            }

            // Large finite logits must remain finite and well-normalized.
            let big = Tensor::<2>::from_data(TensorData::from([[1e38f32, 1e38]]), &device);
            let sm_big = softmax(big.clone(), 1)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            assert!((sm_big[0] - 0.5).abs() < 1e-6 && (sm_big[1] - 0.5).abs() < 1e-6);

            let lsm_big = log_softmax(big, 1)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .unwrap();
            let neg_ln2 = -(2.0f32.ln());
            assert!((lsm_big[0] - neg_ln2).abs() < 1e-6 && (lsm_big[1] - neg_ln2).abs() < 1e-6);
        }
    }
}
