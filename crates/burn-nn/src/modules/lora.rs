use crate::modules::bounds;
use crate::{Dropout, DropoutConfig, Initializer, Linear, LinearConfig};
use burn_core as burn;

use burn::config::Config;
use burn::instrument::{self, Bounds, compute};
use burn::module::Param;
use burn::module::{Content, DisplaySettings, Module, ModuleDisplay};
use burn::tensor::module::linear;
use burn::tensor::{Device, Tensor, assert_shape};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float as _;

/// Configuration to create a [`LoraLinear`] layer using [`LoraLinearConfig::init`] or
/// [`LoraLinearConfig::init_from_linear`].
#[derive(Config, Debug)]
pub struct LoraLinearConfig {
    /// The size of the input features.
    pub d_input: usize,
    /// The size of the output features.
    pub d_output: usize,
    /// The low-rank dimension `r` (`r > 0`).
    pub rank: usize,
    /// The LoRA scaling numerator (`alpha`).
    #[config(default = 16.0)]
    pub alpha: f64,
    /// Dropout probability applied to the input before the low-rank branch.
    #[config(default = 0.0)]
    pub dropout: f64,
    /// Whether to use Rank-Stabilized LoRA scaling (`alpha / sqrt(rank)`) instead of `alpha / rank`.
    #[config(default = false)]
    pub use_rslora: bool,
    /// Whether to use Weight-Decomposed Low-Rank Adaptation (DoRA).
    #[config(default = false)]
    pub use_dora: bool,
    /// Whether the base [`Linear`] layer created by [`LoraLinearConfig::init`] includes a bias.
    #[config(default = true)]
    pub bias: bool,
    /// Whether to freeze the base [`Linear`] parameters (`no_grad`) upon initialization.
    #[config(default = true)]
    pub freeze_base: bool,
    /// Initializer for the base [`Linear`] layer when created by [`LoraLinearConfig::init`].
    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0), fan_out_only:false}"
    )]
    pub base_initializer: Initializer,
    /// Initializer for the `lora_a` projection matrix `[d_input, rank]`.
    #[config(
        default = "Initializer::KaimingUniform{gain:1.0/num_traits::Float::sqrt(3.0), fan_out_only:false}"
    )]
    pub lora_a_initializer: Initializer,
    /// Initializer for the `lora_b` projection matrix `[rank, d_output]`.
    #[config(default = "Initializer::Zeros")]
    pub lora_b_initializer: Initializer,
}

/// Applies a Low-Rank Adaptation (LoRA) or Weight-Decomposed LoRA (DoRA) linear transformation.
///
/// Should be created with [`LoraLinearConfig`].
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct LoraLinear {
    /// The base [`Linear`] layer.
    pub base: Linear,
    /// Low-rank down-projection matrix of shape `[d_input, rank]`.
    pub lora_a: Param<Tensor<2>>,
    /// Low-rank up-projection matrix of shape `[rank, d_output]`.
    pub lora_b: Param<Tensor<2>>,
    /// Trainable magnitude vector of shape `[d_output]` when DoRA (`use_dora`) is enabled.
    pub lora_magnitude: Option<Param<Tensor<1>>>,
    /// Dropout applied to the input before the low-rank branch.
    pub dropout: Dropout,
    /// Scaling factor applied to the low-rank branch (`alpha / rank` or `alpha / sqrt(rank)`).
    pub scaling: f64,
    /// Whether the low-rank delta is currently merged into `base.weight`.
    pub merged: bool,
    /// Whether the adapter branch is active during unmerged `forward` passes.
    pub enabled: bool,
}

/// Computes the column-wise L2 norm of a `[d_input, d_output]` matrix, returning `[d_output]`.
fn column_norm(weight: Tensor<2>) -> Tensor<1> {
    weight
        .powf_scalar(2.0)
        .sum_dim(0)
        .squeeze_dim::<1>(0)
        .add_scalar(1e-8)
        .sqrt()
}

impl LoraLinearConfig {
    /// Initialize a new [`LoraLinear`] module with a freshly initialized [`Linear`] base layer.
    pub fn init(&self, device: &Device) -> LoraLinear {
        let base = LinearConfig::new(self.d_input, self.d_output)
            .with_bias(self.bias)
            .with_initializer(self.base_initializer.clone())
            .init(device);

        self.init_from_linear(base, device)
    }

    /// Initialize a new [`LoraLinear`] module wrapping an existing [`Linear`] base layer.
    ///
    /// # Panics
    ///
    /// Panics if `rank == 0`, `alpha` is not finite, or `base.weight` does not have shape
    /// `[d_input, d_output]`.
    pub fn init_from_linear(&self, base: Linear, device: &Device) -> LoraLinear {
        if self.rank == 0 {
            panic!("LoRA rank must be greater than 0, got 0");
        }
        if !self.alpha.is_finite() {
            panic!("LoRA alpha must be finite, got {}", self.alpha);
        }
        let base_dims = base.weight.shape().dims();
        if base_dims != [self.d_input, self.d_output] {
            panic!(
                "Base Linear weight shape {:?} does not match expected [{}, {}]",
                base_dims, self.d_input, self.d_output
            );
        }

        let scaling = if self.use_rslora {
            self.alpha / (self.rank as f64).sqrt()
        } else {
            self.alpha / self.rank as f64
        };

        let lora_magnitude = if self.use_dora {
            let mag_data = column_norm(base.weight.val().detach()).into_data();
            let mag = Tensor::<1>::from_data(mag_data, device);
            Some(Param::from_tensor(mag).set_require_grad(true))
        } else {
            None
        };

        let base = if self.freeze_base {
            base.no_grad()
        } else {
            base
        };

        let lora_a = self.lora_a_initializer.init_with(
            [self.d_input, self.rank],
            Some(self.d_input),
            Some(self.rank),
            device,
        );
        let lora_b = self.lora_b_initializer.init_with(
            [self.rank, self.d_output],
            Some(self.rank),
            Some(self.d_output),
            device,
        );
        let dropout = DropoutConfig::new(self.dropout).init();

        LoraLinear {
            base,
            lora_a,
            lora_b,
            lora_magnitude,
            dropout,
            scaling,
            merged: false,
            enabled: true,
        }
    }
}

impl LoraLinear {
    /// The floor for running this LoRA/DoRA projection alone.
    pub(crate) fn bounds<const D: usize>(&self, input: &Tensor<D>) -> Bounds {
        let base_bounds = self.base.bounds(input);
        if self.merged || !self.enabled {
            return base_bounds;
        }

        let lora_a = self.lora_a.val();
        let lora_b = self.lora_b.val();
        let [d_input, rank] = lora_a.dims().map(|dim| dim as u64);
        let [_, d_output] = lora_b.dims().map(|dim| dim as u64);
        let rows: u64 = input.dims()[..D - 1]
            .iter()
            .map(|dim| *dim as u64)
            .product();

        Bounds {
            read: base_bounds.read
                + instrument::tensor_bytes(&lora_a)
                + instrument::tensor_bytes(&lora_b)
                + bounds::optional_parameter(&self.lora_magnitude),
            write: base_bounds.write,
            flops: base_bounds.flops + 2 * rows * (d_input * rank + rank * d_output),
            fp4_flops: 0,
        }
    }

    /// Applies the forward pass on the input tensor.
    ///
    /// # Shapes
    ///
    /// - input: `[..., d_input]`
    /// - output: `[..., d_output]`
    ///
    /// # Panics
    ///
    /// Panics if the last axis of `input` is not `d_input`.
    #[compute(bounds = Self::bounds)]
    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        let [d_input, d_output] = self.base.weight.shape().dims();
        assert_shape!(input, [.., d_input]);

        if self.merged || !self.enabled {
            return self.base.forward(input);
        }

        if let Some(magnitude) = &self.lora_magnitude {
            let base_weight = self.base.weight.val();
            let base_no_bias = linear(input.clone(), base_weight.clone(), None);
            let dropped = self.dropout.forward(input);
            let lora_a = self.lora_a.val();
            let lora_b = self.lora_b.val();
            let lora_out = linear(linear(dropped, lora_a.clone(), None), lora_b.clone(), None)
                .mul_scalar(self.scaling);
            let dir_out = base_no_bias + lora_out;

            let w_eff = base_weight + lora_a.matmul(lora_b).mul_scalar(self.scaling);
            let col_norm = column_norm(w_eff).detach();
            let mag_scale = magnitude.val() / col_norm;

            let mut broadcast_shape = [1usize; D];
            broadcast_shape[D - 1] = d_output;
            let mut out = dir_out * mag_scale.reshape(broadcast_shape);

            if let Some(bias) = &self.base.bias {
                out = out + bias.val().reshape(broadcast_shape);
            }
            return out;
        }

        let base_out = self.base.forward(input.clone());
        let dropped = self.dropout.forward(input);
        let lora_out = linear(linear(dropped, self.lora_a.val(), None), self.lora_b.val(), None);

        base_out + lora_out.mul_scalar(self.scaling)
    }

    /// Merges the low-rank adapter into `base.weight` for zero-overhead inference.
    /// Calling `merge` on an already merged layer is a no-op.
    pub fn merge(mut self) -> Self {
        if self.merged {
            return self;
        }
        let delta = self.delta_weight().detach();
        if let Some(magnitude) = &self.lora_magnitude {
            let mag = magnitude.val().detach();
            self.base.weight = self.base.weight.map(|w| {
                let w_eff = w + delta;
                let col_norm = column_norm(w_eff.clone());
                let scale = (mag / col_norm).unsqueeze_dim::<2>(0);
                w_eff * scale
            });
        } else {
            self.base.weight = self.base.weight.map(|w| w + delta);
        }
        self.merged = true;
        self
    }

    /// Subtracts the low-rank delta `(lora_a @ lora_b) * scaling` from `base.weight` to restore
    /// separate base and adapter weights. Calling `unmerge` on an unmerged layer is a no-op.
    ///
    /// # Panics
    ///
    /// Panics if DoRA (`use_dora`) is enabled, as weight-decomposed merging is not algebraically
    /// invertible without storing the original base weight.
    pub fn unmerge(mut self) -> Self {
        if !self.merged {
            return self;
        }
        if self.lora_magnitude.is_some() {
            panic!("unmerge is not supported when DoRA (use_dora) is enabled");
        }
        let delta = self.delta_weight().detach();
        self.base.weight = self.base.weight.map(|w| w - delta);
        self.merged = false;
        self
    }

    /// Merges the adapter into `base` and consumes `self`, returning the resulting [`Linear`] layer.
    pub fn into_linear(self) -> Linear {
        self.merge().base
    }

    /// Enables the low-rank adapter branch during unmerged `forward` passes.
    pub fn enable_adapter(&mut self) {
        self.enabled = true;
    }

    /// Disables the low-rank adapter branch during unmerged `forward` passes, running `base` only.
    pub fn disable_adapter(&mut self) {
        self.enabled = false;
    }

    /// Returns `true` if the adapter branch is currently enabled.
    pub fn is_adapter_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns `true` if the low-rank weights are currently merged into `base.weight`.
    pub fn is_merged(&self) -> bool {
        self.merged
    }

    /// Returns `true` if Weight-Decomposed LoRA (DoRA) is enabled.
    pub fn is_dora(&self) -> bool {
        self.lora_magnitude.is_some()
    }

    /// Returns the low-rank dimension `r`.
    pub fn rank(&self) -> usize {
        self.lora_a.shape().dims::<2>()[1]
    }

    /// Computes the scaled low-rank weight delta `(lora_a @ lora_b) * scaling`.
    pub fn delta_weight(&self) -> Tensor<2> {
        self.lora_a
            .val()
            .matmul(self.lora_b.val())
            .mul_scalar(self.scaling)
    }

    /// Returns the number of trainable adapter parameters (`lora_a`, `lora_b`, and `lora_magnitude` if DoRA).
    pub fn adapter_param_count(&self) -> usize {
        let [d_input, rank] = self.lora_a.shape().dims::<2>();
        let [_, d_output] = self.lora_b.shape().dims::<2>();
        let mag = if self.lora_magnitude.is_some() {
            d_output
        } else {
            0
        };
        d_input * rank + rank * d_output + mag
    }

    /// Returns the number of parameters in the base [`Linear`] layer.
    pub fn base_param_count(&self) -> usize {
        let [d_input, d_output] = self.base.weight.shape().dims::<2>();
        let bias = if self.base.bias.is_some() {
            d_output
        } else {
            0
        };
        d_input * d_output + bias
    }
}

impl ModuleDisplay for LoraLinear {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        let [d_input, d_output] = self.base.weight.shape().dims();
        let mut content = content
            .add("d_input", &d_input)
            .add("d_output", &d_output)
            .add("rank", &self.rank())
            .add("scaling", &self.scaling)
            .add("bias", &self.base.bias.is_some());

        if self.is_dora() {
            content = content.add("dora", &true);
        }
        if self.merged {
            content = content.add("merged", &true);
        }
        if !self.enabled {
            content = content.add("enabled", &false);
        }
        content.optional()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use burn::tensor::{Shape, Tolerance};

    #[test]
    fn init_starts_identical_to_base() {
        let device = Device::default();
        device.seed(0);

        let base = LinearConfig::new(4, 3).init(&device);
        let lora = LoraLinearConfig::new(4, 3, 2).init_from_linear(base.clone(), &device);

        let x1 = Tensor::<1>::from_data([1.0, 2.0, 3.0, 4.0], &device);
        let x2 = Tensor::<2>::from_data([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, -0.5]], &device);
        let x3 = Tensor::<3>::ones(Shape::new([2, 3, 4]), &device);

        lora.forward(x1.clone())
            .into_data()
            .assert_approx_eq::<f32>(&base.forward(x1).into_data(), Tolerance::default());
        lora.forward(x2.clone())
            .into_data()
            .assert_approx_eq::<f32>(&base.forward(x2).into_data(), Tolerance::default());
        lora.forward(x3.clone())
            .into_data()
            .assert_approx_eq::<f32>(&base.forward(x3).into_data(), Tolerance::default());
    }

    #[test]
    fn forward_standard_and_rslora_scaling() {
        let device = Device::default();
        let input = Tensor::<2>::ones(Shape::new([1, 2]), &device);

        let standard = LoraLinearConfig::new(2, 3, 4)
            .with_alpha(8.0)
            .with_bias(false)
            .with_base_initializer(Initializer::Constant { value: 2.0 })
            .with_lora_a_initializer(Initializer::Constant { value: 1.0 })
            .with_lora_b_initializer(Initializer::Constant { value: 1.0 })
            .init(&device);

        standard
            .forward(input.clone())
            .into_data()
            .assert_approx_eq::<f32>(
                &Tensor::<2>::from_data([[20.0, 20.0, 20.0]], &device).into_data(),
                Tolerance::default(),
            );

        let rslora = LoraLinearConfig::new(2, 3, 4)
            .with_alpha(8.0)
            .with_use_rslora(true)
            .with_bias(false)
            .with_base_initializer(Initializer::Constant { value: 2.0 })
            .with_lora_a_initializer(Initializer::Constant { value: 1.0 })
            .with_lora_b_initializer(Initializer::Constant { value: 1.0 })
            .init(&device);

        rslora.forward(input).into_data().assert_approx_eq::<f32>(
            &Tensor::<2>::from_data([[36.0, 36.0, 36.0]], &device).into_data(),
            Tolerance::default(),
        );
    }

    #[test]
    fn merge_unmerge_and_into_linear() {
        let device = Device::default();
        device.seed(42);

        let lora = LoraLinearConfig::new(4, 3, 2)
            .with_alpha(4.0)
            .with_lora_b_initializer(Initializer::Constant { value: 0.25 })
            .init(&device);

        let x = Tensor::<2>::from_data([[1.0, -2.0, 0.5, 3.0]], &device);
        let expected = lora.forward(x.clone()).into_data();
        let orig_weight = lora.base.weight.val().into_data();

        let merged = lora.merge();
        assert!(merged.is_merged());
        merged
            .forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());

        let merged_again = merged.merge();
        assert!(merged_again.is_merged());
        merged_again
            .forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());

        let unmerged = merged_again.unmerge();
        assert!(!unmerged.is_merged());
        unmerged
            .base
            .weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(&orig_weight, Tolerance::default());
        unmerged
            .forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());

        let unmerged_again = unmerged.unmerge();
        assert!(!unmerged_again.is_merged());

        let linear_only = unmerged_again.into_linear();
        linear_only
            .forward(x)
            .into_data()
            .assert_approx_eq::<f32>(&expected, Tolerance::default());
    }

    #[cfg(feature = "std")]
    #[test]
    fn autodiff_freezes_base_and_trains_lora() {
        let device = Device::default().autodiff();
        let lora = LoraLinearConfig::new(4, 3, 2)
            .with_lora_b_initializer(Initializer::Constant { value: 0.5 })
            .init(&device);

        assert!(!lora.base.weight.is_require_grad());
        assert!(!lora.base.bias.as_ref().unwrap().is_require_grad());
        assert!(lora.lora_a.is_require_grad());
        assert!(lora.lora_b.is_require_grad());

        let x = Tensor::<2>::ones(Shape::new([2, 4]), &device);
        let loss = lora.forward(x).sum();
        let grads = loss.backward();

        assert!(lora.lora_a.grad(&grads).is_some());
        assert!(lora.lora_b.grad(&grads).is_some());
        assert!(lora.base.weight.grad(&grads).is_none());
        assert!(lora.base.bias.as_ref().unwrap().grad(&grads).is_none());
    }

    #[cfg(feature = "std")]
    #[test]
    fn unfrozen_base_allows_base_gradients() {
        let device = Device::default().autodiff();
        let lora = LoraLinearConfig::new(4, 3, 2)
            .with_freeze_base(false)
            .init(&device);

        assert!(lora.base.weight.is_require_grad());
        assert!(lora.base.bias.as_ref().unwrap().is_require_grad());
    }

    #[test]
    #[should_panic(expected = "LoRA rank must be greater than 0")]
    fn invalid_rank_panics() {
        let device = Device::default();
        let _ = LoraLinearConfig::new(4, 3, 0).init(&device);
    }

    #[test]
    #[should_panic(expected = "does not match expected")]
    fn mismatched_base_shape_panics() {
        let device = Device::default();
        let base = LinearConfig::new(5, 3).init(&device);
        let _ = LoraLinearConfig::new(4, 3, 2).init_from_linear(base, &device);
    }

    #[test]
    #[should_panic(expected = "assert_shape!(input, [.., d_input]): axis 1 expected 4, got 3")]
    fn input_d_input_must_match() {
        let device = Device::default();
        let lora = LoraLinearConfig::new(4, 2, 2).init(&device);
        let _ = lora.forward(Tensor::<2>::zeros([1, 3], &device));
    }

    #[test]
    fn display_format() {
        let device = Device::default();
        let lora = LoraLinearConfig::new(4, 3, 2)
            .with_alpha(8.0)
            .with_use_dora(true)
            .init(&device);
        let formatted = format!("{lora}");

        assert!(formatted.contains("d_input: 4"));
        assert!(formatted.contains("d_output: 3"));
        assert!(formatted.contains("rank: 2"));
        assert!(formatted.contains("scaling: 4"));
        assert!(formatted.contains("dora: true"));
    }

    #[test]
    fn dora_init_starts_identical_to_base() {
        let device = Device::default();
        device.seed(7);

        let tol = Tolerance::default().set_relative(1e-4);

        for bias in [false, true] {
            let base = LinearConfig::new(4, 3).with_bias(bias).init(&device);
            let dora = LoraLinearConfig::new(4, 3, 2)
                .with_use_dora(true)
                .init_from_linear(base.clone(), &device);

            assert!(dora.is_dora());

            let x1 = Tensor::<1>::from_data([1.0, 2.0, 3.0, 4.0], &device);
            let x2 =
                Tensor::<2>::from_data([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, -0.5]], &device);
            let x3 = Tensor::<3>::ones(Shape::new([2, 3, 4]), &device);

            dora.forward(x1.clone())
                .into_data()
                .assert_approx_eq::<f32>(&base.forward(x1).into_data(), tol);
            dora.forward(x2.clone())
                .into_data()
                .assert_approx_eq::<f32>(&base.forward(x2).into_data(), tol);
            dora.forward(x3.clone())
                .into_data()
                .assert_approx_eq::<f32>(&base.forward(x3).into_data(), tol);
        }
    }

    #[test]
    fn dora_merge_and_into_linear_match_forward() {
        let device = Device::default();
        device.seed(11);

        let dora = LoraLinearConfig::new(4, 3, 2)
            .with_alpha(4.0)
            .with_use_dora(true)
            .with_lora_b_initializer(Initializer::Constant { value: 0.25 })
            .init(&device);

        let x = Tensor::<2>::from_data([[1.0, -2.0, 0.5, 3.0]], &device);
        let expected = dora.forward(x.clone()).into_data();
        let tol = Tolerance::default().set_relative(1e-4);

        let merged = dora.merge();
        assert!(merged.is_merged());
        merged
            .forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&expected, tol);

        let linear_only = merged.into_linear();
        linear_only
            .forward(x)
            .into_data()
            .assert_approx_eq::<f32>(&expected, tol);
    }

    #[cfg(feature = "std")]
    #[test]
    fn dora_autodiff_trains_lora_and_magnitude_only() {
        let device = Device::default().autodiff();
        let dora = LoraLinearConfig::new(4, 3, 2)
            .with_use_dora(true)
            .with_lora_b_initializer(Initializer::Constant { value: 0.5 })
            .init(&device);

        assert!(!dora.base.weight.is_require_grad());
        assert!(!dora.base.bias.as_ref().unwrap().is_require_grad());
        assert!(dora.lora_a.is_require_grad());
        assert!(dora.lora_b.is_require_grad());
        assert!(dora.lora_magnitude.as_ref().unwrap().is_require_grad());

        let x = Tensor::<2>::ones(Shape::new([2, 4]), &device);
        let loss = dora.forward(x).sum();
        let grads = loss.backward();

        assert!(dora.lora_a.grad(&grads).is_some());
        assert!(dora.lora_b.grad(&grads).is_some());
        assert!(dora.lora_magnitude.as_ref().unwrap().grad(&grads).is_some());
        assert!(dora.base.weight.grad(&grads).is_none());
        assert!(dora.base.bias.as_ref().unwrap().grad(&grads).is_none());
    }

    #[test]
    #[should_panic(expected = "unmerge is not supported when DoRA")]
    fn dora_unmerge_panics() {
        let device = Device::default();
        let dora = LoraLinearConfig::new(4, 3, 2)
            .with_use_dora(true)
            .init(&device);
        let _ = dora.merge().unmerge();
    }

    #[test]
    fn adapter_enable_disable_toggles_delta() {
        let device = Device::default();
        device.seed(5);

        let mut lora = LoraLinearConfig::new(4, 3, 2)
            .with_lora_b_initializer(Initializer::Constant { value: 0.5 })
            .init(&device);

        let x = Tensor::<2>::from_data([[1.0, 2.0, -1.0, 0.5]], &device);
        let adapted = lora.forward(x.clone()).into_data();
        let base_only = lora.base.forward(x.clone()).into_data();

        lora.disable_adapter();
        assert!(!lora.is_adapter_enabled());
        lora.forward(x.clone())
            .into_data()
            .assert_approx_eq::<f32>(&base_only, Tolerance::default());

        lora.enable_adapter();
        assert!(lora.is_adapter_enabled());
        lora.forward(x)
            .into_data()
            .assert_approx_eq::<f32>(&adapted, Tolerance::default());
    }

    #[test]
    fn delta_weight_and_param_counts() {
        let device = Device::default();
        let lora = LoraLinearConfig::new(4, 3, 2)
            .with_alpha(4.0)
            .with_lora_a_initializer(Initializer::Constant { value: 1.0 })
            .with_lora_b_initializer(Initializer::Constant { value: 0.5 })
            .init(&device);

        // scaling = 4.0 / 2 = 2.0; A @ B has all entries = 2 * (1.0 * 0.5) = 1.0; * 2.0 = 2.0
        let delta = lora.delta_weight();
        assert_eq!(delta.shape().dims::<2>(), [4, 3]);
        delta.into_data().assert_approx_eq::<f32>(
            &Tensor::<2>::full(Shape::new([4, 3]), 2.0, &device).into_data(),
            Tolerance::default(),
        );
        assert_eq!(lora.adapter_param_count(), 4 * 2 + 2 * 3);
        assert_eq!(lora.base_param_count(), 4 * 3 + 3);

        let dora = LoraLinearConfig::new(4, 3, 2)
            .with_use_dora(true)
            .with_bias(false)
            .init(&device);
        assert_eq!(dora.adapter_param_count(), 4 * 2 + 2 * 3 + 3);
        assert_eq!(dora.base_param_count(), 4 * 3);
    }

    #[cfg(feature = "std")]
    #[test]
    fn lora_declares_its_floor() {
        let device = Device::default();
        let lora = LoraLinearConfig::new(3, 4, 2).init(&device);
        let input = Tensor::<3>::zeros([2, 5, 3], &device);

        let recorded = crate::recording::recorded(|| {
            lora.forward(input.clone());
        });

        assert_eq!(recorded.lines(), ["lora linear", "  linear"]);
        assert_eq!(
            recorded.declared("lora linear"),
            Some(Bounds {
                read: (2 * 5 * 3 + 3 * 4 + 4 + 3 * 2 + 2 * 4) * 4,
                write: 2 * 5 * 4 * 4,
                flops: 2 * 2 * 5 * (3 * 4 + 3 * 2 + 2 * 4),
                fp4_flops: 0,
            })
        );

        let merged = lora.merge();
        let recorded_merged = crate::recording::recorded(|| {
            merged.forward(input);
        });
        assert_eq!(
            recorded_merged.declared("lora linear"),
            Some(Bounds {
                read: (2 * 5 * 3 + 3 * 4 + 4) * 4,
                write: 2 * 5 * 4 * 4,
                flops: 2 * 2 * 5 * 3 * 4,
                fp4_flops: 0,
            })
        );
    }
}
