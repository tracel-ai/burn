use burn_core as burn;

use burn::config::Config;
use burn::module::{Content, DisplaySettings, Module, ModuleDisplay};
use burn::tensor::Tensor;

use super::Reduction;

/// Constant `0.5 * ln(2 * pi)`, added when `full` is enabled. Hardcoded to keep this `no_std`.
const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;

/// Configuration to create a [Gaussian NLL loss](GaussianNLLLoss) using the
/// [init function](GaussianNLLLossConfig::init).
#[derive(Config, Debug)]
pub struct GaussianNLLLossConfig {
    /// Value used to clamp `var` for stability. Default: `1e-6`.
    #[config(default = 1e-6)]
    pub eps: f64,
    /// Whether to include the constant term `0.5 * ln(2 * pi)`. Default: `false`.
    #[config(default = false)]
    pub full: bool,
}

impl GaussianNLLLossConfig {
    /// Initialize [Gaussian NLL loss](GaussianNLLLoss).
    pub fn init(&self) -> GaussianNLLLoss {
        GaussianNLLLoss {
            eps: self.eps,
            full: self.full,
        }
    }
}

/// Negative log likelihood loss for a Gaussian target with predicted mean and variance,
/// following
/// [`torch.nn.GaussianNLLLoss`](https://pytorch.org/docs/stable/generated/torch.nn.GaussianNLLLoss.html).
///
/// For each element, with `var` clamped to at least `eps`, the loss is
///
/// ```text
/// L = 0.5 * (log(var) + (input - target)^2 / var)   (+ 0.5 * log(2 * pi) if `full`)
/// ```
///
/// `input` is the predicted mean and `var` the predicted (positive) variance. The clamp changes
/// only the value of `var`: its gradient is not blocked, as in PyTorch.
#[derive(Module, Debug)]
#[module(custom_display)]
pub struct GaussianNLLLoss {
    /// Value used to clamp `var` for stability.
    pub eps: f64,
    /// Whether to include the constant term `0.5 * ln(2 * pi)`.
    pub full: bool,
}

impl ModuleDisplay for GaussianNLLLoss {
    fn custom_settings(&self) -> Option<DisplaySettings> {
        DisplaySettings::new()
            .with_new_line_after_attribute(false)
            .optional()
    }

    fn custom_content(&self, content: Content) -> Option<Content> {
        content
            .add("eps", &self.eps)
            .add("full", &self.full)
            .optional()
    }
}

impl GaussianNLLLoss {
    /// Compute the loss element-wise, then reduce to a single value.
    ///
    /// `Reduction::Auto` behaves as `Reduction::Mean`.
    ///
    /// # Shapes
    ///
    /// - input:  `[...dims]` (predicted mean)
    /// - target: `[...dims]`
    /// - var:    `[...dims]` (predicted variance, positive)
    /// - output: `[1]`
    pub fn forward<const D: usize>(
        &self,
        input: Tensor<D>,
        target: Tensor<D>,
        var: Tensor<D>,
        reduction: Reduction,
    ) -> Tensor<1> {
        let loss = self.forward_no_reduction(input, target, var);
        match reduction {
            Reduction::Mean | Reduction::Auto => loss.mean(),
            Reduction::Sum => loss.sum(),
            other => panic!("{other:?} reduction is not supported"),
        }
    }

    /// Compute the loss element-wise.
    ///
    /// # Shapes
    ///
    /// - input:  `[...dims]` (predicted mean)
    /// - target: `[...dims]`
    /// - var:    `[...dims]` (predicted variance, positive)
    /// - output: `[...dims]`
    ///
    /// # Panics
    ///
    /// In debug builds, panics if any variance entry is negative or NaN. Zero and small positive
    /// variances are still clamped to `eps`.
    pub fn forward_no_reduction<const D: usize>(
        &self,
        input: Tensor<D>,
        target: Tensor<D>,
        var: Tensor<D>,
    ) -> Tensor<D> {
        // Negative variance is invalid. Value checks require a synchronous readback, so keep
        // them debug-only; zero and small positive variances are clamped below as before.
        debug_assert!(
            var.clone()
                .greater_equal_scalar(0.0)
                .all()
                .into_scalar::<bool>(),
            "GaussianNLLLoss expects non-negative variance."
        );

        // Clamp the variance for numerical stability. As in PyTorch, the clamp only changes the
        // value: the gradient still reaches a variance below `eps`, so it can grow back. The
        // correction is zero from `eps` up, so an infinite variance stays infinite.
        let var = var.clone() - var.sub_scalar(self.eps).clamp_max(0.0).detach();

        // 0.5 * (log(var) + (input - target)^2 / var)
        let squared_error = (input - target).square();
        let loss = var
            .clone()
            .log()
            .add(squared_error.div(var))
            .mul_scalar(0.5);

        if self.full {
            loss.add_scalar(HALF_LN_TWO_PI)
        } else {
            loss
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use burn::tensor::Tolerance;
    type FT = f32;

    #[test]
    fn test_gaussian_nll_loss() {
        let device = Default::default();
        let input = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([1.5, 1.0]), &device);
        let var = Tensor::<1>::from_data(TensorData::from([0.5, 1.0]), &device);

        let loss = GaussianNLLLossConfig::new().init();

        let no_reduction = loss.forward_no_reduction(input.clone(), target.clone(), var.clone());
        let mean = loss.forward(input.clone(), target.clone(), var.clone(), Reduction::Mean);
        let sum = loss.forward(input, target, var, Reduction::Sum);

        // 0.5 * (log(var) + (input - target)^2 / var); reference from PyTorch.
        let expected = TensorData::from([-0.096574, 0.5]);
        no_reduction
            .into_data()
            .assert_approx_eq::<FT>(&expected, Tolerance::default());

        mean.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.201713]), Tolerance::default());
        sum.into_data()
            .assert_approx_eq::<FT>(&TensorData::from([0.403426]), Tolerance::default());
    }

    #[test]
    fn test_gaussian_nll_loss_full() {
        let device = Default::default();
        let input = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([1.5, 1.0]), &device);
        let var = Tensor::<1>::from_data(TensorData::from([0.5, 1.0]), &device);

        let loss = GaussianNLLLossConfig::new().with_full(true).init();
        let no_reduction = loss.forward_no_reduction(input, target, var);

        // base + 0.5 * ln(2 * pi); reference from PyTorch.
        let expected = TensorData::from([0.822365, 1.418939]);
        no_reduction
            .into_data()
            .assert_approx_eq::<FT>(&expected, Tolerance::default());
    }

    #[test]
    fn test_gaussian_nll_loss_clamps_var_to_eps() {
        let device = Default::default();
        let input = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([1.5, 1.0]), &device);

        let loss = GaussianNLLLossConfig::new().init(); // eps = 1e-6

        // A variance below eps must be clamped up to eps,
        let var_below = Tensor::<1>::from_data(TensorData::from([1e-8, 1e-8]), &device);
        // so the loss must equal that computed with var == eps directly.
        let var_eps = Tensor::<1>::from_data(TensorData::from([1e-6, 1e-6]), &device);

        let clamped = loss.forward_no_reduction(input.clone(), target.clone(), var_below);
        let at_eps = loss.forward_no_reduction(input, target, var_eps);

        clamped
            .into_data()
            .assert_approx_eq::<FT>(&at_eps.into_data(), Tolerance::default());
    }

    #[test]
    fn variance_below_eps_still_gets_a_gradient() {
        use burn::tensor::Device;
        let device = Device::default().autodiff();
        let input = Tensor::<1>::from_data(TensorData::from([0.0, 1.0, 2.0, 0.5]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([0.5, 1.0, 0.0, 0.5]), &device);
        let var =
            Tensor::<1>::from_data(TensorData::from([1e-8, 0.5, 2.0, 0.0]), &device).require_grad();

        let loss = GaussianNLLLossConfig::new().init(); // eps = 1e-6
        let loss = loss.forward_no_reduction(input, target, var.clone());
        let grads = loss.clone().sum().backward();

        // Expected values from PyTorch's `gaussian_nll_loss(..., eps=1e-6, reduction="none")`,
        // which clamps the variance without blocking its gradient.
        loss.into_data().assert_approx_eq::<FT>(
            &TensorData::from([124993.09, -0.34657359, 1.3465736, -6.9077554]),
            Tolerance::relative(1e-4),
        );
        var.grad(&grads)
            .unwrap()
            .into_data()
            .assert_approx_eq::<FT>(
                &TensorData::from([-1.249995e11, 1.0, -0.25, 500000.0]),
                Tolerance::relative(1e-4),
            );
    }

    #[test]
    fn infinite_variance_gives_an_infinite_loss() {
        use burn::tensor::Device;
        let device = Device::default().autodiff();
        let input = Tensor::<1>::from_data(TensorData::from([1.0]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([0.0]), &device);
        let var = Tensor::<1>::from_data(TensorData::from([f32::INFINITY]), &device).require_grad();

        let loss = GaussianNLLLossConfig::new().init();
        let loss = loss.forward_no_reduction(input, target, var.clone());
        let grads = loss.clone().sum().backward();

        // PyTorch's `gaussian_nll_loss` gives `inf` with a zero variance gradient here.
        let value = loss.into_data().try_to_vec::<f32>().unwrap()[0];
        assert!(
            value.is_infinite() && value > 0.0,
            "expected +inf, got {value}"
        );
        let grad = var
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert_eq!(grad, 0.0);
    }

    #[test]
    fn zero_variance_clamps_to_eps_without_panicking() {
        let device = Default::default();
        let input = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([1.5, 1.0]), &device);

        let loss = GaussianNLLLossConfig::new().init(); // eps = 1e-6

        // Zero variance is valid and must not trip the debug-only check; it clamps to `eps`.
        let var_zero = Tensor::<1>::from_data(TensorData::from([0.0, 0.0]), &device);
        let var_eps = Tensor::<1>::from_data(TensorData::from([1e-6, 1e-6]), &device);

        let at_zero = loss.forward_no_reduction(input.clone(), target.clone(), var_zero);
        let at_eps = loss.forward_no_reduction(input, target, var_eps);

        at_zero
            .into_data()
            .assert_approx_eq::<FT>(&at_eps.into_data(), Tolerance::default());
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "GaussianNLLLoss expects non-negative variance.")]
    fn negative_variance_should_panic_in_debug() {
        let device = Default::default();
        let input = Tensor::<1>::from_data(TensorData::from([1.0, 2.0]), &device);
        let target = Tensor::<1>::from_data(TensorData::from([1.5, 1.0]), &device);
        let var = Tensor::<1>::from_data(TensorData::from([-1.0, -0.5]), &device);

        let loss = GaussianNLLLossConfig::new().init();
        let _ = loss.forward_no_reduction(input, target, var);
    }

    #[test]
    fn display() {
        let config = GaussianNLLLossConfig::new().with_eps(0.5);
        let loss = config.init();

        assert_eq!(
            alloc::format!("{loss}"),
            "GaussianNLLLoss {eps: 0.5, full: false}"
        );
    }
}
