use super::{Param, Reparameterization};
use crate as burn;
use crate::module::Module;
use burn_tensor::{DType, FloatDType, Tensor};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float as _;

/// A DoRA (Weight-Decomposed Low-Rank Adaptation) adapter attached to a frozen weight
/// [parameter](Param).
///
/// When present on a `Param<Tensor<2>>`, the parameter materializes its effective value as:
/// `(magnitude / ||base + scale * (a @ b)||_2) * (base + scale * (a @ b))`,
/// where `||·||_2` is computed along `norm_dim` with a detached denominator (per Liu et al., 2024).
#[derive(Debug, Module)]
pub struct DoraAdapter {
    /// Down-projection factor with shape `[d_in, rank]` (trainable).
    pub a: Param<Tensor<2>>,
    /// Up-projection factor with shape `[rank, d_out]` (trainable).
    pub b: Param<Tensor<2>>,
    /// Trainable magnitude vector along the output axis.
    pub magnitude: Param<Tensor<1>>,
    /// Scaling factor applied to the low-rank product, typically `alpha / rank` or
    /// `alpha / sqrt(rank)`.
    pub scale: f64,
    /// Reduction axis along which L2 norms are computed (`0` for `[d_in, d_out]` weights such as
    /// row-major `Linear`, yielding a `[d_out]` magnitude vector; `1` for `[d_out, d_in]` weights,
    /// yielding a `[d_out]` magnitude vector).
    pub norm_dim: usize,
    /// Numerical stability epsilon added inside `sqrt`.
    pub eps: f64,
}

/// Computes the L2 norm of `weight` along `norm_dim` in F32 precision for numerical stability,
/// casting back to `weight`'s float dtype if needed.
pub(crate) fn weight_norm(weight: &Tensor<2>, norm_dim: usize, eps: f64) -> Tensor<1> {
    let orig_dtype = weight.dtype();
    let w_f32 = if orig_dtype != DType::F32 {
        weight.clone().cast(FloatDType::F32)
    } else {
        weight.clone()
    };

    let norm = w_f32
        .powf_scalar(2.0)
        .sum_dim(norm_dim)
        .squeeze_dim::<1>(norm_dim)
        .add_scalar(eps)
        .sqrt();

    if orig_dtype != DType::F32 && orig_dtype.is_float() {
        norm.cast(FloatDType::from(orig_dtype))
    } else {
        norm
    }
}

impl Reparameterization for DoraAdapter {
    const NAME: &'static str = "dora";

    fn apply<const D: usize>(&self, base: Tensor<D>) -> Tensor<D> {
        let orig_shape = base.shape();
        let delta = self.delta();
        let base_2d: Tensor<2> = base.reshape(delta.shape());

        let base_2d = if base_2d.dtype().is_float() && base_2d.dtype() != delta.dtype() {
            base_2d.cast(delta.dtype())
        } else {
            base_2d
        };

        let adapted = base_2d + delta;
        let norm = weight_norm(&adapted, self.norm_dim, self.eps).detach();

        let mag = self.magnitude.val();
        let mag = if mag.dtype() != adapted.dtype() && adapted.dtype().is_float() {
            mag.cast(FloatDType::from(adapted.dtype()))
        } else {
            mag
        };

        let scale = (mag / norm).unsqueeze_dim::<2>(self.norm_dim);
        (adapted * scale).reshape(orig_shape)
    }
}

impl DoraAdapter {
    /// Compute the low-rank delta `scale * (a @ b)` with shape `[d_in, d_out]`.
    pub fn delta(&self) -> Tensor<2> {
        self.a.val().matmul(self.b.val()).mul_scalar(self.scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_device;
    use burn_tensor::Tolerance;

    #[test]
    fn apply_casts_a_dense_base_to_the_factor_dtype() {
        let device = test_device();
        let base = Tensor::<2>::ones([4, 4], (&device, DType::F32));
        let mag = Tensor::<1>::ones([4], (&device, DType::F16));
        let adapter = DoraAdapter {
            a: Param::from_tensor(Tensor::<2>::ones([4, 2], (&device, DType::F16))),
            b: Param::from_tensor(Tensor::<2>::zeros([2, 4], (&device, DType::F16))),
            magnitude: Param::from_tensor(mag),
            scale: 1.0,
            norm_dim: 0,
            eps: 1e-8,
        };

        let materialized = adapter.apply(base);

        assert_eq!(materialized.dtype(), DType::F16);
    }

    #[test]
    fn apply_supports_both_norm_dims() {
        let device = test_device();
        // Base [[3, 0], [0, 4]]:
        // - norm_dim = 0 (col norms): [3, 4]
        // - norm_dim = 1 (row norms): [3, 4]
        let base = Tensor::<2>::from_data([[3.0, 0.0], [0.0, 4.0]], &device);
        let a = Tensor::<2>::zeros([2, 1], &device);
        let b = Tensor::<2>::zeros([1, 2], &device);
        let mag = Tensor::<1>::from_data([6.0, 8.0], &device);

        let adapter_dim0 = DoraAdapter {
            a: Param::from_tensor(a.clone()),
            b: Param::from_tensor(b.clone()),
            magnitude: Param::from_tensor(mag.clone()),
            scale: 1.0,
            norm_dim: 0,
            eps: 1e-8,
        };
        adapter_dim0
            .apply(base.clone())
            .into_data()
            .assert_approx_eq::<f32>(
                &Tensor::<2>::from_data([[6.0, 0.0], [0.0, 8.0]], &device).into_data(),
                Tolerance::default().set_relative(1e-4),
            );

        let adapter_dim1 = DoraAdapter {
            a: Param::from_tensor(a),
            b: Param::from_tensor(b),
            magnitude: Param::from_tensor(mag),
            scale: 1.0,
            norm_dim: 1,
            eps: 1e-8,
        };
        adapter_dim1
            .apply(base)
            .into_data()
            .assert_approx_eq::<f32>(
                &Tensor::<2>::from_data([[6.0, 0.0], [0.0, 8.0]], &device).into_data(),
                Tolerance::default().set_relative(1e-4),
            );
    }

    #[test]
    fn apply_with_nonzero_delta_matches_dora_formula() {
        let device = test_device();
        // Base [[1, 0], [0, 2]] + 0.5 * ([[1], [0]] @ [[3, 0]]) = [[2.5, 0], [0, 2]]
        // Column norms (norm_dim = 0): [2.5, 2.0]
        // With magnitude = [5.0, 6.0]:
        // scale = [5.0 / 2.5, 6.0 / 2.0] = [2.0, 3.0]
        // Output = [[5.0, 0.0], [0.0, 6.0]]
        let base = Tensor::<2>::from_data([[1.0, 0.0], [0.0, 2.0]], &device);
        let a = Tensor::<2>::from_data([[1.0], [0.0]], &device);
        let b = Tensor::<2>::from_data([[3.0, 0.0]], &device);
        let mag = Tensor::<1>::from_data([5.0, 6.0], &device);

        let adapter = DoraAdapter {
            a: Param::from_tensor(a),
            b: Param::from_tensor(b),
            magnitude: Param::from_tensor(mag),
            scale: 0.5,
            norm_dim: 0,
            eps: 1e-8,
        };

        adapter.apply(base).into_data().assert_approx_eq::<f32>(
            &Tensor::<2>::from_data([[5.0, 0.0], [0.0, 6.0]], &device).into_data(),
            Tolerance::default().set_relative(1e-4),
        );
    }
}
