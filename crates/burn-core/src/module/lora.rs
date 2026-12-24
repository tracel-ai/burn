use burn_tensor::{Distribution, FloatDType, Tensor};

use crate::module::{
    DoraAdapter, LoraAdapter, Param, ParamGroup, Quantizer, Reparameterizer, weight_norm,
};

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float as _;

/// A [`Reparameterizer`] that attaches LoRA adapters to 2-D weight parameters.
///
/// It is applied via [`Module::apply_lora`](crate::module::Module::apply_lora).
///
/// All existing floating-point parameters are frozen. Matching rank-2 parameters receive
/// trainable LoRA [adapter](LoraAdapter)s; other parameters remain frozen without adapters. No
/// model or layer code needs to change—the same `Linear` (and any other module) keeps working, now
/// producing `base + scale * (a @ b)` for adapted weights.
///
/// Module-owned control flags are left unchanged. Apply [`Module::freeze`](crate::module::Module::freeze)
/// before LoRA if dropout, batch normalization running statistics and other training behavior in
/// the base module should also be disabled.
///
/// # Training state
///
/// [`Module::unfreeze`](crate::module::Module::unfreeze) and `set_require_grad(true)` deliberately
/// enable every dense parameter, including LoRA bases, and therefore switch to full fine-tuning.
/// To enable everything except the LoRA bases, retain a [`ParamGroup`] containing their exact
/// paths or IDs and call
/// `unfreeze_group(ParamGroup::all().exclude(lora_base_group))`.
///
/// ```
/// use burn_core::module::{Lora, Module, ParamGroup};
///
/// # fn configure<M: Module>(model: M) -> M {
/// let lora_bases = ParamGroup::from_paths(vec![
///     "encoder.weight",
///     "decoder.weight",
/// ]);
///
/// model
///     .apply_lora(Lora::new(2, 4.0).set_param_group(lora_bases.clone()))
///     .unfreeze_group(ParamGroup::all().exclude(lora_bases))
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Lora {
    /// Rank of the low-rank decomposition. Must be greater than zero.
    pub rank: usize,
    /// Scaling numerator; the adapter contribution is scaled by `alpha / rank`.
    pub alpha: f64,
    /// Standard deviation used to initialize the `A` factor. Defaults to `1 / rank`.
    pub init_std: Option<f64>,
    /// Whether to use Rank-Stabilized LoRA scaling (`alpha / sqrt(rank)`) instead of
    /// `alpha / rank`.
    pub rslora: bool,
    /// Precision the factors are built at. Defaults to the base weight's own
    /// float dtype; a *quantized* base has none, so a model that computes in
    /// half precision over a packed base must say so here — the factors meet
    /// its activations and gradients in elementwise ops that do not promote.
    pub dtype: Option<FloatDType>,
    /// The parameter group on which to apply the LoRA.
    pub param_group: ParamGroup,
}

impl Lora {
    /// Create a new LoRA reparameterizer with the given rank and alpha.
    ///
    /// # Panics
    ///
    /// Panics if `rank` is zero.
    pub fn new(rank: usize, alpha: f64) -> Self {
        Self::assert_valid_rank(rank);
        Self {
            rank,
            alpha,
            init_std: None,
            rslora: false,
            dtype: None,
            param_group: ParamGroup::all(),
        }
    }

    /// Enable or disable Rank-Stabilized LoRA scaling (`alpha / sqrt(rank)`).
    pub fn set_rslora(mut self, rslora: bool) -> Self {
        self.rslora = rslora;
        self
    }

    pub(crate) fn scale(&self) -> f64 {
        if self.rslora {
            self.alpha / (self.rank as f64).sqrt()
        } else {
            self.alpha / self.rank as f64
        }
    }

    fn assert_valid_rank(rank: usize) {
        assert!(rank > 0, "LoRA rank must be greater than 0, got {rank}");
    }

    /// Set the parameter group on which to apply LoRA adapters.
    pub fn set_param_group(mut self, group: ParamGroup) -> Self {
        self.param_group = group;
        self
    }

    /// Set the precision the adapter factors are built at.
    pub fn set_dtype(mut self, dtype: FloatDType) -> Self {
        self.dtype = Some(dtype);
        self
    }
}

impl Reparameterizer for Lora {
    type Reparam = LoraAdapter;

    fn reparameterize<const D: usize>(
        &mut self,
        path: &str,
        param: Param<Tensor<D>>,
    ) -> (Param<Tensor<D>>, Option<Self::Reparam>) {
        Self::assert_valid_rank(self.rank);

        // LoRA only adapts 2-D weight matrices. Every other base parameter is frozen too, so that
        // only the adapter factors are trained (the canonical LoRA fine-tuning contract).
        if D != 2 {
            return (param.set_require_grad(false), None);
        }

        let rank = self.rank;
        let id = param.id;
        let tensor = param.base();
        let device = tensor.device();
        let dims = tensor.dims();
        let (d_in, d_out) = (dims[0], dims[1]);
        // The factors compose with the base in `base + scale * (a @ b)`, so they
        // are built at the base's precision: a half-precision checkpoint would
        // otherwise get f32 adapters and fail that op on any backend that does
        // not promote silently. A *quantized* base is dequantized before it
        // composes, so its packed dtype says nothing about theirs — there the
        // configured `dtype` is the only source, and without one they stay at
        // the default.
        let base_dtype = tensor.dtype();
        let dtype = self
            .dtype
            .or_else(|| base_dtype.is_float().then(|| FloatDType::from(base_dtype)));

        // Freeze the base weight; only the adapter factors will be trained.
        let base = param.set_require_grad(false);

        if self.param_group.matches(&id, Some(path)) {
            // Standard LoRA init: A ~ N(0, std) and B = 0, so the initial delta (and the model output)
            // is unchanged when the adapter is first attached.
            //
            // Built under a persistent-allocation window, as `Param::from_data` places its
            // value: the factors are parameters, alive as long as the module they attach to,
            // and this is the code that knows it. A caller sizing or capping the dynamic
            // pools around a prepared model must not find its trainable weights living there.
            let std = self.init_std.unwrap_or(1.0 / rank as f64);
            let (a, b) = device.memory_persistent_allocations((), |_| {
                let a = Tensor::<2>::random([d_in, rank], Distribution::Normal(0.0, std), &device);
                let b = Tensor::<2>::zeros([rank, d_out], &device);
                match dtype {
                    Some(dtype) => (a.cast(dtype), b.cast(dtype)),
                    None => (a, b),
                }
            });

            let adapter = LoraAdapter {
                a: Param::from_tensor(a),
                b: Param::from_tensor(b),
                scale: self.scale(),
            };

            return (base, Some(adapter));
        }

        (base, None)
    }
}

/// A [`Reparameterizer`] implementing QLoRA: it quantizes the (frozen) base weights and
/// attaches full-precision trainable LoRA adapters to 2-D weights.
///
/// It is applied via [`Module::apply_qlora`](crate::module::Module::apply_qlora).
///
/// The quantized base is kept at rest in its low-bit representation; the adapter contribution is
/// added on top during the forward pass (the base is dequantized on the fly when composed).
/// Module-owned control flags are left unchanged, as with [`Lora`].
///
/// # Memory limitations
///
/// QLoRA reduces stored base-weight memory and trains only the adapter factors, but still
/// composes a dense effective weight as `dequantize(base) + scale * (a @ b)`. For a linear
/// projection whose input requires gradients, autodiff retains that dense weight for backward
/// and computes a full weight-shaped gradient before propagating into the factors. Peak training
/// memory can therefore be substantially higher than the packed weights and adapters alone suggest.
/// Fusion can avoid a separate dequantized base allocation, but does not eliminate all of these
/// dense intermediates.
///
/// [`Module::valid`](crate::module::Module::valid) preserves the packed base and adapters.
/// Explicitly calling [`Module::materialize`](crate::module::Module::materialize) merges them
/// into dense weights; requantization must be requested separately.
pub struct QLora {
    lora: Lora,
    quantizer: Quantizer,
}

impl QLora {
    /// Create a new QLoRA reparameterizer from LoRA settings and a quantizer.
    pub fn new(lora: Lora, quantizer: Quantizer) -> Self {
        Self { lora, quantizer }
    }
}

impl Reparameterizer for QLora {
    type Reparam = LoraAdapter;

    fn reparameterize<const D: usize>(
        &mut self,
        path: &str,
        param: Param<Tensor<D>>,
    ) -> (Param<Tensor<D>>, Option<Self::Reparam>) {
        // Quantize the frozen base weight first, then attach a trainable adapter to 2-D weights.
        let param = self.quantizer.map_float_at_path(param, path);
        self.lora.reparameterize(path, param)
    }
}

/// A [`Reparameterizer`] that attaches DoRA (Weight-Decomposed LoRA) adapters to 2-D weight
/// parameters.
///
/// It is applied via [`Module::apply_dora`](crate::module::Module::apply_dora).
#[derive(Debug, Clone)]
pub struct Dora {
    /// Underlying LoRA configuration (rank, alpha, rslora, init_std, dtype, param_group).
    pub lora: Lora,
    /// Reduction axis along which L2 norms are computed (`0` for `[d_in, d_out]` weights such as
    /// row-major `Linear`, yielding a `[d_out]` magnitude vector; `1` for `[d_out, d_in]` weights,
    /// yielding a `[d_out]` magnitude vector).
    pub norm_dim: usize,
    /// Numerical stability epsilon added inside `sqrt`.
    pub eps: f64,
}

impl Dora {
    /// Create a new DoRA reparameterizer from a [`Lora`] configuration.
    pub fn new(lora: Lora) -> Self {
        Self {
            lora,
            norm_dim: 0,
            eps: 1e-8,
        }
    }

    /// Set the axis along which weight norms are computed (`0` or `1`).
    ///
    /// # Panics
    ///
    /// Panics if `norm_dim >= 2`.
    pub fn set_norm_dim(mut self, norm_dim: usize) -> Self {
        assert!(norm_dim < 2, "DoRA norm_dim must be 0 or 1, got {norm_dim}");
        self.norm_dim = norm_dim;
        self
    }

    /// Set the numerical stability epsilon added inside `sqrt`.
    ///
    /// # Panics
    ///
    /// Panics if `eps <= 0.0` or not finite.
    pub fn set_eps(mut self, eps: f64) -> Self {
        assert!(
            eps > 0.0 && eps.is_finite(),
            "DoRA eps must be positive and finite, got {eps}"
        );
        self.eps = eps;
        self
    }
}

impl Reparameterizer for Dora {
    type Reparam = DoraAdapter;

    fn reparameterize<const D: usize>(
        &mut self,
        path: &str,
        param: Param<Tensor<D>>,
    ) -> (Param<Tensor<D>>, Option<Self::Reparam>) {
        Lora::assert_valid_rank(self.lora.rank);
        assert!(
            self.norm_dim < 2,
            "DoRA norm_dim must be 0 or 1, got {}",
            self.norm_dim
        );
        assert!(
            self.eps > 0.0 && self.eps.is_finite(),
            "DoRA eps must be positive and finite, got {}",
            self.eps
        );

        if D != 2 {
            return (param.set_require_grad(false), None);
        }

        let rank = self.lora.rank;
        let id = param.id;
        let tensor = param.base();
        let device = tensor.device();
        let dims = tensor.dims();
        let (d_in, d_out) = (dims[0], dims[1]);
        let base_dtype = tensor.dtype();
        let dtype = self
            .lora
            .dtype
            .or_else(|| base_dtype.is_float().then(|| FloatDType::from(base_dtype)));

        let base = param.set_require_grad(false);

        if self.lora.param_group.matches(&id, Some(path)) {
            let std = self.lora.init_std.unwrap_or(1.0 / rank as f64);
            let scale = self.lora.scale();
            let norm_dim = self.norm_dim;
            let eps = self.eps;

            let (a, b, magnitude) = device.memory_persistent_allocations((), |_| {
                let a = Tensor::<2>::random([d_in, rank], Distribution::Normal(0.0, std), &device);
                let b = Tensor::<2>::zeros([rank, d_out], &device);
                let (a, b) = match dtype {
                    Some(dt) => (a.cast(dt), b.cast(dt)),
                    None => (a, b),
                };

                let base_2d: Tensor<2> = tensor.clone().detach().reshape([d_in, d_out]);
                let dense_2d = if base_2d.dtype().is_float() {
                    base_2d
                } else {
                    base_2d.dequantize()
                };
                let mag_raw = weight_norm(&dense_2d, norm_dim, eps);
                let mag_raw = match dtype {
                    Some(FloatDType::F64) => mag_raw.cast(FloatDType::F64),
                    _ => mag_raw,
                };
                let magnitude = mag_raw.detach();

                (a, b, magnitude)
            });

            let adapter = DoraAdapter {
                a: Param::from_tensor(a),
                b: Param::from_tensor(b),
                magnitude: Param::from_tensor(magnitude),
                scale,
                norm_dim,
                eps,
            };

            return (base, Some(adapter));
        }

        (base, None)
    }
}

/// A [`Reparameterizer`] implementing QDoRA: it quantizes the (frozen) base weights and attaches
/// full-precision trainable DoRA adapters to 2-D weights.
///
/// It is applied via [`Module::apply_qdora`](crate::module::Module::apply_qdora).
pub struct QDora {
    dora: Dora,
    quantizer: Quantizer,
}

impl QDora {
    /// Create a new QDoRA reparameterizer from DoRA settings and a quantizer.
    pub fn new(dora: Dora, quantizer: Quantizer) -> Self {
        Self { dora, quantizer }
    }
}

impl Reparameterizer for QDora {
    type Reparam = DoraAdapter;

    fn reparameterize<const D: usize>(
        &mut self,
        path: &str,
        param: Param<Tensor<D>>,
    ) -> (Param<Tensor<D>>, Option<Self::Reparam>) {
        let param = self.quantizer.map_float_at_path(param, path);
        self.dora.reparameterize(path, param)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate as burn;
    use crate::module::{Flag, Module, ParamId};
    use crate::test_device;
    use crate::test_utils::SimpleLinear;
    use burn_tensor::Tolerance;

    fn lora_model(in_features: usize, out_features: usize) -> (SimpleLinear, super::Lora) {
        let device = test_device();
        let lora = Lora::new(2, 4.0);
        let model = SimpleLinear::new(in_features, out_features, &device).apply_lora(lora.clone());
        (model, lora)
    }

    #[derive(Module, Debug)]
    struct FlaggedWeight {
        weight: Param<Tensor<2>>,
        training: Param<Flag>,
    }

    fn flagged_weight() -> FlaggedWeight {
        let device = test_device();
        FlaggedWeight {
            weight: Param::from_tensor(Tensor::random([4, 4], Distribution::Default, &device)),
            training: Param::from_bool(true),
        }
    }

    #[test]
    fn lora_preserves_module_control_flags() {
        let model = flagged_weight().apply_lora(Lora::new(2, 4.0));

        assert!(model.training.is_enabled());
        assert!(model.weight.adapter().is_some());
    }

    #[test]
    fn qlora_preserves_module_control_flags() {
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);
        let model = flagged_weight().apply_qlora(QLora::new(Lora::new(2, 4.0), quantizer));

        assert!(model.training.is_enabled());
        assert!(model.weight.adapter().is_some());
    }

    #[test]
    fn materialize_lora_matches_base_plus_delta() {
        let device = test_device();
        let (model, config) = lora_model(4, 6);

        let weight = &model.weight;
        let adapter = weight.adapter().expect("adapter should be attached");

        // The effective value must equal base + scale * (a @ b).
        let expected = weight.base() + adapter.delta();
        weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::default());

        // Scale is alpha / rank.
        assert_eq!(adapter.scale, config.alpha / config.rank as f64);
        let _ = device;
    }

    #[test]
    fn lora_freezes_base_and_trains_adapter() {
        let (model, _) = lora_model(4, 6);
        let weight = &model.weight;
        let adapter = weight.adapter().expect("adapter should be attached");

        // Distinct parameter ids for base / a / b.
        let ids = [weight.id, adapter.a.id, adapter.b.id];
        assert_eq!(
            ids.iter()
                .collect::<alloc::collections::BTreeSet<&ParamId>>()
                .len(),
            3
        );

        // num_params includes the adapter factors:
        // weight [6,4]=24, bias [6]=6, a [6,2]=12, b [2,4]=8.
        assert_eq!(model.num_params(), 24 + 6 + 12 + 8);
    }

    #[test]
    fn lora_b_is_zero_initialized_so_initial_delta_is_zero() {
        let (model, _) = lora_model(4, 6);
        let weight = &model.weight;
        // B = 0 => delta = 0 => effective weight equals the (frozen) base at init.
        weight
            .val()
            .into_data()
            .assert_approx_eq::<f32>(&weight.base().into_data(), Tolerance::default());
    }

    #[test]
    fn lora_record_roundtrip_preserves_base_and_adapter() {
        let (model, config) = lora_model(4, 6);

        // A freshly-prepared model has different random base/A and zero B.
        let device = test_device();
        let target = SimpleLinear::new(4, 6, &device).apply_lora(config);

        let record = model.clone().into_record();
        let loaded = target.load_record(record);

        // Base, A and B must all be restored from the record (paths weight / weight.lora.a / .b).
        loaded
            .weight
            .base()
            .into_data()
            .assert_eq(&model.weight.base().into_data(), true);
        loaded
            .weight
            .adapter()
            .unwrap()
            .a
            .val()
            .into_data()
            .assert_eq(&model.weight.adapter().unwrap().a.val().into_data(), true);
        loaded
            .weight
            .val()
            .into_data()
            .assert_eq(&model.weight.val().into_data(), true);
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn lora_backward_grads_adapter_only() {
        let device = test_device().autodiff();
        let lora = Lora::new(2, 4.0);
        let model = SimpleLinear::new(4, 6, &device).apply_lora(lora);

        // Forward through the composed weight and backpropagate.
        let loss = model.weight.val().sum();
        let grads = loss.backward();

        let adapter = model.weight.adapter().unwrap();
        // Adapter factors receive gradients; the frozen base does not.
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());
        assert!(model.weight.base().grad(&grads).is_none());
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn global_gradient_activation_enables_lora_base_weights() {
        let device = test_device().autodiff();
        let model = SimpleLinear::new(4, 6, &device).apply_lora(Lora::new(2, 4.0));

        let activated = [
            model.clone().unfreeze(),
            model.clone().set_require_grad(true),
            model.set_require_grad_group(ParamGroup::from_path("weight"), true),
        ];

        for model in activated {
            assert!(model.weight.base().is_require_grad());

            let grads = model.weight.val().sum().backward();
            assert!(model.weight.base().grad(&grads).is_some());
        }
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn group_can_unfreeze_everything_except_lora_base_weights() {
        let device = test_device().autodiff();
        let lora_bases = ParamGroup::from_path("weight");
        let model = SimpleLinear::new(4, 6, &device)
            .apply_lora(Lora::new(2, 4.0).set_param_group(lora_bases.clone()))
            .unfreeze_group(ParamGroup::all().exclude(lora_bases));

        let adapter = model.weight.adapter().unwrap();
        assert!(!model.weight.base().is_require_grad());
        assert!(model.bias.as_ref().unwrap().is_require_grad());
        assert!(adapter.a.is_require_grad());
        assert!(adapter.b.is_require_grad());

        let grads = model.weight.val().sum().backward();
        assert!(model.weight.base().grad(&grads).is_none());
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());
    }

    #[test]
    fn qlora_quantizes_base_and_attaches_adapter() {
        use crate::module::Quantizer;
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);

        let original = SimpleLinear::new(8, 8, &device).weight.val();

        let qlora = QLora::new(Lora::new(2, 4.0), quantizer);
        let model = SimpleLinear::new(8, 8, &device).apply_qlora(qlora);

        let weight = &model.weight;
        assert!(weight.adapter().is_some());

        // The composed value (dequant(base) + delta) has the right shape and is finite. With B = 0
        // the initial delta is zero, so it is just the dequantized base.
        let composed = weight.val();
        assert_eq!(composed.dims(), [8, 8]);
        assert_eq!(composed.into_data().shape(), original.into_data().shape());
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn qlora_backward_grads_adapter_only() {
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device().autodiff();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);
        let model =
            SimpleLinear::new(8, 8, &device).apply_qlora(QLora::new(Lora::new(2, 4.0), quantizer));

        let grads = model.weight.val().sum().backward();
        let adapter = model.weight.adapter().unwrap();

        assert!(model.weight.base().grad(&grads).is_none());
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());
    }

    #[test]
    fn qlora_composes_packed_base_at_the_configured_factor_dtype() {
        use crate::module::Quantizer;
        use burn_tensor::DType;
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);

        // A packed base carries no float dtype, so the configured one is the
        // only source the factors have.
        let qlora = QLora::new(Lora::new(2, 4.0).set_dtype(FloatDType::F16), quantizer);
        let model = SimpleLinear::new(8, 8, &device).apply_qlora(qlora);

        let weight = &model.weight;
        let adapter = weight.adapter().expect("adapter should be attached");
        assert_eq!(adapter.a.val().dtype(), DType::F16);
        assert_eq!(adapter.b.val().dtype(), DType::F16);

        // Mixed QFloat/Float addition dequantizes the packed base directly to
        // the factors' dtype.
        assert_eq!(weight.val().dtype(), DType::F16);
    }

    #[test]
    fn param_group_restricts_adapter_to_matching_parameters() {
        use crate as burn;

        #[derive(Module, Debug)]
        struct TwoWeights {
            a: Param<Tensor<2>>,
            b: Param<Tensor<2>>,
        }

        let device = test_device();
        let model = TwoWeights {
            a: Param::from_tensor(Tensor::random(
                [4, 4],
                burn_tensor::Distribution::Default,
                &device,
            )),
            b: Param::from_tensor(Tensor::random(
                [4, 4],
                burn_tensor::Distribution::Default,
                &device,
            )),
        };

        let group = ParamGroup::from_predicate("a");
        let lora = Lora::new(2, 4.0).set_param_group(group);
        let model = model.apply_lora(lora);

        // Only the parameter whose path matches the group gets an adapter attached.
        assert!(
            model.a.adapter().is_some(),
            "parameter in the group should get a LoRA adapter"
        );
        assert!(
            model.b.adapter().is_none(),
            "parameter outside the group should not get a LoRA adapter"
        );

        // Every 2-D weight is frozen regardless of group membership.
        assert!(!model.a.base().is_require_grad());
        assert!(!model.b.val().is_require_grad());
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn lora_valid_preserves_adapter_and_train_restores_only_factors() {
        let device = test_device().autodiff();
        let lora = Lora::new(2, 4.0);
        let model = SimpleLinear::new(4, 6, &device).apply_lora(lora);

        let inference = model.valid();
        let adapter = inference.weight.adapter().unwrap();
        assert!(!inference.weight.base().is_autodiff());
        assert!(!adapter.a.val().is_autodiff());
        assert!(!adapter.b.val().is_autodiff());
        assert_eq!(adapter.a.id, model.weight.adapter().unwrap().a.id);
        assert_eq!(adapter.b.id, model.weight.adapter().unwrap().b.id);
        inference.weight.val().into_data().assert_approx_eq::<f32>(
            &model.weight.val().inner().into_data(),
            Tolerance::default(),
        );

        let restored = inference.valid().train();
        assert!(!restored.weight.base().is_require_grad());
        assert!(!restored.bias.as_ref().unwrap().is_require_grad());
        let adapter = restored.weight.adapter().unwrap();
        let grads = restored.weight.val().sum().backward();
        assert!(restored.weight.base().grad(&grads).is_none());
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());

        let merged = model.valid().materialize();
        assert!(merged.weight.adapter().is_none());
        assert!(!merged.weight.val().is_autodiff());
        merged.weight.val().into_data().assert_approx_eq::<f32>(
            &model.weight.val().inner().into_data(),
            Tolerance::default(),
        );
        assert!(!merged.train().weight.base().is_require_grad());
    }

    #[test]
    #[should_panic(expected = "LoRA rank must be greater than 0")]
    fn lora_new_rejects_rank_zero() {
        let _ = Lora::new(0, 4.0);
    }

    #[test]
    #[should_panic(expected = "LoRA rank must be greater than 0")]
    fn lora_rejects_rank_zero_set_after_construction() {
        let device = test_device();
        let mut lora = Lora::new(2, 4.0);
        lora.rank = 0;
        let _ = SimpleLinear::new(4, 6, &device).apply_lora(lora);
    }

    #[test]
    #[should_panic(expected = "LoRA rank must be greater than 0")]
    fn qlora_rejects_rank_zero_set_after_construction() {
        use crate::module::Quantizer;
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);

        let mut lora = Lora::new(2, 4.0);
        lora.rank = 0;
        let _ = SimpleLinear::new(8, 8, &device).apply_qlora(QLora::new(lora, quantizer));
    }

    #[test]
    fn rslora_uses_sqrt_rank_scaling() {
        let device = test_device();
        let model = SimpleLinear::new(4, 6, &device).apply_lora(Lora::new(4, 8.0).set_rslora(true));
        let adapter = model.weight.adapter().expect("adapter should be attached");
        assert!((adapter.scale - 4.0).abs() < 1e-12);
    }

    #[test]
    fn dora_b_zero_starts_identical_to_base() {
        let device = test_device();
        let tol = Tolerance::default().set_relative(1e-4);

        for norm_dim in [0, 1] {
            let model = SimpleLinear::new(4, 6, &device)
                .apply_dora(Dora::new(Lora::new(2, 4.0)).set_norm_dim(norm_dim));
            model
                .weight
                .val()
                .into_data()
                .assert_approx_eq::<f32>(&model.weight.base().into_data(), tol);
        }
    }

    #[test]
    fn dora_freezes_base_and_counts_adapter_params() {
        let device = test_device();
        let model_dim0 = SimpleLinear::new(4, 6, &device)
            .apply_dora(Dora::new(Lora::new(2, 4.0)).set_norm_dim(0));
        // weight [6,4]=24, bias [6]=6, a [6,2]=12, b [2,4]=8, magnitude [4]=4
        assert_eq!(model_dim0.num_params(), 24 + 6 + 12 + 8 + 4);
        assert!(!model_dim0.weight.base().is_require_grad());

        let model_dim1 = SimpleLinear::new(4, 6, &device)
            .apply_dora(Dora::new(Lora::new(2, 4.0)).set_norm_dim(1));
        // magnitude [6]=6
        assert_eq!(model_dim1.num_params(), 24 + 6 + 12 + 8 + 6);
    }

    #[test]
    fn dora_record_roundtrip_preserves_base_and_adapter() {
        let device = test_device();
        let config = Dora::new(Lora::new(2, 4.0));
        let model = SimpleLinear::new(4, 6, &device).apply_dora(config.clone());
        let target = SimpleLinear::new(4, 6, &device).apply_dora(config);

        let loaded = target.load_record(model.clone().into_record());
        loaded
            .weight
            .base()
            .into_data()
            .assert_eq(&model.weight.base().into_data(), true);
        loaded
            .weight
            .reparameterization::<DoraAdapter>()
            .unwrap()
            .magnitude
            .val()
            .into_data()
            .assert_eq(
                &model
                    .weight
                    .reparameterization::<DoraAdapter>()
                    .unwrap()
                    .magnitude
                    .val()
                    .into_data(),
                true,
            );
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn dora_backward_grads_adapter_and_magnitude_only() {
        let device = test_device().autodiff();
        let model = SimpleLinear::new(4, 6, &device).apply_dora(Dora::new(Lora::new(2, 4.0)));

        let grads = model.weight.val().sum().backward();
        let adapter = model.weight.reparameterization::<DoraAdapter>().unwrap();

        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());
        assert!(adapter.magnitude.val().grad(&grads).is_some());
        assert!(model.weight.base().grad(&grads).is_none());
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn dora_valid_train_and_materialize_lifecycle() {
        let device = test_device().autodiff();
        let model = SimpleLinear::new(4, 6, &device).apply_dora(Dora::new(Lora::new(2, 4.0)));

        let inference = model.valid();
        let adapter = inference
            .weight
            .reparameterization::<DoraAdapter>()
            .unwrap();
        assert!(!inference.weight.base().is_autodiff());
        assert!(!adapter.a.val().is_autodiff());
        assert!(!adapter.b.val().is_autodiff());
        assert!(!adapter.magnitude.val().is_autodiff());

        let restored = inference.train();
        let grads = restored.weight.val().sum().backward();
        let adapter = restored.weight.reparameterization::<DoraAdapter>().unwrap();
        assert!(restored.weight.base().grad(&grads).is_none());
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());
        assert!(adapter.magnitude.val().grad(&grads).is_some());

        let merged = model.valid().materialize();
        assert!(merged.weight.reparameterization::<DoraAdapter>().is_none());
        assert!(!merged.weight.val().is_autodiff());
        merged.weight.val().into_data().assert_approx_eq::<f32>(
            &model.weight.val().inner().into_data(),
            Tolerance::default(),
        );
    }

    #[test]
    fn qdora_quantizes_base_and_attaches_adapter() {
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);

        let qdora = QDora::new(Dora::new(Lora::new(2, 4.0)), quantizer);
        let model = SimpleLinear::new(8, 8, &device).apply_qdora(qdora);

        assert!(model.weight.reparameterization::<DoraAdapter>().is_some());
        assert_eq!(model.weight.val().dims(), [8, 8]);
    }

    #[cfg(feature = "autodiff")]
    #[test]
    fn qdora_backward_grads_adapter_and_magnitude_only() {
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device().autodiff();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);
        let model = SimpleLinear::new(8, 8, &device)
            .apply_qdora(QDora::new(Dora::new(Lora::new(2, 4.0)), quantizer));

        let grads = model.weight.val().sum().backward();
        let adapter = model.weight.reparameterization::<DoraAdapter>().unwrap();

        assert!(model.weight.base().grad(&grads).is_none());
        assert!(adapter.a.val().grad(&grads).is_some());
        assert!(adapter.b.val().grad(&grads).is_some());
        assert!(adapter.magnitude.val().grad(&grads).is_some());
    }

    #[test]
    fn qdora_composes_packed_base_at_the_configured_factor_dtype() {
        use burn_tensor::DType;
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);

        let qdora = QDora::new(
            Dora::new(Lora::new(2, 4.0).set_dtype(FloatDType::F16)),
            quantizer,
        );
        let model = SimpleLinear::new(8, 8, &device).apply_qdora(qdora);
        let adapter = model.weight.reparameterization::<DoraAdapter>().unwrap();

        assert_eq!(adapter.a.val().dtype(), DType::F16);
        assert_eq!(adapter.b.val().dtype(), DType::F16);
        assert_eq!(adapter.magnitude.val().dtype(), DType::F32);
        assert_eq!(model.weight.val().dtype(), DType::F16);
    }

    #[test]
    #[should_panic(expected = "DoRA norm_dim must be 0 or 1")]
    fn dora_rejects_invalid_norm_dim() {
        let _ = Dora::new(Lora::new(2, 4.0)).set_norm_dim(2);
    }

    #[test]
    fn dora_preserves_module_control_flags() {
        let model = flagged_weight().apply_dora(Dora::new(Lora::new(2, 4.0)));

        assert!(model.training.is_enabled());
        assert!(model.weight.reparameterization::<DoraAdapter>().is_some());
    }

    #[test]
    fn qdora_preserves_module_control_flags() {
        use burn_tensor::quantization::{Calibration, QuantValue};

        let device = test_device();
        let scheme = device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S);
        let quantizer = Quantizer::new(Calibration::MinMax, scheme);
        let model =
            flagged_weight().apply_qdora(QDora::new(Dora::new(Lora::new(2, 4.0)), quantizer));

        assert!(model.training.is_enabled());
        assert!(model.weight.reparameterization::<DoraAdapter>().is_some());
    }

    #[test]
    fn dora_param_group_restricts_adapter_to_matching_parameters() {
        use crate as burn;

        #[derive(Module, Debug)]
        struct TwoWeights {
            a: Param<Tensor<2>>,
            b: Param<Tensor<2>>,
        }

        let device = test_device();
        let model = TwoWeights {
            a: Param::from_tensor(Tensor::random([4, 4], Distribution::Default, &device)),
            b: Param::from_tensor(Tensor::random([4, 4], Distribution::Default, &device)),
        };

        let group = ParamGroup::from_predicate("a");
        let dora = Dora::new(Lora::new(2, 4.0).set_param_group(group));
        let model = model.apply_dora(dora);

        assert!(model.a.reparameterization::<DoraAdapter>().is_some());
        assert!(model.b.reparameterization::<DoraAdapter>().is_none());
        assert!(!model.a.base().is_require_grad());
        assert!(!model.b.val().is_require_grad());
    }

    #[test]
    fn dora_works_with_rslora_scaling() {
        let device = test_device();
        let model = SimpleLinear::new(4, 6, &device)
            .apply_dora(Dora::new(Lora::new(4, 8.0).set_rslora(true)));
        let adapter = model
            .weight
            .reparameterization::<DoraAdapter>()
            .expect("adapter should be attached");
        assert!((adapter.scale - 4.0).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "LoRA rank must be greater than 0")]
    fn dora_rejects_rank_zero_set_after_construction() {
        let device = test_device();
        let mut lora = Lora::new(2, 4.0);
        lora.rank = 0;
        let _ = SimpleLinear::new(4, 6, &device).apply_dora(Dora::new(lora));
    }

    #[test]
    #[should_panic(expected = "DoRA eps must be positive and finite")]
    fn dora_rejects_invalid_eps() {
        let _ = Dora::new(Lora::new(2, 4.0)).set_eps(0.0);
    }

    #[test]
    fn dora_large_f16_and_f32_columns_do_not_overflow() {
        use crate as burn;
        use burn_tensor::DType;

        #[derive(Module, Debug)]
        struct SingleWeight {
            weight: Param<Tensor<2>>,
        }

        let device = test_device();

        let large_f16 = SingleWeight {
            weight: Param::from_tensor(Tensor::<2>::from_data(
                [[49984.0], [49984.0]],
                (&device, DType::F16),
            )),
        }
        .apply_dora(Dora::new(Lora::new(1, 1.0)));
        let vals_f16 = large_f16
            .weight
            .val()
            .into_data()
            .try_to_vec::<half::f16>()
            .unwrap();
        for v in vals_f16 {
            let f = v.to_f32();
            assert!(f.is_finite(), "expected finite F16 value, got {f}");
            assert!((f - 49984.0).abs() <= 64.0, "expected ~49984.0, got {f}");
        }

        let large_f32 = SingleWeight {
            weight: Param::from_tensor(Tensor::<2>::from_data([[1e20], [1e20]], &device)),
        }
        .apply_dora(Dora::new(Lora::new(1, 1.0)));
        let vals_f32 = large_f32
            .weight
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for f in vals_f32 {
            assert!(f.is_finite(), "expected finite F32 value, got {f}");
            assert!((f - 1e20).abs() / 1e20 < 1e-5, "expected ~1e20, got {f}");
        }
    }
}
