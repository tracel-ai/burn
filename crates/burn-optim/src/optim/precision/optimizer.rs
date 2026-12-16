use super::{WeightStorage, state::PrecisionState};
use crate::{LearningRate, Optimizer, OptimizerStateStorage, StateMappable};
use burn_core::tensor::{Device, FloatDType, Tensor};

#[derive(Clone)]
pub(super) struct PrecisionOptimizer<O, S, W> {
    optimizer: O,
    compute: FloatDType,
    storage: S,
    weights: W,
}

impl<O, S, W> PrecisionOptimizer<O, S, W> {
    pub(super) fn new(optimizer: O, compute: FloatDType, storage: S, weights: W) -> Self {
        Self {
            optimizer,
            compute,
            storage,
            weights,
        }
    }
}

impl<O: Optimizer, S: OptimizerStateStorage<O>, W: WeightStorage> Optimizer
    for PrecisionOptimizer<O, S, W>
{
    type State<const D: usize> = PrecisionState<S::Stored<D>, W::Auxiliary<D>>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        model: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let model_dtype = model.dtype().into();
        let (stored, auxiliary) = state
            .map(|s| (s.statistics, s.auxiliary))
            .unwrap_or_default();
        let model = self.weights.restore(model, auxiliary, self.compute);
        let statistics = stored.map(|state| self.storage.restore::<D>(state, self.compute));
        let (updated, statistics) =
            self.optimizer
                .step(lr, model, grad.cast(self.compute), statistics);
        let (model, auxiliary) = self.weights.store(updated, model_dtype);
        let statistics = statistics.map(|state| self.storage.store::<D>(state));
        let state = (statistics.is_some() || auxiliary.is_some()).then_some(PrecisionState {
            statistics,
            auxiliary,
        });
        (model, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        PrecisionState {
            statistics: state.statistics.map(|s| S::to_device::<D>(s, device)),
            auxiliary: state.auxiliary.map(|s| s.to_device(device)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AdamConfig, AdamWConfig, GradientsParams, LionConfig, ModuleOptimizer, SgdConfig,
        grad_clipping::GradientClipping,
    };
    use crate::{OptimizerGroupSettings, OptimizerPrecision};
    use burn_core::backend::{Backend, DTypeUsage, Dispatch};
    use burn_core::module::{Param, ParamGroup};
    use burn_core::tensor::{DType, FloatDType};

    const DIRECT: OptimizerPrecision = OptimizerPrecision::new(FloatDType::F32);

    // The optimizer computes in F32. Vulkan can store BF16 without supporting BF16 arithmetic.
    fn supports_bf16_storage(device: &Device) -> bool {
        Dispatch::dtype_usage(device.as_dispatch(), DType::BF16).contains(DTypeUsage::Storage)
    }

    fn parameter(value: f32, dtype: FloatDType) -> Param<Tensor<1>> {
        let device = Device::default().autodiff();
        Param::from_tensor(Tensor::from_floats([value], &device).cast(dtype))
    }

    fn gradients(param: &Param<Tensor<1>>, value: f32) -> GradientsParams {
        let mut grads = GradientsParams::new();
        let grad = Tensor::<1>::from_floats([value], &param.val().device().inner())
            .cast(param.val().dtype());
        grads.register(param.id, grad);
        grads
    }

    fn update(
        optim: &mut ModuleOptimizer,
        param: Param<Tensor<1>>,
        lr: f64,
        grad: f32,
    ) -> Param<Tensor<1>> {
        let grads = gradients(&param, grad);
        optim.step(lr, param, grads)
    }

    // The first squared gradient fits in F16, but its second-moment contribution
    // rounds to zero. Reverse and double the gradient to exercise the saved moments.
    fn check_small_gradients(mut optimizer: ModuleOptimizer, expected: [f32; 2]) {
        let mut param = parameter(1.0, FloatDType::F16);
        for (grad, expected) in [1.0 / 4096.0, -1.0 / 2048.0].into_iter().zip(expected) {
            param = update(&mut optimizer, param, 0.0625, grad);
            assert_eq!(param.val().dtype(), DType::F16);
            assert_eq!(param.val().into_scalar::<f32>(), expected);
        }
    }

    #[test]
    fn adam_small_f16_gradients_follow_bias_corrected_updates() {
        let adam = AdamConfig::new().with_epsilon(1e-8).build();
        check_small_gradients(
            ModuleOptimizer::with_precision(adam, DIRECT),
            [0.9375, 0.9604492],
        );
    }

    #[test]
    fn adamw_small_f16_gradients_follow_decoupled_decay_updates() {
        let adamw = AdamWConfig::new()
            .with_epsilon(1e-8)
            .with_weight_decay(0.25)
            .build();
        check_small_gradients(
            ModuleOptimizer::with_precision(adamw, DIRECT),
            [0.921875, 0.9301758],
        );
    }

    // NVIDIA 580.196.11 on Vulkan can fold F32 → F16 → F32 into an identity in fused shaders.
    // Probe a value between F16 numbers so fixed drivers automatically regain coverage.
    fn loses_f16_rounding(device: &Device) -> bool {
        let name = Dispatch::name(device.as_dispatch());
        if !name.contains("wgpu<spirv>") && !name.contains("wgpu<wgsl-vulkan>") {
            return false;
        }

        let value = 1.0f32 - 1.0 / 8192.0;
        Tensor::<1>::from_floats([value], device)
            .cast(FloatDType::F16)
            .cast(FloatDType::F32)
            .into_scalar::<f32>()
            == value
    }

    #[test]
    fn only_master_group_accumulates_sub_rounding_steps() {
        let sgd = SgdConfig::new().build();
        let mut optim = ModuleOptimizer::with_precision(sgd.clone(), DIRECT).with_group(
            ParamGroup::from_path("1"),
            sgd,
            OptimizerGroupSettings::with_precision(DIRECT.with_master_weights())
                .with_grad_clipping(GradientClipping::Value(0.5)),
        );
        let mut params: [_; 2] = core::array::from_fn(|_| parameter(1.0, FloatDType::F16));
        for _ in 0..4 {
            let mut grads = gradients(&params[0], 0.5);
            grads.register(
                params[1].id,
                Tensor::<1>::from_floats([2.0], &Device::default()).cast(FloatDType::F16),
            );
            params = optim.step(1.0 / 4096.0, params, grads);
        }
        let direct = params[0].val().into_scalar::<f32>();
        let expected_master = 1.0 - 1.0 / 2048.0;
        let lost_rounding = direct == expected_master && loses_f16_rounding(&Device::default());
        if !lost_rounding {
            assert_eq!(direct, 1.0);
        }
        assert_eq!(params[1].val().into_scalar::<f32>(), expected_master);
        let record = optim.to_record();
        assert_eq!(record.len(), 1);
        assert_eq!(record.tensors[0].param_id, Some(params[1].id.val()));
        assert_eq!(record.tensors[0].data.dtype(), DType::F32);
    }

    #[test]
    fn centered_rmsprop_clamps_negative_variance_from_bf16_moments() {
        if !supports_bf16_storage(&Device::default()) {
            return;
        }

        let rmsprop = crate::RmsPropConfig::new()
            .with_centered(true)
            .with_alpha(0.5)
            .with_momentum(0.0)
            .with_epsilon(0.125)
            .build();
        let mut optim =
            ModuleOptimizer::with_precision(rmsprop, DIRECT.with_state_storage(FloatDType::BF16));
        let mut param = parameter(0.0, FloatDType::F32);
        let grad = 1.43;
        for _ in 0..8 {
            param = update(&mut optim, param, 0.0, grad);
        }
        // On step nine, both nearest and truncated BF16 moments give negative variance.
        // With zero variance and a learning rate equal to epsilon, the update is the gradient.
        let param = update(&mut optim, param, 0.125, grad);
        assert_eq!(param.val().into_scalar::<f32>(), -grad);
    }

    #[test]
    fn next_update_uses_rounded_statistics_with_f32_parameters() {
        if !supports_bf16_storage(&Device::default()) {
            return;
        }

        let lion = LionConfig::new().with_beta_1(0.5).with_beta_2(0.5).build();
        let policy = DIRECT.with_state_storage(FloatDType::BF16);
        let mut optim = ModuleOptimizer::with_precision(lion.clone(), policy);
        let param = update(&mut optim, parameter(0.0, FloatDType::F32), 1.0, 1.003);
        let record = optim.to_record();
        assert_eq!(record.len(), 1);
        assert_eq!(record.tensors[0].data.dtype(), DType::BF16);
        assert!(
            record
                .scalars
                .keys()
                .all(|key| !key.contains(".__precision."))
        );
        let mut restored = ModuleOptimizer::with_precision(lion, policy)
            .try_load_record(record)
            .unwrap();
        // BF16 rounds the stored momentum from 0.5015 to 0.5. These give
        // opposite signs when interpolated with the next gradient.
        let param = update(&mut restored, param, 1.0, -0.50075);
        assert_eq!(param.val().into_scalar::<f32>(), 0.0);
    }

    #[test]
    fn restoring_lion_momentum_preserves_its_saved_dtype() {
        use crate::{DynOptimizer, StateSink, StateSource};

        let device = Device::default();
        if !supports_bf16_storage(&device) {
            return;
        }

        let saved = Tensor::<1>::from_floats([0.5], &device)
            .cast(FloatDType::BF16)
            .into_data();
        let mut source = StateSource::default();
        source.insert_tensor("7.momentum".into(), saved.clone());

        let optimizer = DIRECT.apply_to(LionConfig::new().build());
        assert!(
            optimizer
                .state_validate(1, "7", &mut source.metadata_only())
                .is_some()
        );
        let state = optimizer
            .state_unflatten(1, "7", &mut source, &device)
            .unwrap();
        let mut restored = StateSink::default();
        optimizer.state_flatten("7", &state, &mut restored);
        let data = &restored.tensors[0].1;
        assert_eq!(data.dtype(), DType::BF16);
        assert_eq!(data.as_bytes(), saved.as_bytes());
    }

    #[test]
    fn adafactor_f32_compute_preserves_small_f16_gradients() {
        let mut optimizer =
            ModuleOptimizer::with_precision(crate::AdafactorConfig::new().build(), DIRECT);
        // The gradient is representable in F16, but its square is below the F16 range.
        let grad = 1.0 / 16384.0;
        let param = update(&mut optimizer, parameter(1.0, FloatDType::F16), 0.125, grad);
        assert_eq!(param.val().dtype(), DType::F16);
        assert_eq!(param.val().into_scalar::<f32>(), 0.875);
        let record = optimizer.to_record();
        assert_eq!(
            record.tensors[0].data.as_slice::<f32>().unwrap(),
            &[grad * grad]
        );
    }

    #[test]
    fn ordinary_checkpoint_supplies_moments_for_first_master_update() {
        let config = AdamConfig::new().with_epsilon(1e-8);
        let mut ordinary = config.init();
        let param = update(
            &mut ordinary,
            parameter(1.0, FloatDType::F32),
            0.0625,
            1.0 / 4096.0,
        )
        .map(|tensor| tensor.cast(FloatDType::F16));

        let mut optimizer =
            ModuleOptimizer::with_precision(config.build(), DIRECT.with_master_weights())
                .try_load_record(ordinary.to_record())
                .unwrap();
        let param = update(&mut optimizer, param, 0.0625, -1.0 / 2048.0);
        assert_eq!(param.val().into_scalar::<f32>(), 0.9604492);
    }

    #[test]
    fn promotion_precedes_clipping() {
        let mut optimizer =
            ModuleOptimizer::with_precision(SgdConfig::new().build(), DIRECT.with_master_weights())
                .with_grad_clipping(GradientClipping::Value(1e-8));
        let param = update(&mut optimizer, parameter(1.0, FloatDType::F16), 1e7, 1.0);
        assert_eq!(param.val().into_scalar::<f32>(), 0.89990234);
    }

    #[test]
    fn bare_checkpoint_resumes_in_saved_precision() {
        let config = AdamWConfig::new()
            .with_beta_1(0.5)
            .with_beta_2(0.5)
            .with_epsilon(0.5)
            .with_weight_decay(0.0);
        let mut original = config.init();
        let param = update(&mut original, parameter(1.0, FloatDType::F16), 0.0, 1.0);
        let mut restored = config.init().load_record(original.to_record());
        let record = restored.to_record();
        assert_eq!(record.len(), 2);
        for leaf in [".momentum.moment_1", ".momentum.moment_2"] {
            assert!(
                record
                    .tensors
                    .iter()
                    .any(|t| t.name.ends_with(leaf) && t.data.dtype() == DType::F16)
            );
        }

        // After gradients [1, 0], both bias-corrected moments are 1/3.
        // A fresh optimizer with a zero gradient would leave the parameter at 1.
        let param = update(&mut restored, param, 1.0, 0.0);
        let moment = 1.0_f32 / 3.0;
        let expected = 1.0 - moment / (moment.sqrt() + 0.5);
        assert!((param.val().into_scalar::<f32>() - expected).abs() < 1e-3);
    }

    #[test]
    fn reset_discards_master_after_model_replacement() {
        let mut optimizer =
            ModuleOptimizer::with_precision(SgdConfig::new().build(), DIRECT.with_master_weights());
        let param = update(&mut optimizer, parameter(1.0, FloatDType::F16), 0.01, 1.0);
        let param = param.map(|t| t.ones_like().mul_scalar(2.0));
        optimizer.reset_state();
        let param = update(&mut optimizer, param, 0.01, 0.0);
        assert_eq!(param.val().into_scalar::<f32>(), 2.0);
    }
    #[derive(Clone)]
    struct StatelessOptimizer;
    impl Optimizer for StatelessOptimizer {
        type State<const D: usize> = ();
        fn step<const D: usize>(
            &self,
            lr: LearningRate,
            tensor: Tensor<D>,
            grad: Tensor<D>,
            state: Option<()>,
        ) -> (Tensor<D>, Option<()>) {
            assert!(state.is_none());
            (tensor - grad.mul_scalar(lr), None)
        }
        fn to_device<const D: usize>(_: (), _: &Device) {}
    }

    #[test]
    fn master_only_checkpoint_accumulates_unrounded_updates() {
        let precision = DIRECT.with_master_weights();
        let create = || ModuleOptimizer::with_precision(StatelessOptimizer, precision);
        let mut optimizer = create();
        let param = update(
            &mut optimizer,
            parameter(1.0, FloatDType::F16),
            1.0 / 8192.0,
            1.0,
        );
        let record = optimizer.to_record();
        assert_eq!(record.tensors.len(), 1);
        assert!(record.tensors[0].name.ends_with(".__precision.weight_aux"));
        assert!(record.scalars.keys().all(|key| key.ends_with(".__rank")));
        let mut restored = create().from_bytes(record.into_bytes().unwrap()).unwrap();
        let param = update(&mut restored, param, 1.0 / 8192.0, 1.0);
        let param = update(&mut restored, param, 1.0 / 8192.0, 1.0);
        assert_eq!(param.val().into_scalar::<f32>(), 1.0 - 1.0 / 2048.0);
    }
}
