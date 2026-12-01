//! Reuse a downstream statistic codec for Adam moments and the AdaGrad accumulator.
use burn_core::{
    module::Param,
    tensor::{DType, Device, FloatDType, Int, IntDType, Tensor},
};
use burn_optim::{
    AdaGrad, AdaGradConfig, AdaGradState, AdamConfig, AdamMomentStorage, AdamWConfig,
    GradientsParams, LrDecayState, ModuleOptimizer, OptimizerPrecision, OptimizerStateStorage,
    RecordState, StatisticCodec,
};

/// Use each row along the last dimension as a quantization block.
#[derive(Clone, Copy)]
struct RowwiseI8;

#[derive(Clone, RecordState)]
struct QuantizedRows<const D: usize> {
    codes: Tensor<D, Int>,
    scales: Tensor<D>,
}

impl StatisticCodec for RowwiseI8 {
    type Encoded<const D: usize> = QuantizedRows<D>;

    fn encode<const D: usize>(&self, tensor: Tensor<D>) -> QuantizedRows<D> {
        let tensor = tensor.cast(FloatDType::F32);
        let maxima = if D == 0 || tensor.shape().num_elements() == 0 {
            tensor.clone().abs()
        } else {
            tensor.clone().max_abs_dim(D - 1)
        };
        let scales = (maxima / 127.).clamp_min(f32::MIN_POSITIVE);
        let codes = (tensor / scales.clone()).round().cast(IntDType::I8);
        QuantizedRows { codes, scales }
    }

    fn decode<const D: usize>(&self, stored: QuantizedRows<D>, compute: FloatDType) -> Tensor<D> {
        (stored.codes.cast(FloatDType::F32) * stored.scales).cast(compute)
    }

    fn to_device<const D: usize>(stored: QuantizedRows<D>, device: &Device) -> QuantizedRows<D> {
        QuantizedRows {
            codes: stored.codes.to_device(device),
            scales: stored.scales.to_device(device),
        }
    }
}

#[test]
fn adam_and_adamw_resume_with_the_same_rowwise_first_moment_codec() {
    let device = Device::default();
    let moments = AdamMomentStorage::new(RowwiseI8, FloatDType::F32).with_maximum(FloatDType::BF16);
    let precision = OptimizerPrecision::new(FloatDType::F32).with_state_storage(moments);
    for amsgrad in [false, true] {
        let create = || {
            if amsgrad {
                ModuleOptimizer::from(
                    precision.wrap(
                        AdamWConfig::new()
                            .with_amsgrad(true)
                            .with_weight_decay(0.)
                            .with_beta_1(0.5)
                            .with_beta_2(0.5)
                            .with_epsilon(1e-8)
                            .build(),
                    ),
                )
            } else {
                ModuleOptimizer::from(
                    precision.wrap(
                        AdamConfig::new()
                            .with_beta_1(0.5)
                            .with_beta_2(0.5)
                            .with_epsilon(1e-8)
                            .build(),
                    ),
                )
            }
        };
        let param = Param::from_tensor(Tensor::<2>::ones([2, 2], &device.clone().autodiff()));
        let mut grads = GradientsParams::new();
        let ratio = 3. / 256.;
        grads.register(
            param.id,
            Tensor::<2>::from_data([[1., -ratio], [1. / 64., -ratio / 64.]], &device),
        );
        let mut optimizer = create();
        let param = optimizer.step(0.001, param, grads);
        let bytes = optimizer.into_bytes().unwrap();
        let record = burn_pack::Reader::from_bytes(bytes.clone())
            .unwrap()
            .into_tensors()
            .unwrap();
        assert_eq!(record.len(), if amsgrad { 4 } else { 3 });
        for tensor in record {
            let name = tensor.name.rsplit_once(".momentum.").unwrap().1;
            let dtype = match name {
                "moment_1.codes" => DType::I8,
                "moment_1.scales" | "moment_2" => DType::F32,
                "max_moment_2" if amsgrad => DType::BF16,
                _ => panic!("unexpected leaf {name}"),
            };
            assert_eq!(tensor.dtype, dtype, "{name}");
        }
        let mut resumed = create().from_bytes(bytes).unwrap();
        let mut grads = GradientsParams::new();
        grads.register(param.id, Tensor::<2>::zeros([2, 2], &device));
        let param = resumed.step(0.001, param, grads);
        let actual = param.val().try_into_vec_as::<f32>().unwrap();
        // Each small first moment rounds to code -1 at its own row scale. Variance
        // decays on the second step, while the AMSGrad maximum retains the first value.
        for (value, row_max) in [(actual[1], 1_f32), (actual[3], 1. / 64.)] {
            let g = row_max * ratio;
            let first_weight = 1. + 0.001 * g / (g + 1e-8);
            let variance = (if amsgrad { 0.5 } else { 0.25 }) * g * g / 0.75;
            let expected =
                first_weight + 0.001 * (0.25 * row_max / 127. / 0.75) / (variance.sqrt() + 1e-8);
            assert!(
                (value - expected).abs() < 1e-6,
                "{value}, expected {expected}"
            );
        }
    }
}

#[test]
fn adamw_resumes_with_a_native_block_quantized_first_moment() {
    use burn_core::tensor::quantization::{
        BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };

    let device = Device::default();
    let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::Native)
        .with_levels([BlockScale::per_block([4], ScaleDtype::F32)]);
    let small = 1.0_f32 / 512.0;
    let create = || {
        let moments = AdamMomentStorage::new(scheme, FloatDType::F32);
        let adamw = AdamWConfig::new()
            .with_beta_1(0.5)
            .with_beta_2(0.5)
            .with_weight_decay(0.)
            .with_epsilon(small)
            .build();
        ModuleOptimizer::from(
            OptimizerPrecision::new(FloatDType::F32)
                .with_state_storage(moments)
                .wrap(adamw),
        )
    };
    let param = Param::from_tensor(Tensor::<2>::zeros([2, 4], &device.clone().autodiff()));
    let mut grads = GradientsParams::new();
    grads.register(
        param.id,
        Tensor::<2>::from_data([[1., small, 0., 0.], [small, small, 0., 0.]], &device),
    );
    let mut optimizer = create();
    let param = optimizer.step(0., param, grads);
    let bytes = optimizer.into_bytes().unwrap();
    let record = burn_pack::Reader::from_bytes(bytes.clone())
        .unwrap()
        .into_tensors()
        .unwrap();
    for (field, dtype) in [
        ("moment_1", DType::QFloat(scheme)),
        ("moment_2", DType::F32),
    ] {
        let leaf = record.iter().find(|t| t.name.ends_with(field)).unwrap();
        assert_eq!(leaf.dtype, dtype);
    }
    let mut resumed = create().from_bytes(bytes).unwrap();
    let mut grads = GradientsParams::new();
    grads.register(param.id, Tensor::<2>::zeros([2, 4], &device));
    let weights = resumed
        .step(1., param, grads)
        .val()
        .try_into_vec_as::<f32>()
        .unwrap();
    // The same small gradient rounds to zero beside 1, but survives at the next block's scale.
    // After a zero gradient, its bias-corrected moments are g/3 and g²/3.
    assert_eq!(weights[1], 0.);
    let expected = -(small / 3.) / ((small * small / 3.).sqrt() + small);
    assert!((weights[5] - expected).abs() < 1e-6, "{weights:?}");
}

#[test]
fn native_scheme_preserves_empty_statistics_without_calibration() {
    use burn_core::tensor::quantization::QuantScheme;

    let statistic = Tensor::<2>::zeros([3, 0], (&Device::default(), DType::F32));
    let stored = QuantScheme::default().encode(statistic);
    assert_eq!(stored.dtype(), DType::F32);
    assert_eq!(stored.dims(), [3, 0]);
}

#[derive(Clone)]
struct AdaGradStorage<C>(C);

#[derive(Clone, RecordState)]
struct StoredAdaGrad<S: RecordState> {
    time: usize,
    sum: S,
}

impl<C: StatisticCodec> OptimizerStateStorage<AdaGrad> for AdaGradStorage<C> {
    type Stored<const D: usize> = StoredAdaGrad<C::Encoded<D>>;

    fn store<const D: usize>(&self, state: AdaGradState<D>) -> Self::Stored<D> {
        StoredAdaGrad {
            time: state.lr_decay.time,
            sum: self.0.encode(state.lr_decay.sum),
        }
    }

    fn restore<const D: usize>(
        &self,
        stored: Self::Stored<D>,
        compute: FloatDType,
    ) -> AdaGradState<D> {
        AdaGradState {
            lr_decay: LrDecayState {
                time: stored.time,
                sum: self.0.decode(stored.sum, compute),
            },
        }
    }

    fn to_device<const D: usize>(stored: Self::Stored<D>, device: &Device) -> Self::Stored<D> {
        StoredAdaGrad {
            time: stored.time,
            sum: C::to_device::<D>(stored.sum, device),
        }
    }
}

#[test]
fn adagrad_resumes_with_a_quantized_accumulator_and_learning_rate_decay() {
    let device = Device::default();
    let create = || {
        let optimizer = AdaGradConfig::new()
            .with_lr_decay(1.)
            .with_epsilon(0.)
            .build();
        ModuleOptimizer::from(
            OptimizerPrecision::new(FloatDType::F32)
                .with_state_storage(AdaGradStorage(RowwiseI8))
                .wrap(optimizer),
        )
    };
    let param = Param::from_tensor(Tensor::<1>::zeros([2], &device.clone().autodiff()));
    let mut optimizer = create();
    let mut grads = GradientsParams::new();
    grads.register(param.id, Tensor::<1>::from_floats([1., 0.1], &device));
    let param = optimizer.step(0., param, grads);

    let bytes = optimizer.into_bytes().unwrap();
    let tensors = burn_pack::Reader::from_bytes(bytes.clone())
        .unwrap()
        .into_tensors()
        .unwrap();
    assert_eq!(tensors.len(), 2);
    let codes = tensors
        .iter()
        .find(|t| t.name.ends_with(".sum.codes"))
        .unwrap();
    let scales = tensors
        .iter()
        .find(|t| t.name.ends_with(".sum.scales"))
        .unwrap();
    assert_eq!(codes.dtype, DType::I8);
    assert_eq!(scales.dtype, DType::F32);

    let mut resumed = create().from_bytes(bytes).unwrap();
    let mut grads = GradientsParams::new();
    grads.register(param.id, Tensor::<1>::from_floats([0., 0.1], &device));
    let param = resumed.step(1., param, grads);
    // 0.1² was stored as code 1 at scale 1/127. Step two halves the learning rate.
    let expected = -0.5 * 0.1 / (1.0_f32 / 127. + 0.01).sqrt();
    let weights = param.val().try_into_vec_as::<f32>().unwrap();
    assert!((weights[1] - expected).abs() < 1e-6);
}
