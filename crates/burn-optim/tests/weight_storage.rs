//! A downstream weight policy that pairs BF16 model weights near one with a fixed-point residual.
use burn_core::{
    module::Param,
    tensor::{DType, Device, FloatDType, Int, IntDType, Tensor},
};
use burn_optim::{
    GradientsParams, LionConfig, ModuleOptimizer, OptimizerPrecision, RecordState, SgdConfig,
    WeightStorage,
};

#[derive(Clone)]
struct SplitWeights;

#[derive(Clone, RecordState)]
struct Residual<const D: usize> {
    codes: Tensor<D, Int>,
    units_per_weight: f32,
}

impl WeightStorage for SplitWeights {
    type Auxiliary<const D: usize> = Residual<D>;

    fn restore<const D: usize>(
        &self,
        model: Tensor<D>,
        residual: Option<Residual<D>>,
        compute: FloatDType,
    ) -> Tensor<D> {
        let model = model.cast(compute);
        match residual {
            Some(residual) => model + residual.codes.cast(compute) / residual.units_per_weight,
            None => model,
        }
    }

    fn store<const D: usize>(
        &self,
        updated: Tensor<D>,
        model_dtype: FloatDType,
    ) -> (Tensor<D>, Option<Residual<D>>) {
        let units_per_weight = 32768.0;
        let model = updated.clone().cast(model_dtype);
        let error = updated - model.clone().cast(FloatDType::F32);
        let codes = (error * units_per_weight).round().cast(IntDType::I8);
        (
            model,
            Some(Residual {
                codes,
                units_per_weight,
            }),
        )
    }

    fn to_device<const D: usize>(residual: Residual<D>, device: &Device) -> Residual<D> {
        Residual {
            codes: residual.codes.to_device(device),
            ..residual
        }
    }
}

fn optimizer() -> ModuleOptimizer {
    OptimizerPrecision::new(FloatDType::F32)
        .wrap_with_weight_storage(SgdConfig::new().build(), SplitWeights)
        .into()
}

fn step(optimizer: &mut ModuleOptimizer, param: Param<Tensor<1>>) -> Param<Tensor<1>> {
    let mut grads = GradientsParams::new();
    grads.register(param.id, Tensor::<1>::ones([1], &param.device().inner()));
    optimizer.step(1.0 / 1024.0, param, grads)
}

#[test]
fn signed_byte_residual_restores_sub_rounding_updates() {
    let device = Device::default().autodiff();
    let param = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::BF16)));
    let mut original = optimizer();
    let param = step(&mut original, param);
    assert_eq!(param.val().into_scalar::<f32>(), 1.0);

    let bytes = original.into_bytes().unwrap();
    let record = burn_pack::Reader::from_bytes(bytes.clone())
        .unwrap()
        .into_tensors()
        .unwrap();
    let [codes] = record.as_slice() else {
        panic!("expected only the weight correction")
    };
    assert!(codes.name.ends_with(".__precision.master.codes"));
    assert_eq!(codes.dtype, DType::I8);

    let mut resumed = optimizer().from_bytes(bytes).unwrap();
    let param = step(&mut resumed, param);
    let param = step(&mut resumed, param);
    // Three steps reach the next BF16 value below one. Losing the saved correction
    // leaves only two steps, which tie and round back to one.
    assert_eq!(param.val().into_scalar::<f32>(), 1.0 - 1.0 / 256.0);
}

#[test]
fn direct_warm_start_keeps_momentum_and_uses_the_visible_weight() {
    let device = Device::default().autodiff();
    let param = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::BF16)));
    let cfg = LionConfig::new().with_beta_1(0.5).with_beta_2(0.5);
    let precision = OptimizerPrecision::new(FloatDType::F32);
    let direct = || ModuleOptimizer::from(precision.wrap(cfg.build()));
    let mut master = ModuleOptimizer::from(precision.wrap_with_master_weights(cfg.build()));
    let param = step(&mut master, param);

    assert!(direct().try_load_record(master.to_record()).is_err());
    let mut imported = direct().warm_start(master.to_record());
    let mut grads = GradientsParams::new();
    grads.register(
        param.id,
        Tensor::<1>::from_floats([-0.125], &device.inner()),
    );
    let param = imported.step(5.0 / 1024.0, param, grads);

    // Retained momentum moves downward. Starting from the old master would round
    // the result down by a second BF16 increment.
    assert_eq!(param.val().into_scalar::<f32>(), 1.0 - 1.0 / 256.0);
}

#[test]
fn checked_resume_detects_a_missing_full_master_despite_intact_statistics() {
    let device = Device::default().autodiff();
    let param = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::BF16)));
    let create = || {
        ModuleOptimizer::from(
            OptimizerPrecision::new(FloatDType::F32)
                .wrap_with_master_weights(LionConfig::new().build()),
        )
    };
    let mut original = create();
    let _ = step(&mut original, param);

    let reader = burn_pack::Reader::from_bytes(original.into_bytes().unwrap()).unwrap();
    let scalars = reader.scalars().clone();
    let mut tensors = reader.into_tensors().unwrap();
    tensors.retain(|tensor| !tensor.name.ends_with(".__precision.master"));
    let [momentum] = tensors.as_slice() else {
        panic!("expected the intact Lion statistic")
    };
    assert!(momentum.name.ends_with(".momentum"));
    let mut writer = burn_pack::Writer::new(tensors);
    for (key, value) in scalars {
        writer = writer.with_scalar(&key, value);
    }
    let error = create()
        .from_bytes(writer.into_bytes().unwrap())
        .err()
        .expect("missing full master");
    assert!(error.to_string().contains("__precision.master"), "{error}");
}
