//! A downstream weight policy that pairs BF16 model weights near one with a fixed-point residual.
use burn_core::{
    module::Param,
    tensor::{DType, Device, FloatDType, Int, IntDType, Tensor},
};
use burn_optim::{
    GradientsParams, LionConfig, ModuleOptimizer, OptimizerGroup, OptimizerPrecision, RecordState,
    SgdConfig, StateMappable, WeightStorage,
};

#[derive(Clone)]
struct SplitWeights;

#[derive(Clone, RecordState, StateMappable)]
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
}

fn optimizer() -> ModuleOptimizer {
    OptimizerGroup::new(SgdConfig::new().build())
        .with_precision(OptimizerPrecision::new(FloatDType::F32).with_weight_storage(SplitWeights))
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
    assert!(codes.name.ends_with(".__precision.weight_aux.codes"));
    assert_eq!(codes.dtype, DType::I8);

    let mut resumed = optimizer().from_bytes(bytes).unwrap();
    let param = step(&mut resumed, param);
    let param = step(&mut resumed, param);
    // Three steps reach the next BF16 value below one. Losing the saved correction
    // leaves only two steps, which tie and round back to one.
    assert_eq!(param.val().into_scalar::<f32>(), 1.0 - 1.0 / 256.0);
}

#[test]
fn direct_load_record_keeps_momentum_and_uses_the_visible_weight() {
    let device = Device::default().autodiff();
    let param = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::BF16)));
    let cfg = LionConfig::new().with_beta_1(0.5).with_beta_2(0.5);
    let precision = OptimizerPrecision::new(FloatDType::F32);
    let direct =
        || ModuleOptimizer::from(OptimizerGroup::new(cfg.build()).with_precision(precision));
    let mut master = ModuleOptimizer::from(
        OptimizerGroup::new(cfg.build()).with_precision(precision.with_master_weights()),
    );
    let param = step(&mut master, param);

    assert!(direct().try_load_record(master.to_record()).is_err());
    let mut imported = direct().load_record(master.to_record());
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
fn checked_resume_rejects_incomplete_weight_correction() {
    let device = Device::default().autodiff();
    let param = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::BF16)));
    let mut original = optimizer();
    let _ = step(&mut original, param);

    let reader = burn_pack::Reader::from_bytes(original.into_bytes().unwrap()).unwrap();
    let scalars = reader.scalars().clone();
    let mut writer = burn_pack::Writer::new(reader.into_tensors().unwrap());
    for (key, value) in scalars {
        if !key.ends_with(".weight_aux.units_per_weight") {
            writer = writer.with_scalar(&key, value);
        }
    }
    let error = optimizer()
        .from_bytes(writer.into_bytes().unwrap())
        .err()
        .expect("the residual codes require their scale");
    assert!(
        error.to_string().contains("weight_aux.units_per_weight"),
        "{error}"
    );
}

#[test]
#[should_panic(expected = "Master weight shape must match the model parameter shape")]
fn resumed_master_must_match_the_live_parameter_shape() {
    let device = Device::default().autodiff();
    let create = || {
        ModuleOptimizer::from(
            OptimizerGroup::new(SgdConfig::new().build())
                .with_precision(OptimizerPrecision::new(FloatDType::F32).with_master_weights()),
        )
    };
    let mut original = create();
    let param = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::BF16)));
    let param = step(&mut original, param);
    let mut restored = create().try_load_record(original.to_record()).unwrap();
    let resized = param.map(|_| Tensor::<1>::ones([2], (&device, DType::BF16)));
    let mut grads = GradientsParams::new();
    grads.register(resized.id, Tensor::<1>::zeros([2], &device.inner()));
    restored.step(0.0, resized, grads);
}
