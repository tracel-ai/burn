use burn_core::tensor::TensorData;
use burn_optim::{LionConfig, OptimizerRecord, SgdConfig};
use burn_pack::{Tensor, Writer};

fn field(name: &str, id: u64, data: TensorData) -> Tensor {
    let (bytes, shape, dtype) = data.into_parts();
    Tensor::new(name.into(), dtype, shape, Some(id), bytes)
}

#[test]
fn resume_rejects_incompatible_momentum_and_load_record_keeps_compatible_parameters() {
    let bytes = Writer::new(vec![
        field("7.momentum.codes", 7, TensorData::from([1_i8])),
        field("7.momentum.scales", 7, TensorData::from([0.5_f32])),
        field("9.momentum", 9, TensorData::from([3.0_f32])),
    ])
    .with_scalar("7.__rank", 1_usize.into())
    .with_scalar("9.__rank", 1_usize.into())
    .into_bytes()
    .unwrap();
    let error = LionConfig::new()
        .init()
        .from_bytes(bytes.clone())
        .err()
        .expect("the configured optimizer expects a momentum tensor");
    assert!(error.to_string().contains("7.momentum"), "{error}");
    let optim = LionConfig::new()
        .init()
        .load_record(OptimizerRecord::from_bytes(bytes).unwrap());
    let record = burn_pack::Reader::from_bytes(optim.into_bytes().unwrap()).unwrap();
    assert_eq!(record.tensor_names(), ["9.momentum"]);
}

#[test]
fn present_optional_component_must_decode_all_required_fields() {
    let bytes = Writer::new(vec![field(
        "12.momentum.codes",
        12,
        TensorData::from([1_i8]),
    )])
    .into_bytes()
    .unwrap();
    let error = SgdConfig::new()
        .init()
        .from_bytes(bytes)
        .err()
        .expect("a present momentum component requires a velocity tensor");
    assert!(error.to_string().contains("12.momentum"), "{error}");
}

#[test]
fn checked_weight_policy_distinguishes_empty_auxiliary_from_unexpected_fields() {
    use burn_core::tensor::FloatDType;
    use burn_optim::{ModuleOptimizer, Optimizer, OptimizerPrecision};

    let direct = || {
        ModuleOptimizer::from(
            SgdConfig::new()
                .build()
                .with_precision(OptimizerPrecision::new(FloatDType::F32)),
        )
    };
    let record = |tensors| {
        Writer::new(tensors)
            .with_scalar("12.__rank", 1_usize.into())
            .with_scalar("12.__precision.master", true.into())
            .into_bytes()
            .unwrap()
    };

    direct().from_bytes(record(vec![])).unwrap();
    let error = direct()
        .from_bytes(record(vec![field(
            "12.__precision.master.history",
            12,
            TensorData::from([1_i8]),
        )]))
        .err()
        .expect("the direct weight policy has no auxiliary tensors");
    assert!(
        error.to_string().contains("12.__precision.master.history"),
        "{error}"
    );
}

#[test]
fn checked_resume_requires_the_parameter_rank_for_encoded_statistics() {
    let bytes = Writer::new(vec![field("7.momentum", 7, TensorData::from([1.0_f32]))])
        .with_scalar("7.__precision.stored-statistics", true.into())
        .into_bytes()
        .unwrap();
    let error = LionConfig::new().init().from_bytes(bytes).err().unwrap();
    assert!(error.to_string().contains("Missing __rank"), "{error}");
}

#[test]
fn load_record_skips_custom_integer_codes_in_optional_statistics() {
    // A custom fixed-point codec stores 0.5 as the integer 50. A bare optimizer
    // cannot recover the statistic without the codec's scale.
    let bytes = Writer::new(vec![
        field("7.momentum.velocity", 7, TensorData::from([50_i32])),
        field("9.momentum.velocity", 9, TensorData::from([0.5_f32])),
    ])
    .with_scalar("7.__rank", 1_usize.into())
    .with_scalar("7.__precision.stored-statistics", true.into())
    .with_scalar("9.__rank", 1_usize.into())
    .into_bytes()
    .unwrap();
    let optim = SgdConfig::new()
        .init()
        .load_record(OptimizerRecord::from_bytes(bytes).unwrap());
    let record = burn_pack::Reader::from_bytes(optim.into_bytes().unwrap()).unwrap();
    assert_eq!(record.tensor_names(), ["9.momentum.velocity"]);
    assert!(!record.scalars().contains_key("7.__rank"));
}

#[test]
fn adafactor_resume_requires_column_moment_for_a_matrix() {
    let bytes = Writer::new(vec![field(
        "7.second_moment",
        7,
        TensorData::from([[1.0_f32], [2.0]]),
    )])
    .with_scalar("7.time", 1_usize.into())
    .with_scalar("7.__rank", 2_usize.into())
    .into_bytes()
    .unwrap();
    let error = burn_optim::AdafactorConfig::new()
        .init()
        .from_bytes(bytes)
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("7.column_second_moment"),
        "{error}"
    );
}
