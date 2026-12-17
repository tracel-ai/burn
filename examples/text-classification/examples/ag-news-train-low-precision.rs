//! Train the AG News transformer in BF16 with block-quantized Adam moments.
mod ag_news;

use burn::{
    module::ParamGroup,
    optim::{AdamConfig, ModuleOptimizer, OptimizerPrecision},
    tensor::{
        Device, DeviceIndex, FloatDType,
        quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype},
    },
    train::ExecutionStrategy,
};

fn main() {
    let mut device = Device::cuda(DeviceIndex::Default);
    device.configure(FloatDType::BF16).unwrap();

    ag_news::train(
        ExecutionStrategy::SingleDevice(device),
        "/tmp/text-classification-ag-news-low-precision",
        optimizer,
    );
}

fn optimizer(config: &AdamConfig) -> ModuleOptimizer {
    // Accumulate small updates in F32 before casting back to BF16 for the next forward pass.
    let precision = OptimizerPrecision::new(FloatDType::F32).with_master_weights();

    // Embeddings and transformer projections have widths divisible by 128. Keep the
    // four-class head, biases and normalization parameters on the BF16 moment policy.
    let matrices =
        ParamGroup::from_predicate(".weight").exclude(ParamGroup::from_path("output.weight"));
    let q8 = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
        .with_levels([BlockScale::per_block([128], ScaleDtype::F32)]);

    ModuleOptimizer::with_precision(
        config.build(),
        precision.with_state_storage(FloatDType::BF16),
    )
    .with_group(matrices, config.build(), precision.with_state_storage(q8))
}
