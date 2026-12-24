use burn::{
    nn::transformer::TransformerEncoderConfig,
    optim::{AdamConfig, ModuleOptimizer, decay::WeightDecayConfig},
    train::ExecutionStrategy,
};
use text_classification::{AgNewsDataset, training, training::ExperimentConfig};

pub fn train(
    strategy: ExecutionStrategy,
    artifact_dir: &str,
    build_optimizer: fn(&AdamConfig) -> ModuleOptimizer,
) {
    let config = ExperimentConfig::new(
        TransformerEncoderConfig::new(128, 512, 4, 4)
            .with_norm_first(true)
            .with_quiet_softmax(true),
        AdamConfig::new().with_weight_decay(Some(WeightDecayConfig::new(5e-5))),
    );

    training::train(
        strategy,
        AgNewsDataset::train(),
        AgNewsDataset::test(),
        build_optimizer(&config.optimizer),
        config,
        artifact_dir,
    );
}
