use std::path::PathBuf;

use crate::data::{WindowBatcher, WindowDataset, naive_baseline_rmse};
use crate::model::ForecastModelConfig;
use burn::data::dataloader::batcher::Batcher;
use burn::optim::AdamConfig;
use burn::train::{Learner, SupervisedTraining};
use burn::{
    data::{dataloader::DataLoaderBuilder, dataset::Dataset},
    prelude::*,
    train::metric::LossMetric,
};

#[derive(Config, Debug)]
pub struct ExpConfig {
    #[config(default = 30)]
    pub num_epochs: usize,

    #[config(default = 2)]
    pub num_workers: usize,

    #[config(default = 1337)]
    pub seed: u64,

    pub optimizer: AdamConfig,

    #[config(default = 64)]
    pub batch_size: usize,
}

fn create_artifact_dir(artifact_dir: &str) {
    std::fs::remove_file(PathBuf::from(artifact_dir).join("experiment.log")).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn run(artifact_dir: &str, device: impl Into<Device>) {
    create_artifact_dir(artifact_dir);

    let optimizer = AdamConfig::new();
    let config = ExpConfig::new(optimizer);

    let device = device.into();
    device.seed(config.seed);
    let autodiff_device = device.clone().autodiff();

    let model = ForecastModelConfig::new().init(&autodiff_device);

    let train_dataset = WindowDataset::train();
    let valid_dataset = WindowDataset::validation();

    println!("Train Dataset Size: {}", train_dataset.len());
    println!("Valid Dataset Size: {}", valid_dataset.len());
    let baseline_rmse = naive_baseline_rmse();
    println!(
        "Naive baseline (next = last) validation MSE: {:.6}, RMSE: {:.4}",
        baseline_rmse * baseline_rmse,
        baseline_rmse
    );

    let dataloader_train = DataLoaderBuilder::new(WindowBatcher)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(train_dataset);

    let dataloader_test = DataLoaderBuilder::new(WindowBatcher)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .build(valid_dataset);

    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_test)
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_default_checkpointers()
        .num_epochs(config.num_epochs)
        .summary();

    let result = training.launch(Learner::new(model, config.optimizer.init(), 1e-3));

    // Final validation score in the same units as the baseline above.
    // The training summary's validation loss is MSE; RMSE is its square root.
    let eval_dataset = WindowDataset::validation();
    let mut squared_error = 0.0f32;
    let mut count = 0usize;
    for start in (0..eval_dataset.len()).step_by(config.batch_size) {
        let items: Vec<_> = (start..(start + config.batch_size).min(eval_dataset.len()))
            .map(|i| eval_dataset.get(i).expect("index within dataset"))
            .collect();
        count += items.len();
        let batch = WindowBatcher.batch(items, &device);
        let output = result.model.forward(batch.inputs).squeeze_dim::<1>(1);
        let errors = (output - batch.targets).square();
        squared_error += errors.sum().into_scalar::<f32>();
    }
    let model_mse = squared_error / count as f32;
    println!(
        "Trained model validation MSE: {model_mse:.6}, RMSE: {:.4} (naive baseline RMSE: {baseline_rmse:.4})",
        model_mse.sqrt()
    );

    config
        .save(format!("{artifact_dir}/config.json").as_str())
        .unwrap();

    result
        .model
        .into_record()
        .save(format!("{artifact_dir}/model"))
        .expect("Failed to save trained model");
}
