use std::path::PathBuf;

use crate::dataset::{
    NOISE_LEVEL, NUM_SEQUENCES, RANDOM_SEED, SEQ_LENGTH, SequenceBatcher, SequenceDataset,
};
use crate::model::LstmNetworkConfig;
use burn::{
    data::dataloader::DataLoaderBuilder,
    grad_clipping::GradientClippingConfig,
    module::Module,
    nn::loss::{MseLoss, Reduction::Mean},
    optim::{AdamConfig, GradientsParams},
    prelude::*,
};

#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: LstmNetworkConfig,
    pub optimizer: AdamConfig,
    pub grad_clipping: Option<GradientClippingConfig>,

    #[config(default = 30)]
    pub num_epochs: usize,
    #[config(default = 32)]
    pub batch_size: usize,
    #[config(default = 2)]
    pub num_workers: usize,
    #[config(default = 1e-3)]
    pub lr: f64,
}

// Create the directory to save the model and model config
fn create_artifact_dir(artifact_dir: &str) {
    std::fs::remove_file(PathBuf::from(artifact_dir).join("experiment.log")).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn train(artifact_dir: &str, config: TrainingConfig, device: Device) {
    create_artifact_dir(artifact_dir);

    // Save training config
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config should be saved successfully");

    device.seed(RANDOM_SEED);
    let autodiff_device = device.clone().autodiff();

    // Create the model and optimizer
    let mut model = config.model.init(&autodiff_device);
    let mut optim = config.optimizer.init();
    if let Some(clipping) = &config.grad_clipping {
        optim = optim.with_grad_clipping(clipping.init());
    }

    // Create the batcher
    let batcher = SequenceBatcher::default();

    // Create the dataloaders
    let dataloader_train = DataLoaderBuilder::new(batcher.clone())
        .batch_size(config.batch_size)
        .shuffle(RANDOM_SEED)
        .num_workers(config.num_workers)
        .set_device(autodiff_device)
        .build(SequenceDataset::new(NUM_SEQUENCES, SEQ_LENGTH, NOISE_LEVEL));

    let dataloader_valid = DataLoaderBuilder::new(batcher)
        .batch_size(config.batch_size)
        .shuffle(RANDOM_SEED)
        .num_workers(config.num_workers)
        // 20% size of training
        .build(SequenceDataset::new(
            NUM_SEQUENCES / 5,
            SEQ_LENGTH,
            NOISE_LEVEL,
        ));

    let train_num_items = dataloader_train.num_items();
    let valid_num_items = dataloader_valid.num_items();

    println!("Starting training...");
    // Iterate over our training for X epochs
    for epoch in 1..config.num_epochs + 1 {
        // Initialize the training and validation metrics at the start of each epoch
        let mut train_losses = vec![];
        let mut train_loss = 0.0;
        let mut valid_losses = vec![];
        let mut valid_loss = 0.0;

        // Implement our training loop
        for batch in dataloader_train.iter().map(Result::unwrap) {
            let output = model.forward(batch.sequences, None);
            let loss = MseLoss::new().forward(output, batch.targets.clone(), Mean);
            train_loss += loss.clone().into_scalar::<f32>() * batch.targets.dims()[0] as f32;

            // Gradients for the current backward pass
            let grads = loss.backward();
            // Gradients linked to each parameter of the model
            let grads = GradientsParams::from_grads(grads, &model);
            // Update the model using the optimizer
            model = optim.step(config.lr, model, grads);
        }

        // The averaged train loss per epoch
        let avg_train_loss = train_loss / train_num_items as f32;
        train_losses.push(avg_train_loss);

        // Get the model without autodiff
        let valid_model = model.valid();

        // Implement our validation loop
        for batch in dataloader_valid.iter().map(Result::unwrap) {
            let output = valid_model.forward(batch.sequences, None);
            let loss = MseLoss::new().forward(output, batch.targets.clone(), Mean);
            valid_loss += loss.clone().into_scalar::<f32>() * batch.targets.dims()[0] as f32;
        }
        // The averaged train loss per epoch
        let avg_valid_loss = valid_loss / valid_num_items as f32;
        valid_losses.push(avg_valid_loss);

        // Display the averaged training and validation metrics every 10 epochs
        if (epoch + 1) % 5 == 0 {
            println!(
                "Epoch {}/{}, Avg Loss {:.4}, Avg Val Loss: {:.4}",
                epoch + 1,
                config.num_epochs,
                avg_train_loss,
                avg_valid_loss,
            );
        }
    }

    // Save the trained model
    model
        .into_record()
        .save(format!("{artifact_dir}/model"))
        .expect("Trained model should be saved successfully");
}
