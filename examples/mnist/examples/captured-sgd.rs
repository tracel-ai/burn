//! Accumulate four microbatches per momentum SGD update.
use burn::{
    data::{dataloader::DataLoaderBuilder, dataset::vision::MnistDataset},
    module::Module,
    nn::{Linear, LinearConfig, loss::CrossEntropyLossConfig},
    optim::{SgdConfig, momentum::MomentumConfig},
    tensor::Device,
    train::{
        ClassificationOutput, InferenceStep, Learner, SupervisedTraining, TrainOutput, TrainStep,
        metric::{AccuracyMetric, LossMetric},
    },
};
use mnist::data::{MnistBatch, MnistBatcher};

#[derive(Debug, Module)]
struct Classifier {
    linear: Linear,
}

impl InferenceStep for Classifier {
    type Input = MnistBatch;
    type Output = ClassificationOutput;

    fn step(&self, batch: MnistBatch) -> ClassificationOutput {
        let output = self.linear.forward(batch.images.flatten::<2>(1, 2));
        let targets = batch.targets;
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());
        ClassificationOutput {
            loss,
            output,
            targets,
        }
    }
}

impl TrainStep for Classifier {
    type Input = MnistBatch;
    type Output = ClassificationOutput;

    fn step(&self, batch: MnistBatch) -> TrainOutput<ClassificationOutput> {
        let output = InferenceStep::step(self, batch);
        TrainOutput::new(self, output.loss.backward(), output)
    }
}

fn main() {
    let device = Device::default().autodiff();
    device.seed(42);
    let loader = |data: MnistDataset| {
        DataLoaderBuilder::new(MnistBatcher::default())
            .batch_size(100)
            .shuffle(42)
            .build(data)
    };
    let model = Classifier {
        linear: LinearConfig::new(28 * 28, 10).init(&device),
    };
    let optimizer = SgdConfig::new()
        .with_momentum(Some(MomentumConfig::new()))
        .init();
    let result = SupervisedTraining::new(
        std::env::temp_dir().join("mnist-captured-sgd"),
        loader(MnistDataset::train()),
        loader(MnistDataset::test()),
    )
    .metrics((LossMetric::new(), AccuracyMetric::new()))
    .grads_accumulation(4)
    .with_graph_capture()
    .num_epochs(1)
    .summary()
    .launch(Learner::new(model, optimizer, 0.01));
    if let Some(error) = result.error {
        panic!("Training failed: {error}");
    }
}
