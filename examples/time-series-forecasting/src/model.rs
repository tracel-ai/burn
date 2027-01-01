use crate::data::{WINDOW_SIZE, WindowBatch};
use burn::{
    nn::{Linear, LinearConfig, Relu, loss::MseLoss},
    prelude::*,
    train::{InferenceStep, RegressionOutput, TrainOutput, TrainStep},
};

/// Small MLP that maps a window of past values to the next value.
#[derive(Module, Debug)]
pub struct ForecastModel {
    input_layer: Linear,
    hidden_layer: Linear,
    output_layer: Linear,
    activation: Relu,
}

#[derive(Config, Debug)]
pub struct ForecastModelConfig {
    #[config(default = 64)]
    pub hidden_size: usize,
}

impl ForecastModelConfig {
    pub fn init(&self, device: &Device) -> ForecastModel {
        ForecastModel {
            input_layer: LinearConfig::new(WINDOW_SIZE, self.hidden_size).init(device),
            hidden_layer: LinearConfig::new(self.hidden_size, self.hidden_size).init(device),
            output_layer: LinearConfig::new(self.hidden_size, 1).init(device),
            activation: Relu::new(),
        }
    }
}

impl ForecastModel {
    pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let x = self.activation.forward(self.input_layer.forward(input));
        let x = self.activation.forward(self.hidden_layer.forward(x));
        self.output_layer.forward(x)
    }

    pub fn forward_step(&self, item: WindowBatch) -> RegressionOutput {
        let targets: Tensor<2> = item.targets.unsqueeze_dim(1);
        let output: Tensor<2> = self.forward(item.inputs);

        // Per-sample squared errors, so LossMetric weights every sample
        // equally instead of weighting the final partial batch the same as
        // a full batch.
        let loss = MseLoss::new()
            .forward_no_reduction(output.clone(), targets.clone())
            .squeeze_dim::<1>(1);

        RegressionOutput {
            loss,
            output,
            targets,
        }
    }
}

impl TrainStep for ForecastModel {
    type Input = WindowBatch;
    type Output = RegressionOutput;

    fn step(&self, item: WindowBatch) -> TrainOutput<RegressionOutput> {
        let item = self.forward_step(item);
        TrainOutput::new(self, item.loss.clone().mean().backward(), item)
    }
}

impl InferenceStep for ForecastModel {
    type Input = WindowBatch;
    type Output = RegressionOutput;

    fn step(&self, item: WindowBatch) -> RegressionOutput {
        self.forward_step(item)
    }
}
