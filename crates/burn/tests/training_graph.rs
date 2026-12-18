#![cfg(all(
    feature = "capture",
    feature = "std",
    any(feature = "flex", feature = "wgpu", feature = "cuda"),
    feature = "optim"
))]

use burn::tensor::{Device, Tensor};
static CAPTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn dropout_draws_once_per_accepted_training_batch() {
    use burn::{nn::DropoutConfig, tensor::capture_train_fn};

    let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let device = Device::default();
    let dropout = DropoutConfig::new(0.5).init();
    let batch = Tensor::<1>::ones([128], &device);
    device.seed(42);
    let draw = || {
        dropout
            .forward(batch.clone().autodiff())
            .inner()
            .into_data()
    };
    let first = draw();
    let second = draw();
    assert_ne!(first, second);

    device.seed(42);
    let mut graph = capture_train_fn(
        &device,
        batch.zeros_like(),
        batch.clone(),
        |state, input| {
            let mask = dropout.forward(input).inner();
            (state + mask.clone(), mask)
        },
    )
    .unwrap();
    #[cfg(all(any(feature = "cuda", feature = "wgpu"), not(feature = "flex")))]
    assert!(graph.is_hardware(), "{:?}", graph.capture_error());
    assert_eq!(graph.output().unwrap().into_data(), first);
    assert!(graph.advance(Tensor::<1>::ones([64], &device)).is_err());
    assert_eq!(graph.replay(batch).unwrap().into_data(), second);
    let sum = Tensor::<1>::from_data(first, &device) + Tensor::<1>::from_data(second, &device);
    assert_eq!(graph.state().unwrap().into_data(), sum.into_data());
}

#[test]
fn replay_refills_multiple_random_inputs_in_seed_order() {
    use burn::tensor::{Distribution, capture_train_fn};

    let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    let d = Device::default();
    let batch = Tensor::<2>::ones([3, 17], &d);
    let draw = |x: Tensor<2>| {
        let noise = x.random_like(Distribution::Normal(2., 0.25));
        let bias = x
            .clone()
            .sum_dim(1)
            .random_like(Distribution::Uniform(-2., -1.));
        (noise, bias + x)
    };

    d.seed(91);
    let expected = (0..3).map(|_| draw(batch.clone())).collect::<Vec<_>>();
    d.seed(91);
    let mut graph = capture_train_fn(&d, batch.clone(), batch.clone(), |state, input| {
        (state, draw(input))
    })
    .unwrap();
    let first = graph.output().unwrap();
    let second = graph.replay(batch.clone()).unwrap();
    let third = graph.replay(batch).unwrap();
    for ((a, b), (x, y)) in [first, second, third].into_iter().zip(expected) {
        assert_eq!(a.into_data(), x.into_data());
        assert_eq!(b.into_data(), y.into_data());
    }
}

#[cfg(feature = "train")]
mod supervised {
    use super::*;
    use burn::{
        data::{
            dataloader::{DataLoaderBuilder, batcher::Batcher},
            dataset::InMemDataset,
        },
        lr_scheduler::{LrScheduler, LrSchedulerRecord, noam::NoamLrSchedulerConfig},
        module::{Module, Param},
        optim::{AdamConfig, AdamWConfig, SgdConfig, momentum::MomentumConfig},
        tensor::GraphValue,
        train::{
            ExecutionStrategy, InferenceStep, Learner, MultiDeviceOptim, RegressionOutput,
            SupervisedTraining, TrainOutput, TrainStep, metric::LossMetric,
        },
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Module, Debug)]
    struct Model {
        weight: Param<Tensor<2>>,
    }

    #[derive(GraphValue, Clone, Debug)]
    struct Batch {
        values: Tensor<2>,
    }

    struct Batches;
    impl Batcher<usize, Batch> for Batches {
        fn batch(&self, items: Vec<usize>, device: &Device) -> Batch {
            let n = items[0];
            Batch {
                values: Tensor::full([n, 1], n as f32 * 0.25, device),
            }
        }
    }

    impl InferenceStep for Model {
        type Input = Batch;
        type Output = RegressionOutput;

        fn step(&self, batch: Batch) -> RegressionOutput {
            let prediction = self.weight.val() * batch.values.clone();
            let loss = (prediction.clone() - batch.values.clone()).square().mean();
            RegressionOutput::new(loss, prediction, batch.values)
        }
    }

    impl TrainStep for Model {
        type Input = Batch;
        type Output = RegressionOutput;

        fn step(&self, batch: Batch) -> TrainOutput<RegressionOutput> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            let output = InferenceStep::step(self, batch);
            TrainOutput::new(self, output.loss.backward(), output)
        }
    }

    // A user-defined scheduler can do arbitrary host work. Counting across
    // clones catches speculative calls during recording and shape changes.
    #[derive(Clone)]
    struct Counted {
        schedule: burn::lr_scheduler::module_lr_scheduler::ModuleLrScheduler,
        calls: std::sync::Arc<AtomicUsize>,
    }

    impl LrScheduler for Counted {
        fn step(&mut self) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.schedule.step().base()
        }

        fn to_record(&self) -> LrSchedulerRecord {
            self.schedule.to_record()
        }

        fn load_record(&mut self, record: LrSchedulerRecord) {
            self.schedule = self.schedule.clone().load_record(record);
        }
    }

    enum Case {
        Momentum,
        AccumulatedAdam,
        UnsupportedAdamW,
    }

    fn run(
        dir: &std::path::Path,
        capture: bool,
        case: Case,
        epochs: usize,
        checkpoint: Option<usize>,
    ) -> (f32, usize) {
        #[cfg(feature = "cuda")]
        let device = Device::cuda(burn::tensor::DeviceIndex::Default);
        #[cfg(not(feature = "cuda"))]
        let device = Device::default();
        let model = Model {
            weight: Param::from_tensor(Tensor::full([1, 1], 0.25, &device.clone().autodiff())),
        };
        let loader = |sizes| {
            DataLoaderBuilder::new(Batches)
                .batch_size(1)
                .build(InMemDataset::new(sizes))
        };
        let mut training = SupervisedTraining::new(
            dir,
            loader(vec![3, 3, 3, 3, 2, 3, 2, 2, 1]),
            loader(vec![3]),
        )
        .with_application_logger(None)
        .metrics(LossMetric::new())
        .with_default_checkpointers()
        .num_epochs(epochs);
        if let Some(epoch) = checkpoint {
            training = training.checkpoint(epoch);
        }
        if capture {
            training = training.with_graph_capture();
        }
        let optim = match case {
            Case::Momentum => {
                // AG News enumerates devices even on a single-GPU host.
                let strategy =
                    ExecutionStrategy::MultiDevice(vec![device], MultiDeviceOptim::OptimSharded);
                training = training.with_training_strategy(strategy.into());
                SgdConfig::new()
                    .with_momentum(Some(MomentumConfig::new().with_nesterov(true)))
                    .init()
            }
            Case::AccumulatedAdam => {
                training = training.grads_accumulation(2);
                AdamConfig::new().with_amsgrad(true).init()
            }
            Case::UnsupportedAdamW => AdamWConfig::new().init(),
        };
        let schedule = NoamLrSchedulerConfig::new(0.2)
            .with_model_size(4)
            .with_warmup_steps(4)
            .init()
            .unwrap();
        CALLS.store(0, Ordering::Relaxed);
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let schedule = Counted {
            schedule,
            calls: calls.clone(),
        };
        let result = training.launch(Learner::new(model, optim, schedule));
        assert!(result.error.is_none(), "{:?}", result.error);
        let updates_per_epoch = if matches!(case, Case::AccumulatedAdam) {
            5
        } else {
            9
        };
        assert_eq!(
            calls.load(Ordering::Relaxed),
            updates_per_epoch * (epochs - checkpoint.unwrap_or(0))
        );
        (
            result.model.weight.val().into_scalar::<f32>(),
            CALLS.load(Ordering::Relaxed),
        )
    }

    #[test]
    fn cached_shapes_and_eager_tail_share_momentum() {
        let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("burn-graph-sgd-{}", std::process::id()));
        let (eager, _) = run(&dir.join("eager"), false, Case::Momentum, 1, None);
        let (captured, calls) = run(&dir.join("captured"), true, Case::Momentum, 1, None);
        // Warm update, record 3, eager 2, record 2, eager tail.
        assert_eq!(calls, 5);
        assert!((captured - eager).abs() < 1e-5, "{captured} vs {eager}");
    }

    #[test]
    fn unsupported_optimizer_keeps_every_eager_update() {
        let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("burn-graph-fallback-{}", std::process::id()));
        let (eager, _) = run(&dir.join("eager"), false, Case::UnsupportedAdamW, 1, None);
        let (fallback, calls) = run(&dir.join("fallback"), true, Case::UnsupportedAdamW, 1, None);
        assert_eq!(calls, 9);
        assert!((fallback - eager).abs() < 1e-5);
    }

    #[test]
    fn partial_windows_and_resume_preserve_adam_and_scheduler() {
        let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("burn-graph-adam-{}", std::process::id()));
        let (eager, _) = run(&dir.join("eager"), false, Case::AccumulatedAdam, 2, None);
        let (captured, calls) = run(&dir.join("captured"), true, Case::AccumulatedAdam, 2, None);
        // The second epoch records the singleton and reuses both other shapes.
        assert_eq!(calls, 7);
        assert!((captured - eager).abs() < 1e-5, "{captured} vs {eager}");
        let resume = dir.join("resume");
        run(&resume, true, Case::AccumulatedAdam, 1, None);
        let (resumed, _) = run(&resume, true, Case::AccumulatedAdam, 2, Some(1));
        assert!((resumed - eager).abs() < 1e-5, "{resumed} vs {eager}");
    }
}

mod optimizer_extension {
    use super::*;
    use burn::{
        lr_scheduler::module_lr_scheduler::ModuleLrScheduler,
        nn::{Linear, LinearConfig},
        optim::{
            AdamConfig, CapturableOptimizer, GradientsParams, GroupOptimizer, MappableOptimizer,
            ModuleOptimizer, Optimizer, OptimizerGraph, OptimizerStateMapper, PreparedOptimizer,
            RecordState, TrainingGraphPlan,
        },
        tensor::GraphSession,
    };

    // The eager step is an ordinary Rust value. Graph support is optional.
    #[derive(Clone)]
    struct Scaled {
        capture: bool,
    }

    #[derive(Clone, RecordState)]
    struct Count {
        updates: usize,
    }

    impl Optimizer for Scaled {
        type State<const D: usize> = Count;

        fn group_optimizer(&self) -> Option<&dyn GroupOptimizer> {
            Some(self)
        }

        fn graph(&self) -> Option<OptimizerGraph> {
            self.capture.then(|| OptimizerGraph::new(self))
        }

        fn step<const D: usize>(
            &self,
            lr: f64,
            tensor: Tensor<D>,
            grad: Tensor<D>,
            state: Option<Count>,
        ) -> (Tensor<D>, Option<Count>) {
            self.step_prepared(lr, tensor, grad, state)
        }

        fn to_device<const D: usize>(state: Count, _: &Device) -> Count {
            state
        }
    }

    impl Scaled {
        fn update<const D: usize>(
            tensor: Tensor<D>,
            delta: Tensor<D>,
            state: Option<Count>,
        ) -> (Tensor<D>, Option<Count>) {
            let updates = state.map_or(1, |s| s.updates + 1);
            (tensor - delta, Some(Count { updates }))
        }
    }

    impl PreparedOptimizer for Scaled {
        type Step = f64;

        fn time<const D: usize>(state: &Count) -> usize {
            state.updates
        }

        fn prepare(&self, lr: f64, update: usize) -> f64 {
            lr * update as f64
        }

        fn apply<const D: usize>(
            &self,
            &factor: &f64,
            tensor: Tensor<D>,
            grad: Tensor<D>,
            state: Option<Count>,
        ) -> (Tensor<D>, Option<Count>) {
            Self::update(tensor, grad.mul_scalar(factor), state)
        }
    }

    impl MappableOptimizer for Scaled {
        fn map_state<const D: usize, M: OptimizerStateMapper>(state: Count, _: &M) -> Count {
            state
        }
    }

    impl CapturableOptimizer<1> for Scaled {
        fn graph_inputs(&self, lr: f64, update: usize) -> [f64; 1] {
            [self.prepare(lr, update)]
        }

        fn update_count<const D: usize>(state: &mut Count) -> Option<&mut usize> {
            Some(&mut state.updates)
        }

        fn apply_graph<const D: usize>(
            &self,
            [factor]: [Tensor<D>; 1],
            tensor: Tensor<D>,
            grad: Tensor<D>,
            state: Option<Count>,
        ) -> (Tensor<D>, Option<Count>) {
            Self::update(tensor, grad * factor, state)
        }
    }

    fn gradient(model: &Linear, weight: Tensor<2>) -> GradientsParams {
        let mut grads = GradientsParams::new();
        let bias = weight.clone().sum_dim(0).reshape([1]);
        grads.register(model.weight.id, weight);
        grads.register(model.bias.as_ref().unwrap().id, bias);
        grads
    }

    #[test]
    fn custom_optimizer_replays_host_values_and_resumes_at_the_next_update() {
        let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        let device = Device::default();
        let model = LinearConfig::new(2, 1).init(&device.clone().autodiff());
        let initial = model.bias.as_ref().unwrap().val().into_scalar::<f32>();
        let ones = || Tensor::<2>::ones([2, 1], &device);
        let scheduler = ModuleLrScheduler::new(0.5);
        let warm = |capture| {
            let mut optimizer = ModuleOptimizer::from(Scaled { capture });
            let model = optimizer.step(0.5, model.clone(), gradient(&model, ones()));
            (model, optimizer)
        };
        let (eager, optimizer) = warm(false);
        assert!(TrainingGraphPlan::new(&eager, &optimizer, &scheduler, false).is_none());

        let (model, optimizer) = warm(true);
        let (mut plan, state) =
            TrainingGraphPlan::new(&model, &optimizer, &scheduler, false).unwrap();
        let mut session = GraphSession::new(&device, state).unwrap();
        let mut recordings = 0;
        for (updates, rate) in [0.25, 0.125].into_iter().enumerate() {
            session
                .step_with_inputs(
                    ones(),
                    plan.inputs(rate, updates),
                    |state, batch, inputs| {
                        recordings += 1;
                        plan.batch(
                            state,
                            inputs,
                            |model| (gradient(model, batch.inner()), model.weight.val()),
                            |model, optimizer, grads| optimizer.step(rate, model, grads),
                        )
                    },
                )
                .unwrap();
        }
        assert_eq!(recordings, 1);
        #[cfg(all(feature = "cuda", not(feature = "flex")))]
        assert!(
            session.capture_error().is_none(),
            "{:?}",
            session.capture_error()
        );
        let (model, mut optimizer) = plan.restore(session.snapshot().unwrap(), 2);
        let grads = gradient(&model, ones());
        let model = optimizer.step(0.25, model, grads);
        let expected = initial - 2.0 * (0.5 + 2.0 * 0.25 + 3.0 * 0.125 + 4.0 * 0.25);
        assert!((model.bias.unwrap().val().into_scalar::<f32>() - expected).abs() < 1e-6);
    }

    #[test]
    fn adam_with_different_parameter_counts_declines_replay() {
        let _guard = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
        let device = Device::default();
        let model = LinearConfig::new(2, 1).init(&device.clone().autodiff());
        let ones = || Tensor::<2>::ones([2, 1], &device);
        let mut optimizer = AdamConfig::new().init();
        let mut partial = GradientsParams::new();
        partial.register(model.weight.id, ones());
        let model = optimizer.step(0.1, model, partial);
        let grads = gradient(&model, ones());
        let model = optimizer.step(0.1, model, grads);
        let scheduler = ModuleLrScheduler::new(0.1);
        assert!(TrainingGraphPlan::new(&model, &optimizer, &scheduler, false).is_none());
    }
}
