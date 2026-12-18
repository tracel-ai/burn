use crate::checkpoint::{
    AsyncCheckpointer, Checkpointer, CheckpointingStrategy, ComposedCheckpointingStrategy,
    FileCheckpointer, KeepLastNCheckpoints, MetricCheckpointingStrategy,
};
use crate::learner::EarlyStoppingStrategy;
use crate::learner::base::Interrupter;
use crate::logger::{FileMetricLogger, MetricLogger, TrainingProgressLogger};
use crate::metric::optimizer::{LearningRateGroupMetric, LearningRateMetric, OptimizerStepOutput};
use crate::metric::processor::{
    AsyncProcessorTraining, FullEventProcessorTraining, MetricsTraining,
};
use crate::metric::store::{Aggregate, Direction, EventStoreClient, LogEventStore, Split};
use crate::metric::{Adaptor, LossMetric, Metric, Numeric};
use crate::multi::MultiDeviceLearningStrategy;
use crate::renderer::{MetricsRenderer, default_renderer};
use crate::single::SingleDeviceTrainingStrategy;
use crate::{
    ApplicationLoggerInstaller, EarlyStoppingStrategyRef, ExecutionStrategy,
    FileApplicationLoggerInstaller, InferenceModelInput, InferenceModelOutput, InferenceStep,
    LearnerEvent, LearnerModel, LearnerSummaryConfig, LearningCheckpointer, LearningResult,
    TrainStep, TrainingComponents, TrainingModelInput, TrainingModelOutput, TrainingStrategy,
};
use crate::{Learner, SupervisedLearningStrategy};
use burn_core::data::dataloader::DataLoader;
use burn_core::store::ModuleRecord;
use burn_core::tensor::Device;
use burn_optim::OptimizerRecord;
use burn_optim::lr_scheduler::LrSchedulerRecord;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A reference to the training split [DataLoader](DataLoader).
pub type TrainLoader<M> = Arc<dyn DataLoader<TrainingModelInput<M>>>;
/// A reference to the validation split [DataLoader](DataLoader).
pub type ValidLoader<M> = Arc<dyn DataLoader<InferenceModelInput<M>>>;
/// The event processor type for supervised learning.
pub type SupervisedTrainingEventProcessor<M> = AsyncProcessorTraining<
    LearnerEvent<TrainingModelOutput<M>>,
    LearnerEvent<InferenceModelOutput<M>>,
>;

/// Structure to configure and launch supervised learning trainings.
pub struct SupervisedTraining<M: LearnerModel> {
    // Not that complex. Extracting into another type would only make it more confusing.
    #[allow(clippy::type_complexity)]
    checkpointers: Option<(
        AsyncCheckpointer<ModuleRecord>,
        AsyncCheckpointer<OptimizerRecord>,
        AsyncCheckpointer<LrSchedulerRecord>,
    )>,
    num_epochs: usize,
    checkpoint: Option<usize>,
    directory: PathBuf,
    grad_accumulation: Option<usize>,
    grad_checkpointing: bool,
    #[cfg(feature = "capture")]
    capture: Option<crate::single::capture::Factory<M>>,
    renderer: Option<Box<dyn MetricsRenderer + 'static>>,
    metrics: MetricsTraining<TrainingModelOutput<M>, InferenceModelOutput<M>>,
    learning_rate_metric: bool,
    event_store: LogEventStore,
    interrupter: Interrupter,
    tracing_logger: Option<Box<dyn ApplicationLoggerInstaller>>,
    checkpointer_strategy: Box<dyn CheckpointingStrategy>,
    early_stopping: Option<EarlyStoppingStrategyRef>,
    training_strategy: Option<TrainingStrategy<M>>,
    dataloader_train: TrainLoader<M>,
    dataloader_valid: ValidLoader<M>,
    // Use BTreeSet instead of HashSet for consistent (alphabetical) iteration order
    summary_metrics: BTreeSet<String>,
    summary: bool,
    progress_logger: Option<Box<dyn TrainingProgressLogger>>,
    label: Option<String>,
}

impl<M: LearnerModel> SupervisedTraining<M> {
    /// Creates a new runner for a supervised training.
    ///
    /// # Arguments
    ///
    /// * `directory` - The directory to save the checkpoints.
    /// * `dataloader_train` - The dataloader for the training split.
    /// * `dataloader_valid` - The dataloader for the validation split.
    pub fn new(
        directory: impl AsRef<Path>,
        dataloader_train: Arc<dyn DataLoader<<M as TrainStep>::Input>>,
        dataloader_valid: Arc<dyn DataLoader<<M as InferenceStep>::Input>>,
    ) -> Self {
        let directory = directory.as_ref().to_path_buf();
        let experiment_log_file = directory.join("experiment.log");
        Self {
            num_epochs: 1,
            checkpoint: None,
            checkpointers: None,
            directory,
            grad_accumulation: None,
            grad_checkpointing: false,
            #[cfg(feature = "capture")]
            capture: None,
            metrics: MetricsTraining::default(),
            learning_rate_metric: false,
            event_store: LogEventStore::default(),
            renderer: None,
            interrupter: Interrupter::new(),
            tracing_logger: Some(Box::new(FileApplicationLoggerInstaller::new(
                experiment_log_file,
            ))),
            checkpointer_strategy: Box::new(
                ComposedCheckpointingStrategy::builder()
                    .add(KeepLastNCheckpoints::new(2))
                    .add(MetricCheckpointingStrategy::new(
                        &LossMetric::new(), // default to valid loss
                        Aggregate::Mean,
                        Direction::Lowest,
                        Split::Valid,
                    ))
                    .build(),
            ),
            early_stopping: None,
            training_strategy: None,
            summary_metrics: BTreeSet::new(),
            summary: false,
            dataloader_train,
            dataloader_valid,
            progress_logger: None,
            label: None,
        }
    }
}

impl<M: LearnerModel> SupervisedTraining<M> {
    /// Replace the default training strategy (SingleDeviceTrainingStrategy) with the provided one.
    ///
    /// # Arguments
    ///
    /// * `training_strategy` - The training strategy.
    pub fn with_training_strategy(mut self, training_strategy: TrainingStrategy<M>) -> Self {
        self.training_strategy = Some(training_strategy);
        self
    }

    /// Replace the default metric loggers with the provided ones.
    ///
    /// # Arguments
    ///
    /// * `logger` - The training logger.
    pub fn with_metric_logger<ML>(mut self, logger: ML) -> Self
    where
        ML: MetricLogger + 'static,
    {
        self.event_store.register_logger(logger);
        self
    }

    /// Register a progress logger to track and store training progress.
    ///
    /// # Example
    ///
    /// ```ignore
    /// // `MyTrainingProgressLogger` is a user-defined type that implements
    /// // `burn_train::logger::TrainingProgressLogger`.
    /// let learner = SupervisedTraining::new(...)
    ///     .with_progress_logger(MyTrainingProgressLogger);
    /// ```
    pub fn with_progress_logger<PL>(mut self, logger: PL) -> Self
    where
        PL: TrainingProgressLogger + 'static,
    {
        self.progress_logger = Some(Box::new(logger));
        self
    }

    /// Update the checkpointing_strategy.
    pub fn with_checkpointing_strategy<CS: CheckpointingStrategy + 'static>(
        mut self,
        strategy: CS,
    ) -> Self {
        self.checkpointer_strategy = Box::new(strategy);
        self
    }

    /// Replace the default CLI renderer with a custom one.
    ///
    /// # Arguments
    ///
    /// * `renderer` - The custom renderer.
    pub fn renderer(mut self, renderer: Box<dyn MetricsRenderer + 'static>) -> Self {
        self.renderer = Some(renderer);
        self
    }

    /// Register metrics that consume model outputs for training and validation,
    /// and metrics that consume optimizer-step values for training.
    /// Accepts a single metric or a tuple, such as `(LossMetric::new(), LearningRateMetric::new())`.
    /// Associate custom metrics with optimizer updates using [`OnOptimizerStep::with`].
    pub fn metrics<Me: MetricRegistration<M>>(self, metrics: Me) -> Self {
        metrics.register(self)
    }

    /// Register text metrics for training and validation, or only optimizer updates when
    /// associated through [`OnOptimizerStep::with`]. Accepts a single metric or a tuple.
    pub fn metrics_text<Me: TextMetricRegistration<M>>(self, metrics: Me) -> Self {
        metrics.register(self)
    }

    /// Register a training metric.
    pub fn metric_train<Me: Metric + 'static>(mut self, metric: Me) -> Self
    where
        TrainingModelOutput<M>: Adaptor<Me::Input>,
    {
        self.metrics.register_train_metric(metric);
        self
    }

    /// Register a validation metric.
    pub fn metric_valid<Me: Metric + 'static>(mut self, metric: Me) -> Self
    where
        InferenceModelOutput<M>: Adaptor<Me::Input>,
    {
        self.metrics.register_valid_metric(metric);
        self
    }

    /// Enable gradients accumulation.
    ///
    /// # Notes
    ///
    /// When you enable gradients accumulation, the gradients object used by the optimizer will be
    /// the sum of all gradients generated by each backward pass. It might be a good idea to
    /// reduce the learning to compensate.
    ///
    /// The effect is similar to increasing the `batch size` and the `learning rate` by the `accumulation`
    /// amount.
    ///
    /// # Panics
    ///
    /// Panics if `accumulation` is zero.
    pub fn grads_accumulation(mut self, accumulation: usize) -> Self {
        assert!(
            accumulation > 0,
            "Gradient accumulation must be greater than zero."
        );
        self.grad_accumulation = Some(accumulation);
        self
    }

    /// Record training steps on one device, reusing graphs for recurring batch shapes.
    ///
    /// The first optimizer update runs eagerly to initialize or restore optimizer state.
    /// Later updates reuse the model, optimizer and accumulated gradients across recordings.
    /// A new shape can run eagerly without discarding the existing recordings.
    ///
    /// Use tensor-only steps with stable parameter participation. Rust side effects and
    /// branches in the step run only when recording or executing eagerly. Use the supplied
    /// learning rate unchanged in custom optimization hooks. Multi-device strategies,
    /// gradient checkpointing and unsupported optimizer policies continue eagerly.
    #[cfg(feature = "capture")]
    pub fn with_graph_capture(mut self) -> Self
    where
        TrainingModelInput<M>: burn_core::tensor::GraphValue,
        TrainingModelOutput<M>: burn_core::tensor::GraphValue,
    {
        self.capture = Some(crate::single::capture::initialize);
        self
    }

    /// Enables autodiff checkpointing.
    ///
    /// # Notes
    /// Gradient checkpointing recomputes activations during backpropagation for operations
    /// marked as memory-bound, while compute-bound operations still cache their
    /// output. This reduces peak memory usage at the cost of additional computation
    /// for memory-bound ops.
    pub fn gradient_checkpointing(mut self) -> Self {
        self.grad_checkpointing = true;
        self
    }

    /// Register a [numeric](crate::metric::Numeric) training [metric](Metric).
    pub fn metric_train_numeric<Me>(mut self, metric: Me) -> Self
    where
        Me: Metric + Numeric + 'static,
        TrainingModelOutput<M>: Adaptor<Me::Input>,
    {
        self.summary_metrics.insert(metric.name().to_string());
        self.metrics.register_train_metric_numeric(metric);
        self
    }

    /// Register a [numeric](crate::metric::Numeric) validation [metric](Metric).
    pub fn metric_valid_numeric<Me: Metric + Numeric + 'static>(mut self, metric: Me) -> Self
    where
        InferenceModelOutput<M>: Adaptor<Me::Input>,
    {
        self.summary_metrics.insert(metric.name().to_string());
        self.metrics.register_valid_metric_numeric(metric);
        self
    }

    /// The number of epochs the training should last.
    pub fn num_epochs(mut self, num_epochs: usize) -> Self {
        self.num_epochs = num_epochs;
        self
    }

    /// The epoch from which the training must resume.
    pub fn checkpoint(mut self, checkpoint: usize) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    /// Provides a handle that can be used to interrupt training.
    pub fn interrupter(&self) -> Interrupter {
        self.interrupter.clone()
    }

    /// Override the handle for stopping training with an externally provided handle
    pub fn with_interrupter(mut self, interrupter: Interrupter) -> Self {
        self.interrupter = interrupter;
        self
    }

    /// Register an [early stopping strategy](EarlyStoppingStrategy) to stop the training when the
    /// conditions are meet.
    pub fn early_stopping<Strategy>(mut self, strategy: Strategy) -> Self
    where
        Strategy: EarlyStoppingStrategy + Clone + Send + Sync + 'static,
    {
        self.early_stopping = Some(Box::new(strategy));
        self
    }

    /// By default, Rust logs are captured and written into
    /// `experiment.log`. If disabled, standard Rust log handling
    /// will apply.
    pub fn with_application_logger(
        mut self,
        logger: Option<Box<dyn ApplicationLoggerInstaller>>,
    ) -> Self {
        self.tracing_logger = logger;
        self
    }

    /// Register a checkpointer that will save the [optimizer](burn_optim::ModuleOptimizer), the
    /// [model](LearnerModel) and the [learning rate scheduler](burn_optim::lr_scheduler::module_lr_scheduler::ModuleLrScheduler) to separate burnpack files.
    pub fn with_default_checkpointers(mut self) -> Self {
        let checkpoint_dir = self.directory.join("checkpoint");
        let checkpointer_model = FileCheckpointer::new(&checkpoint_dir, "model");
        let checkpointer_optimizer = FileCheckpointer::new(&checkpoint_dir, "optim");
        let checkpointer_scheduler = FileCheckpointer::new(&checkpoint_dir, "scheduler");

        self.checkpointers = Some((
            AsyncCheckpointer::new(checkpointer_model),
            AsyncCheckpointer::new(checkpointer_optimizer),
            AsyncCheckpointer::new(checkpointer_scheduler),
        ));

        self
    }

    /// Register your own checkpointers that will save the [optimizer](burn_optim::ModuleOptimizer), the
    /// [model](LearnerModel) and the [learning rate scheduler](burn_optim::lr_scheduler::module_lr_scheduler::ModuleLrScheduler) to separate burnpack files.
    pub fn with_custom_checkpointers<CM, CO, CL>(
        mut self,
        module_checkpointer: CM,
        optimizer_checkpointer: CO,
        lr_checkpointer: CL,
    ) -> Self
    where
        CM: Checkpointer<ModuleRecord> + 'static,
        CO: Checkpointer<OptimizerRecord> + 'static,
        CL: Checkpointer<LrSchedulerRecord> + 'static,
    {
        self.checkpointers = Some((
            AsyncCheckpointer::new(module_checkpointer),
            AsyncCheckpointer::new(optimizer_checkpointer),
            AsyncCheckpointer::new(lr_checkpointer),
        ));

        self
    }

    /// Enable the training summary report.
    ///
    /// The summary will be displayed after `.fit()`, when the renderer is dropped.
    pub fn summary(mut self) -> Self {
        self.summary = true;
        self
    }

    /// Set a label for this training, making it easier to differentiate multiple runs.
    pub fn label(mut self, label: &str) -> Self {
        self.label = Some(label.to_string());
        self
    }
}

impl<M: LearnerModel> SupervisedTraining<M> {
    /// Launch this training with the given [Learner](Learner).
    pub fn launch(mut self, mut learner: Learner<M>) -> LearningResult<M> {
        if self.learning_rate_metric {
            for group in 0..learner.lr_num_groups() {
                self = self.metrics(OnOptimizerStep::with(LearningRateGroupMetric::new(group)));
            }
        }
        if self.tracing_logger.is_some()
            && let Err(e) = self.tracing_logger.as_ref().unwrap().install()
        {
            log::warn!("Failed to install the experiment logger: {e}");
        }
        let renderer = self
            .renderer
            .unwrap_or_else(|| default_renderer(self.interrupter.clone(), self.checkpoint));

        let checkpointer = self.checkpointers.map(|(model, optim, scheduler)| {
            LearningCheckpointer::new(
                model.with_interrupter(self.interrupter.clone()),
                optim.with_interrupter(self.interrupter.clone()),
                scheduler.with_interrupter(self.interrupter.clone()),
                self.checkpointer_strategy,
            )
        });

        if let Some(epoch) = self.checkpoint
            && let Some(checkpointer) = &checkpointer
            && let Err(error) = checkpointer.restore(&mut learner, epoch)
        {
            self.interrupter.fail(error);
            return LearningResult {
                model: learner.model.valid(),
                renderer,
                interrupted: None,
                error: self.interrupter.error(),
            };
        }

        if !self.event_store.has_loggers() {
            self.event_store
                .register_logger(FileMetricLogger::new(self.directory.clone()));
        }

        let event_store = Arc::new(EventStoreClient::new(self.event_store));
        let full_processor =
            FullEventProcessorTraining::new(self.metrics, renderer, event_store.clone());
        let full_processor = match self.progress_logger {
            Some(logger) => full_processor.with_progress_logger(logger),
            None => full_processor,
        };
        let event_processor = AsyncProcessorTraining::new(full_processor);

        let summary = if self.summary {
            Some(LearnerSummaryConfig {
                directory: self.directory,
                metrics: self.summary_metrics.into_iter().collect::<Vec<_>>(),
            })
        } else {
            None
        };

        let components = TrainingComponents {
            checkpoint: self.checkpoint,
            checkpointer,
            interrupter: self.interrupter,
            early_stopping: self.early_stopping,
            event_processor,
            event_store,
            num_epochs: self.num_epochs,
            grad_accumulation: self.grad_accumulation,
            summary,
            label: self.label,
        };

        // Default to single device based on model
        let training_strategy = self.training_strategy.unwrap_or(TrainingStrategy::Default(
            ExecutionStrategy::SingleDevice(autodiff_device(
                learner.model.devices()[0].clone(),
                self.grad_checkpointing,
            )),
        ));

        // A multi-device request can resolve to a single available device.
        let training_strategy = match training_strategy {
            TrainingStrategy::Default(ExecutionStrategy::MultiDevice(devices, _))
                if devices.len() == 1 =>
            {
                TrainingStrategy::Default(ExecutionStrategy::SingleDevice(devices[0].clone()))
            }
            strategy => strategy,
        };
        #[cfg(feature = "capture")]
        if self.capture.is_some()
            && !matches!(
                &training_strategy,
                TrainingStrategy::Default(ExecutionStrategy::SingleDevice(_))
            )
        {
            log::warn!("Graph capture requires the single-device strategy. Running eagerly.");
        }
        match training_strategy {
            TrainingStrategy::Custom(learning_paradigm) => learning_paradigm.train(
                learner,
                self.dataloader_train,
                self.dataloader_valid,
                components,
            ),
            TrainingStrategy::Default(strategy) => match strategy {
                ExecutionStrategy::SingleDevice(device) => {
                    let single_device = SingleDeviceTrainingStrategy::new(autodiff_device(
                        device,
                        self.grad_checkpointing,
                    ));
                    #[cfg(feature = "capture")]
                    let single_device = single_device.with_capture(self.capture);
                    single_device.train(
                        learner,
                        self.dataloader_train,
                        self.dataloader_valid,
                        components,
                    )
                }
                ExecutionStrategy::MultiDevice(devices, multi_device_optim) => {
                    let strategy = MultiDeviceLearningStrategy::new(
                        devices
                            .into_iter()
                            .map(|d| autodiff_device(d, self.grad_checkpointing))
                            .collect(),
                        multi_device_optim,
                    );
                    strategy.train(
                        learner,
                        self.dataloader_train,
                        self.dataloader_valid,
                        components,
                    )
                }
                ExecutionStrategy::DistributedDataParallel { devices, context } => {
                    use crate::ddp::DdpTrainingStrategy;

                    let ddp = DdpTrainingStrategy::new(
                        devices
                            .into_iter()
                            .map(|d| autodiff_device(d, self.grad_checkpointing))
                            .collect(),
                        context,
                    );
                    ddp.train(
                        learner,
                        self.dataloader_train,
                        self.dataloader_valid,
                        components,
                    )
                }
            },
        }
    }
}

// Validate the autodiff device property and enable grad checkpointing.
fn autodiff_device(mut device: Device, grad_checkpointing: bool) -> Device {
    if !device.is_autodiff() {
        device = device.autodiff();
    }

    if grad_checkpointing {
        device = device.gradient_checkpointing();
    }

    device
}

/// Associates one metric or a tuple with applied optimizer updates.
///
/// Register through [`SupervisedTraining::metrics`] or [`SupervisedTraining::metrics_text`].
/// Inputs are adapted from [`OptimizerStepOutput`]; metadata includes learning rates and counts
/// optimizer updates within the training split.
///
/// Metrics are finalized and cleared at split end, including interrupted or failed splits.
/// Finalization is skipped when no optimizer-step events were received.
#[derive(Debug)]
pub struct OnOptimizerStep<T> {
    metrics: T,
}

impl<T> OnOptimizerStep<T> {
    /// Associate a single metric or a tuple of up to six metrics with optimizer-step events.
    pub fn with(metrics: T) -> Self {
        Self { metrics }
    }
}

/// Registers one metric or a tuple of metrics with their respective event sources.
pub trait MetricRegistration<M: LearnerModel>: Sized {
    /// Register the metrics.
    fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M>;
}

impl<M, Me> MetricRegistration<M> for Me
where
    M: LearnerModel,
    Me: Metric + Numeric + 'static,
    TrainingModelOutput<M>: Adaptor<Me::Input>,
    InferenceModelOutput<M>: Adaptor<Me::Input>,
{
    fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
        builder
            .metric_train_numeric(self.clone())
            .metric_valid_numeric(self)
    }
}

impl<M: LearnerModel> MetricRegistration<M> for LearningRateMetric {
    fn register(self, mut builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
        builder.learning_rate_metric = true;
        builder
    }
}

impl<M, Me> MetricRegistration<M> for OnOptimizerStep<Me>
where
    M: LearnerModel,
    Me: Metric + Numeric + 'static,
    OptimizerStepOutput: Adaptor<Me::Input>,
{
    fn register(self, mut builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
        builder
            .summary_metrics
            .insert(self.metrics.name().to_string());
        builder
            .metrics
            .register_optimizer_metric_numeric(self.metrics);
        builder
    }
}

/// Registers text metrics with their respective event sources.
pub trait TextMetricRegistration<M: LearnerModel>: Sized {
    /// Register the metrics.
    fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M>;
}

impl<M, Me> TextMetricRegistration<M> for Me
where
    M: LearnerModel,
    Me: Metric + 'static,
    TrainingModelOutput<M>: Adaptor<Me::Input>,
    InferenceModelOutput<M>: Adaptor<Me::Input>,
{
    fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
        builder.metric_train(self.clone()).metric_valid(self)
    }
}

impl<M, Me> TextMetricRegistration<M> for OnOptimizerStep<Me>
where
    M: LearnerModel,
    Me: Metric + 'static,
    OptimizerStepOutput: Adaptor<Me::Input>,
{
    fn register(self, mut builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
        builder.metrics.register_optimizer_metric(self.metrics);
        builder
    }
}

macro_rules! gen_tuple {
    ($($Me:ident),*) => {
        impl<$($Me,)* M: LearnerModel> TextMetricRegistration<M> for ($($Me,)*)
        where
            $($Me: TextMetricRegistration<M>,)*
        {
            #[allow(non_snake_case)]
            fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
                let ($($Me,)*) = self;
                $(let builder = TextMetricRegistration::register($Me, builder);)*
                builder
            }
        }

        impl<$($Me,)* M: LearnerModel> MetricRegistration<M> for ($($Me,)*)
        where
            $($Me: MetricRegistration<M>,)*
        {
            #[allow(non_snake_case)]
            fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
                let ($($Me,)*) = self;
                $(let builder = MetricRegistration::register($Me, builder);)*
                builder
            }
        }

        impl<$($Me,)* M: LearnerModel> MetricRegistration<M> for OnOptimizerStep<($($Me,)*)>
        where
            $($Me: Metric + Numeric + 'static,)*
            $(OptimizerStepOutput: Adaptor<$Me::Input>,)*
        {
            #[allow(non_snake_case)]
            fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
                let ($($Me,)*) = self.metrics;
                $(let builder = MetricRegistration::register(OnOptimizerStep::with($Me), builder);)*
                builder
            }
        }

        impl<$($Me,)* M: LearnerModel> TextMetricRegistration<M> for OnOptimizerStep<($($Me,)*)>
        where
            $($Me: Metric + 'static,)*
            $(OptimizerStepOutput: Adaptor<$Me::Input>,)*
        {
            #[allow(non_snake_case)]
            fn register(self, builder: SupervisedTraining<M>) -> SupervisedTraining<M> {
                let ($($Me,)*) = self.metrics;
                $(let builder = TextMetricRegistration::register(OnOptimizerStep::with($Me), builder);)*
                builder
            }
        }
    };
}

gen_tuple!(M1);
gen_tuple!(M1, M2);
gen_tuple!(M1, M2, M3);
gen_tuple!(M1, M2, M3, M4);
gen_tuple!(M1, M2, M3, M4, M5);
gen_tuple!(M1, M2, M3, M4, M5, M6);
