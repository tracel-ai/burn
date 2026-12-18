use crate::learner::base::Interrupter;
use crate::metric::processor::{EventProcessorTraining, LearnerEvent, TrainingItem};
use crate::{
    InferenceStep, Learner, LearnerModel, SupervisedTrainingEventProcessor, TrainLoader,
    ValidLoader,
};
use burn_core::data::dataloader::Progress;
use burn_optim::GradientsAccumulator;

/// A validation epoch.
#[derive(new)]
pub struct SingleDeviceValidEpoch<M: LearnerModel> {
    dataloader: ValidLoader<M>,
}

/// A training epoch.
pub struct SingleDeviceTrainEpoch<M: LearnerModel> {
    pub(super) dataloader: TrainLoader<M>,
    pub(super) grad_accumulation: Option<usize>,
    #[cfg(feature = "capture")]
    pub(super) capture: Option<super::capture::Factory<M>>,
    #[cfg(feature = "capture")]
    pub(super) replay: Option<Box<dyn super::capture::Replay<M>>>,
}

impl<M: LearnerModel> SingleDeviceValidEpoch<M> {
    /// Runs the validation epoch.
    ///
    /// # Arguments
    ///
    /// * `model` - The model to validate.
    /// * `processor` - The event processor to use.
    pub fn run(
        &self,
        learner: &Learner<M>,
        global_progress: &Progress,
        processor: &mut SupervisedTrainingEventProcessor<M>,
        interrupter: &Interrupter,
    ) {
        let epoch = global_progress.items_processed;
        log::info!("Executing validation step for epoch {}", epoch);
        let model = learner.model().valid();

        let mut iterator = self.dataloader.iter();
        interrupter.fail_on_error(processor.process_valid(LearnerEvent::StartSplit {
            epoch_number: epoch,
            progress: iterator.progress(),
        }));
        let mut iteration = 0;

        while !interrupter.should_stop() {
            let Some(item) = iterator.next() else { break };
            let item = match item {
                Ok(item) => item,
                Err(err) => {
                    interrupter.fail(err);
                    break;
                }
            };
            let progress = iterator.progress();
            iteration += 1;

            let item = InferenceStep::step(&model, item);
            let item = TrainingItem::new(item, progress, Some(iteration), None);

            interrupter.fail_on_error(processor.process_valid(LearnerEvent::ProcessedItem(item)));

            if interrupter.should_stop() {
                break;
            }
        }
        interrupter.fail_on_error(processor.flush());

        let mut progress = iterator.progress();
        if !interrupter.should_stop() {
            progress.resolve_total();
        }
        interrupter
            .fail_on_error(processor.process_valid(LearnerEvent::EndSplit { epoch, progress }));
        interrupter.fail_on_error(processor.flush());
    }
}

impl<M: LearnerModel> SingleDeviceTrainEpoch<M> {
    /// Runs the training epoch.
    ///
    /// # Arguments
    ///
    /// * `model` - The model to train.
    /// * `optim` - The optimizer to use.
    /// * `scheduler` - The learning rate scheduler to use.
    /// * `processor` - The event processor to use.
    ///
    /// # Returns
    ///
    /// The trained model and the optimizer.
    pub fn run(
        &mut self,
        learner: &mut Learner<M>,
        global_progress: &Progress,
        processor: &mut SupervisedTrainingEventProcessor<M>,
        interrupter: &Interrupter,
    ) {
        let epoch = global_progress.items_processed;
        log::info!("Executing training step for epoch {}", epoch,);

        // Single device / dataloader
        let loader = self.dataloader.clone();
        let mut iterator = loader.iter();
        interrupter.fail_on_error(processor.process_train(LearnerEvent::StartSplit {
            epoch_number: epoch,
            progress: iterator.progress(),
        }));
        let mut iteration = 0;
        let mut accumulator = GradientsAccumulator::new();
        let mut accumulation_current = 0;

        while !interrupter.should_stop() {
            let item = match iterator.next() {
                Some(Ok(item)) => item,
                None => break,
                Some(Err(err)) => {
                    interrupter.fail(err);
                    break;
                }
            };
            iteration += 1;
            log::info!("Iteration {iteration}");

            let progress = iterator.progress();
            let mut eager = |batch| {
                let output = learner.train_step(batch);
                if self.grad_accumulation.is_some() {
                    accumulator.accumulate(&learner.model(), output.grads);
                    (output.item, None)
                } else {
                    (output.item, Some(output.grads))
                }
            };
            #[cfg(feature = "capture")]
            let (item, grads) = match &mut self.replay {
                Some(graph) => match graph.batch(learner, item) {
                    Ok(output) => (output, None),
                    Err(error) => {
                        interrupter.fail(crate::TrainingError::Graph(error));
                        break;
                    }
                },
                None => eager(item),
            };
            #[cfg(not(feature = "capture"))]
            let (item, grads) = eager(item);
            accumulation_current += 1;
            if accumulation_current >= self.grad_accumulation.unwrap_or(1) {
                self.update(learner, grads, &mut accumulator, processor, interrupter);
                accumulation_current = 0;
            }

            let item =
                TrainingItem::new(item, progress, Some(iteration), Some(learner.lr_current()));

            interrupter.fail_on_error(processor.process_train(LearnerEvent::ProcessedItem(item)));

            if interrupter.should_stop() {
                break;
            }
        }
        // Drain pending reports before deciding whether to apply the final window.
        interrupter.fail_on_error(processor.flush());
        if accumulation_current > 0 && !interrupter.should_stop() {
            self.update(learner, None, &mut accumulator, processor, interrupter);
        }
        #[cfg(feature = "capture")]
        if let Some(graph) = &mut self.replay {
            interrupter.fail_on_error(graph.export(learner).map_err(crate::TrainingError::Graph));
        }

        let mut progress = iterator.progress();
        if !interrupter.should_stop() {
            progress.resolve_total();
        }
        interrupter
            .fail_on_error(processor.process_train(LearnerEvent::EndSplit { epoch, progress }));
        interrupter.fail_on_error(processor.flush());
    }

    fn update(
        &mut self,
        learner: &mut Learner<M>,
        grads: Option<burn_optim::GradientsParams>,
        accumulator: &mut GradientsAccumulator<M>,
        processor: &mut SupervisedTrainingEventProcessor<M>,
        interrupter: &Interrupter,
    ) {
        #[cfg(feature = "capture")]
        if let Some(graph) = &mut self.replay {
            if let Err(error) = graph.update(learner) {
                interrupter.fail(crate::TrainingError::Graph(error));
                return;
            }
        } else {
            learner.lr_step();
            learner.optimizer_step(grads.unwrap_or_else(|| accumulator.grads()));
            if let Some(initialize) = self.capture.take() {
                match initialize(learner, self.grad_accumulation.is_some()) {
                    Ok(Some(graph)) => self.replay = Some(graph),
                    Ok(None) => log::warn!(
                        "Unsupported training configuration for graph capture. Running eagerly."
                    ),
                    Err(error) => interrupter.fail(crate::TrainingError::Graph(error)),
                }
            }
        }
        #[cfg(not(feature = "capture"))]
        {
            learner.lr_step();
            learner.optimizer_step(grads.unwrap_or_else(|| accumulator.grads()));
        }

        interrupter.fail_on_error(processor.process_train(LearnerEvent::OptimizerStep(
            crate::metric::optimizer::OptimizerStepOutput::new(learner.lr_current()),
        )));
    }
}
