//! The factory carries GraphValue bounds only on the opt-in builder method.
//! Each device worker creates its session locally, after restoring checkpoints.
use crate::{Learner, LearnerModel, TrainStep, TrainingModelInput, TrainingModelOutput};
use burn_core::tensor::{ExecutionError, GradientCheckpointingStrategy, GraphSession, GraphValue};
use burn_optim::TrainingGraphPlan;

pub(crate) type Factory<M> =
    fn(&Learner<M>, bool) -> Result<Option<Box<dyn Replay<M>>>, ExecutionError>;

pub(crate) trait Replay<M: LearnerModel> {
    fn batch(
        &mut self,
        learner: &mut Learner<M>,
        batch: TrainingModelInput<M>,
    ) -> Result<TrainingModelOutput<M>, ExecutionError>;
    fn update(&mut self, learner: &mut Learner<M>) -> Result<(), ExecutionError>;
    fn export(&mut self, learner: &mut Learner<M>) -> Result<(), ExecutionError>;
}

struct Captured<M: LearnerModel> {
    plan: TrainingGraphPlan<M>,
    graphs: GraphSession<TrainingModelInput<M>, TrainingModelOutput<M>>,
    accumulate: bool,
    updates: usize,
}

pub(crate) fn initialize<M: LearnerModel>(
    learner: &Learner<M>,
    accumulate: bool,
) -> Result<Option<Box<dyn Replay<M>>>, ExecutionError>
where
    TrainingModelInput<M>: GraphValue,
    TrainingModelOutput<M>: GraphValue,
{
    let devices = learner.model.devices();
    let [device] = devices.as_slice() else {
        return Ok(None);
    };
    if !matches!(
        device.gradient_checkpointing_strategy(),
        None | Some(GradientCheckpointingStrategy::Disabled)
    ) {
        return Ok(None);
    }
    let Some((plan, state)) = TrainingGraphPlan::new(
        &learner.model,
        &learner.optim,
        &learner.lr_scheduler,
        accumulate,
    ) else {
        return Ok(None);
    };
    Ok(Some(Box::new(Captured {
        plan,
        graphs: GraphSession::new(device, state)?,
        accumulate,
        updates: 0,
    })))
}

impl<M: LearnerModel> Replay<M> for Captured<M>
where
    TrainingModelInput<M>: GraphValue,
    TrainingModelOutput<M>: GraphValue,
{
    fn batch(
        &mut self,
        learner: &mut Learner<M>,
        batch: TrainingModelInput<M>,
    ) -> Result<TrainingModelOutput<M>, ExecutionError> {
        let train = |model: &M, batch| {
            let output = TrainStep::step(model, batch);
            (output.grads, output.item)
        };
        if self.accumulate {
            return self.graphs.step(batch, |state, batch| {
                self.plan.accumulate(state, |model| train(model, batch))
            });
        }
        learner.lr_step();
        let lr = learner.lr_current();
        let inputs = self.plan.inputs(lr.base(), self.updates);
        self.graphs
            .step_with_inputs(batch, inputs, |state, batch, inputs| {
                self.plan.batch(
                    state,
                    inputs,
                    |model| train(model, batch),
                    |model, optim, grads| model.optimize(optim, lr, grads),
                )
            })
    }

    fn update(&mut self, learner: &mut Learner<M>) -> Result<(), ExecutionError> {
        if self.accumulate {
            learner.lr_step();
            let lr = learner.lr_current();
            let inputs = self.plan.inputs(lr.base(), self.updates);
            self.graphs.update_with_inputs(inputs, |state, inputs| {
                self.plan.update(state, inputs, |model, optim, grads| {
                    model.optimize(optim, lr, grads)
                })
            })?;
        }
        self.updates += 1;
        Ok(())
    }

    fn export(&mut self, learner: &mut Learner<M>) -> Result<(), ExecutionError> {
        if let Some(error) = self.graphs.capture_error() {
            log::info!("Training used interpreted replay for at least one graph: {error}");
        } else if self.updates > 0 {
            log::info!("Training used device graph replay");
        }
        (learner.model, learner.optim) = self.plan.restore(self.graphs.snapshot()?, self.updates);
        Ok(())
    }
}
