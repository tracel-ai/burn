use super::CheckpointingStrategy;
use crate::{
    checkpoint::CheckpointingAction,
    metric::{
        Metric, MetricName,
        store::{Aggregate, Direction, EventStoreClient, Split},
    },
};

/// Keep the best checkpoint based on a metric.
pub struct MetricCheckpointingStrategy {
    current: Option<usize>,
    aggregate: Aggregate,
    direction: Direction,
    split: Split,
    name: MetricName,
}

impl MetricCheckpointingStrategy {
    /// Create a new metric checkpointing strategy.
    pub fn new<M>(metric: &M, aggregate: Aggregate, direction: Direction, split: Split) -> Self
    where
        M: Metric,
    {
        Self {
            current: None,
            name: metric.name(),
            aggregate,
            direction,
            split,
        }
    }
}

impl CheckpointingStrategy for MetricCheckpointingStrategy {
    fn checkpointing(
        &mut self,
        epoch: usize,
        store: &EventStoreClient,
    ) -> Vec<CheckpointingAction> {
        let best_epoch =
            match store.find_epoch(&self.name, self.aggregate, self.direction, &self.split) {
                Some(epoch_best) => epoch_best,
                None => epoch,
            };

        let mut actions = Vec::new();

        if let Some(current) = self.current
            && current != best_epoch
        {
            actions.push(CheckpointingAction::Delete(current));
        }

        if best_epoch == epoch {
            actions.push(CheckpointingAction::Save);
        }

        self.current = Some(best_epoch);

        actions
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        EventProcessorTraining,
        logger::InMemoryMetricLogger,
        metric::{
            LossMetric,
            processor::{
                MetricsTraining, MinimalEventProcessor,
                test_utils::{end_epoch, process_train},
            },
            store::LogEventStore,
        },
        test_utils::start_epoch,
    };

    use super::*;
    use std::sync::Arc;

    fn setup() -> (
        MetricCheckpointingStrategy,
        MinimalEventProcessor<f64, f64>,
        Arc<EventStoreClient>,
    ) {
        let loss = LossMetric::new();
        let mut store = LogEventStore::default();
        let strategy = MetricCheckpointingStrategy::new(
            &loss,
            Aggregate::Mean,
            Direction::Lowest,
            Split::Train,
        );
        let mut metrics = MetricsTraining::<f64, f64>::default();
        // Register an in memory logger.
        store.register_logger(InMemoryMetricLogger::default());
        // Register the loss metric.
        metrics.register_train_metric_numeric(loss);
        let store = Arc::new(EventStoreClient::new(store));
        let mut processor = MinimalEventProcessor::new(metrics, store.clone());
        processor
            .process_train(crate::LearnerEvent::Start {
                total_epochs: 0,
                starting_epoch: 0,
                label: None,
            })
            .unwrap();

        (strategy, processor, store)
    }

    #[test]
    fn always_keep_the_best_epoch() {
        let (mut strategy, mut processor, store) = setup();

        // Two points for the first epoch. Mean 0.75
        let mut epoch = 1;
        start_epoch(&mut processor, epoch, 2);
        process_train(&mut processor, 1.0, epoch);
        process_train(&mut processor, 0.5, epoch);
        end_epoch(&mut processor, epoch);

        // Should save the current record.
        assert_eq!(
            vec![CheckpointingAction::Save],
            strategy.checkpointing(epoch, &store)
        );

        // Two points for the second epoch. Mean 0.4
        epoch += 1;
        start_epoch(&mut processor, epoch, 2);
        process_train(&mut processor, 0.5, epoch);
        process_train(&mut processor, 0.3, epoch);
        end_epoch(&mut processor, epoch);

        // Should save the current record and delete the previous one.
        assert_eq!(
            vec![CheckpointingAction::Delete(1), CheckpointingAction::Save],
            strategy.checkpointing(epoch, &store)
        );

        // Two points for the last epoch. Mean 2.0
        epoch += 1;
        start_epoch(&mut processor, epoch, 2);
        process_train(&mut processor, 1.0, epoch);
        process_train(&mut processor, 3.0, epoch);
        end_epoch(&mut processor, epoch);

        // Should not delete the previous record, since it's the best one, and should not save a
        // new one.
        assert!(strategy.checkpointing(epoch, &store).is_empty());
    }

    #[test]
    fn keep_the_latest_epoch_until_the_metric_is_comparable() {
        let (mut strategy, mut processor, store) = setup();

        let mut actions = Vec::new();
        for (epoch, loss) in [(1, f64::NAN), (2, f64::NAN), (3, 0.5), (4, f64::NAN)] {
            start_epoch(&mut processor, epoch, 1);
            process_train(&mut processor, loss, epoch);
            end_epoch(&mut processor, epoch);
            actions.push(strategy.checkpointing(epoch, &store));
        }

        assert_eq!(
            actions,
            vec![
                vec![CheckpointingAction::Save],
                vec![CheckpointingAction::Delete(1), CheckpointingAction::Save],
                vec![CheckpointingAction::Delete(2), CheckpointingAction::Save],
                vec![],
            ]
        );
    }
}
