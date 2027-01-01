use crate::{
    logger::MetricLogger,
    metric::{NumericEntry, store::Split},
};
use std::collections::HashMap;

use super::{Aggregate, Direction};

/// Type that can be used to fetch and use numeric metric aggregates.
#[derive(Default, Debug)]
pub(crate) struct NumericMetricsAggregate {
    value_for_each_epoch: HashMap<Key, f64>,
}

#[derive(new, Hash, PartialEq, Eq, Debug)]
struct Key {
    name: String,
    epoch: usize,
    split: Split,
    aggregate: Aggregate,
}

impl NumericMetricsAggregate {
    pub(crate) fn aggregate(
        &mut self,
        name: &str,
        epoch: usize,
        split: &Split,
        aggregate: Aggregate,
        loggers: &mut [Box<dyn MetricLogger>],
    ) -> Option<f64> {
        let key = Key::new(name.to_string(), epoch, split.clone(), aggregate);

        if let Some(value) = self.value_for_each_epoch.get(&key) {
            return Some(*value);
        }

        let points = || {
            let mut errors = Vec::new();
            for logger in loggers {
                match logger.read_numeric(name, epoch, split) {
                    Ok(points) => return Ok(points),
                    Err(err) => errors.push(err),
                };
            }

            Err(errors.join(" "))
        };

        let points = points().expect("Can read values");

        if points.is_empty() {
            return None;
        }

        let value = if let NumericEntry::Final(v) = points.last().expect("Points are not empty") {
            // The last line is always the true epoch calculation.
            *v
        } else {
            let (sum, num_points) = points
                .into_iter()
                .map(|entry| match entry {
                    NumericEntry::Value(v) => (v, 1),
                    // Right now the mean is the only aggregate available, so we can assume that the sum
                    // of an entry corresponds to (value * number of elements)
                    NumericEntry::Aggregated {
                        aggregated_value,
                        count,
                    } => (aggregated_value * count as f64, count),
                    NumericEntry::Final(_) => unreachable!(),
                })
                .reduce(|(acc_v, acc_n), (v, n)| (acc_v + v, acc_n + n))
                .unwrap();
            match aggregate {
                Aggregate::Mean => sum / num_points as f64,
            }
        };

        self.value_for_each_epoch.insert(key, value);
        Some(value)
    }

    pub(crate) fn find_epoch(
        &mut self,
        name: &str,
        split: &Split,
        aggregate: Aggregate,
        direction: Direction,
        loggers: &mut [Box<dyn MetricLogger>],
    ) -> Option<usize> {
        let mut data = Vec::new();
        let mut current_epoch = 1;

        while let Some(value) = self.aggregate(name, current_epoch, split, aggregate, loggers) {
            data.push(value);
            current_epoch += 1;
        }

        if data.is_empty() {
            return None;
        }

        let mut best: Option<(usize, f64)> = None;

        for (i, value) in data.into_iter().enumerate() {
            if value.is_nan() {
                continue;
            }
            let is_better = match best {
                None => true,
                Some((_, current_value)) => match &direction {
                    Direction::Lowest => value < current_value,
                    Direction::Highest => value > current_value,
                },
            };
            if is_better {
                best = Some((i + 1, value));
            }
        }

        best.map(|(epoch, _)| epoch)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        logger::{FileMetricLogger, InMemoryMetricLogger},
        metric::{MetricDefinition, MetricEntry, MetricId, SerializedEntry, store::MetricsUpdate},
    };

    use super::*;

    struct TestLogger {
        logger: FileMetricLogger,
        epoch: usize,
    }
    const NAME: &str = "test-logger";

    impl TestLogger {
        fn new() -> Self {
            Self {
                logger: FileMetricLogger::new("/tmp"),
                epoch: 1,
            }
        }
        fn log(&mut self, num: f64) {
            let entry = MetricEntry::new(
                MetricId::new(Arc::new(NAME.into())),
                SerializedEntry::new(num.to_string(), num.to_string()),
            );
            let entries = Vec::from([entry]);
            let metrics_update = MetricsUpdate::new(entries, vec![]);
            self.logger.log(metrics_update, self.epoch, &Split::Train);
        }
        fn log_definition(&mut self) {
            let definition = MetricDefinition {
                metric_id: MetricId::new(Arc::new(NAME.into())),
                name: Arc::new(NAME.into()),
                attributes: crate::metric::MetricAttributes::None,
                description: None,
            };
            self.logger.log_metric_definition(definition);
        }
        fn new_epoch(&mut self) {
            self.epoch += 1;
        }
    }

    #[test]
    fn should_find_epoch() {
        let mut logger = TestLogger::new();
        let mut aggregate = NumericMetricsAggregate::default();
        logger.log_definition();

        logger.log(500.); // Epoch 1
        logger.log(1000.); // Epoch 1
        logger.new_epoch();
        logger.log(200.); // Epoch 2
        logger.log(1000.); // Epoch 2
        logger.new_epoch();
        logger.log(10000.); // Epoch 3

        let value = aggregate
            .find_epoch(
                NAME,
                &Split::Train,
                Aggregate::Mean,
                Direction::Lowest,
                &mut [Box::new(logger.logger)],
            )
            .unwrap();

        assert_eq!(value, 2);
    }

    #[test]
    fn should_return_none_when_all_metrics_are_nan() {
        for direction in [Direction::Lowest, Direction::Highest] {
            let mut logger = InMemoryMetricLogger::default();
            let mut aggregate = NumericMetricsAggregate::default();
            let metric_name = Arc::new("Loss".to_string());
            let metric_id = MetricId::new(metric_name.clone());
            logger.log_metric_definition(MetricDefinition {
                metric_id: metric_id.clone(),
                name: metric_name.clone(),
                attributes: crate::metric::MetricAttributes::None,
                description: None,
            });

            for epoch in 1..=2 {
                let entry = MetricEntry::new(
                    metric_id.clone(),
                    SerializedEntry::new(f64::NAN.to_string(), f64::NAN.to_string()),
                );
                logger.log(
                    MetricsUpdate::new(vec![entry], vec![]),
                    epoch,
                    &Split::Train,
                );
            }

            let value = aggregate.find_epoch(
                &metric_name,
                &Split::Train,
                Aggregate::Mean,
                direction,
                &mut [Box::new(logger)],
            );

            assert_eq!(value, None);
        }
    }

    #[test]
    fn should_find_epoch_with_extreme_and_infinite_values() {
        for (direction, values) in [
            (Direction::Lowest, [f64::NAN, f64::MAX]),
            (Direction::Lowest, [f64::INFINITY, f64::INFINITY]),
            (Direction::Highest, [f64::NAN, f64::MIN]),
            (Direction::Highest, [f64::NEG_INFINITY, f64::NEG_INFINITY]),
        ] {
            let mut logger = InMemoryMetricLogger::default();
            let mut aggregate = NumericMetricsAggregate::default();
            let metric_name = Arc::new("Loss".to_string());
            let metric_id = MetricId::new(metric_name.clone());
            logger.log_metric_definition(MetricDefinition {
                metric_id: metric_id.clone(),
                name: metric_name.clone(),
                attributes: crate::metric::MetricAttributes::None,
                description: None,
            });

            for (idx, value) in values.into_iter().enumerate() {
                let entry = MetricEntry::new(
                    metric_id.clone(),
                    SerializedEntry::new(value.to_string(), value.to_string()),
                );
                logger.log(
                    MetricsUpdate::new(vec![entry], vec![]),
                    idx + 1,
                    &Split::Train,
                );
            }

            let expected = if values[0].is_nan() { Some(2) } else { Some(1) };
            let found = aggregate.find_epoch(
                &metric_name,
                &Split::Train,
                Aggregate::Mean,
                direction,
                &mut [Box::new(logger)],
            );
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn should_aggregate_numeric_entry() {
        let mut logger = InMemoryMetricLogger::default();
        let mut aggregate = NumericMetricsAggregate::default();
        let metric_name = Arc::new("Loss".to_string());
        let metric_id = MetricId::new(metric_name.clone());
        let definition = MetricDefinition {
            metric_id: metric_id.clone(),
            name: metric_name.clone(),
            attributes: crate::metric::MetricAttributes::None,
            description: None,
        };
        logger.log_metric_definition(definition);

        // Epoch 1
        let loss_1 = 0.5;
        let loss_2 = 1.25; // (1.5 + 1.0) / 2 = 2.5 / 2
        let entry = MetricEntry::new(
            metric_id.clone(),
            SerializedEntry::new(loss_1.to_string(), NumericEntry::Value(loss_1).serialize()),
        );
        let entries = Vec::from([entry]);
        let metrics_update = MetricsUpdate::new(entries, vec![]);
        logger.log(metrics_update, 1, &Split::Train);
        let entry = MetricEntry::new(
            metric_id.clone(),
            SerializedEntry::new(
                loss_2.to_string(),
                NumericEntry::Aggregated {
                    aggregated_value: loss_2,
                    count: 2,
                }
                .serialize(),
            ),
        );
        let entries = Vec::from([entry]);
        let metrics_update = MetricsUpdate::new(entries, vec![]);
        logger.log(metrics_update, 1, &Split::Train);

        let value = aggregate
            .aggregate(
                &metric_name,
                1,
                &Split::Train,
                Aggregate::Mean,
                &mut [Box::new(logger)],
            )
            .unwrap();

        // Average should be (0.5 + 1.25 * 2) / 3 = 1.0, not (0.5 + 1.25) / 2 = 0.875
        assert_eq!(value, 1.0);
    }

    #[test]
    fn should_take_last_value_for_last_aggregation() {
        let mut logger = InMemoryMetricLogger::default();
        let mut aggregate = NumericMetricsAggregate::default();
        let metric_name = Arc::new("AUROC".to_string());
        let metric_id = MetricId::new(metric_name.clone());
        let definition = MetricDefinition {
            metric_id: metric_id.clone(),
            name: metric_name.clone(),
            attributes: crate::metric::NumericAttributes {
                unit: None,
                higher_is_better: true,
            }
            .into(),
            description: None,
        };
        logger.log_metric_definition(definition.clone());

        for value in [0.6, 0.7] {
            let entry = MetricEntry::new(
                metric_id.clone(),
                SerializedEntry::new(value.to_string(), NumericEntry::Value(value).serialize()),
            );
            logger.log(MetricsUpdate::new(vec![entry], vec![]), 1, &Split::Train);
        }

        // Final value (global)
        let value = 0.85;
        let entry = MetricEntry::new(
            metric_id.clone(),
            SerializedEntry::new(value.to_string(), NumericEntry::Final(value).serialize()),
        );
        logger.log(MetricsUpdate::new(vec![entry], vec![]), 1, &Split::Train);

        let value = aggregate
            .aggregate(
                &metric_name,
                1,
                &Split::Train,
                Aggregate::Mean,
                &mut [Box::new(logger)],
            )
            .unwrap();

        // Last point, not the mean (~0.717).
        assert_eq!(value, 0.85);
    }
}
