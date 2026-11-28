//! Data loader workers must reuse the streams of the workers that came before them.
//!
//! Each stream keeps its own device memory pool, so a loader that gave its workers new streams
//! would grow device memory every time one is built (#6505). This file is its own test binary so
//! that no other loader in the process takes or returns worker streams in between.
#![cfg(feature = "dataset")]

use std::collections::HashSet;
use std::sync::Arc;

use burn_core::data::dataloader::DataLoaderBuilder;
use burn_core::data::dataloader::batcher::Batcher;
use burn_core::data::dataset::InMemDataset;
use burn_tensor::{Device, StreamId};

/// Reports the stream each batch was built on.
#[derive(Clone)]
struct StreamBatcher;

impl Batcher<usize, StreamId> for StreamBatcher {
    fn batch(&self, _items: Vec<usize>, _device: &Device) -> StreamId {
        StreamId::current()
    }
}

fn worker_streams_of_new_loader() -> HashSet<StreamId> {
    let dataset = Arc::new(InMemDataset::new((0..64).collect::<Vec<usize>>()));
    let loader = DataLoaderBuilder::new(StreamBatcher)
        .batch_size(4)
        .num_workers(3)
        .build(dataset);

    loader.iter().map(Result::unwrap).collect()
}

#[test]
fn new_dataloader_reuses_worker_streams() {
    let first = worker_streams_of_new_loader();
    assert_eq!(
        first.len(),
        3,
        "each worker should submit on its own stream"
    );

    for _ in 0..3 {
        assert_eq!(worker_streams_of_new_loader(), first);
    }
}
