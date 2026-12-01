//! The arrival counters of a single query's tile routines over a key/value cache.

use alloc::vec::Vec;

use crate::{CubeDevice, tensor::CubeTensor};
use burn_backend::{DType, Shape};
use burn_std::{Bytes, Metadata, id::StreamId, sync::Mutex};
use cubecl::client::Client;

/// The `u32` counters a decode's cubes count themselves in at, kept per device and stream.
///
/// Every launch leaves them at zero, so one buffer serves every call on its stream, and a captured
/// decode replays over the counters it recorded. A stream of its own keeps two decodes running at
/// once from counting into the same buffer.
///
/// They start at zero by a copy from the host, never by a launch: a launch made while the process
/// discards launches — an environment build's walk, a capture's planning run — writes nothing, and
/// counters kept from one would serve every later decode at whatever the memory held, where no
/// box's last cube sees itself last and the output is never written.
struct ArrivalCounters {
    kept: Vec<(CubeDevice, StreamId, CubeTensor)>,
}

static ARRIVALS: Mutex<ArrivalCounters> = Mutex::new(ArrivalCounters { kept: Vec::new() });

/// At least `count` counters at zero on `device`, for the current stream: the ones kept, unless
/// they are too few, in which case they are replaced by `count` new ones.
pub(crate) fn kept_arrivals(client: &Client, device: &CubeDevice, count: usize) -> CubeTensor {
    let mut arrivals = ARRIVALS.lock();
    let stream = StreamId::current();
    let kept = arrivals
        .kept
        .iter()
        .position(|(on_device, on_stream, _)| on_device == device && *on_stream == stream);
    if let Some(index) = kept {
        let counters = &arrivals.kept[index].2;
        if counters.meta.shape()[0] >= count {
            return counters.clone();
        }
        arrivals.kept.swap_remove(index);
    }
    let counters = zeroed_counters(client, device, count);
    arrivals
        .kept
        .push((device.clone(), stream, counters.clone()));
    counters
}

/// `count` `u32` counters at zero on `device`, written by a copy from the host, which runs whatever
/// the process does with launches.
fn zeroed_counters(client: &Client, device: &CubeDevice, count: usize) -> CubeTensor {
    let shape = Shape::new([count]);
    let bytes = Bytes::from_elems(alloc::vec![0u32; count]);
    let alloc = client.create_tensor(bytes, shape.clone(), DType::U32.size());
    CubeTensor::new(
        client.clone(),
        alloc.memory,
        Metadata::new(shape, alloc.strides),
        device.clone(),
        DType::U32,
    )
}

#[cfg(test)]
#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu", feature = "metal"))]
mod tests {
    use super::*;
    use cubecl::execution::{ProcessMode, ProcessModeOverride, StatisticsCollector};

    /// **Counters made while launches are discarded are at zero once launches run.** An
    /// environment build's walk makes them under a process mode that discards launches, and every
    /// decode after it counts in at the ones kept: the ones a freed buffer left in the memory the
    /// pool hands out again for them must not survive.
    #[test]
    fn counters_made_while_launches_are_discarded_start_at_zero() {
        // A thread of its own is a stream of its own: no other test's counters are kept for it.
        std::thread::spawn(|| {
            let device = CubeDevice::default();
            let client = device.client();
            let count = 48;
            drop(client.create(Bytes::from_elems(alloc::vec![u32::MAX; count])));

            let collector = StatisticsCollector::new();
            let discarding = ProcessModeOverride::new(ProcessMode::CompileOnly, &collector);
            let counters = kept_arrivals(&client, &device, count);
            drop(discarding);

            let bytes = client
                .read_one(counters.handle)
                .expect("the counters should read back");
            let read: alloc::vec::Vec<u32> = bytes[..count * 4]
                .chunks_exact(4)
                .map(|word| u32::from_ne_bytes([word[0], word[1], word[2], word[3]]))
                .collect();
            assert_eq!(read, alloc::vec![0u32; count]);
        })
        .join()
        .expect("the check should run to its end");
    }
}
