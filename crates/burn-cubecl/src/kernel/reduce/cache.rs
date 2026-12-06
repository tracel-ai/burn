//! The arrival counters of a reduction's last-arrival hypercube workspace.

use alloc::vec::Vec;

use crate::CubeDevice;
use burn_std::{id::StreamId, sync::Mutex};
use cubecl::{bytes::Bytes, client::Client, server::Handle};

/// The `u32` counters a split reduction's cubes count themselves in at, kept per device and stream.
///
/// Every last-arrival reduce launch leaves the counters at zero, so one buffer serves every
/// reduction on its stream, and a captured graph replays over the counters it recorded without
/// issuing a host write inside the capture window (or draining the queue on every reduction).
/// None is ever freed: a buffer replaced by a larger one stays kept, so a graph recorded over it
/// still counts into memory no other buffer is given. Keying by stream keeps concurrent reductions
/// on different streams from sharing counters.
///
/// Counters start at zero by a copy from the host, never by a launch: a launch made while the
/// process discards launches — an environment build's walk, a capture's planning run — writes
/// nothing, and counters kept from one would stay at whatever the memory pool left there.
/// Counters for a captured graph's reduction shapes are first made in its planning run, never
/// inside its capture window, where a host write is not allowed.
struct ArrivalCounters {
    /// Every buffer of counters made, with its device, stream, and counter count, never removed.
    /// Of a device and stream's buffers, the newest (last) is the one its calls count in at.
    kept: Vec<(CubeDevice, StreamId, usize, Handle)>,
}

static ARRIVALS: Mutex<ArrivalCounters> = Mutex::new(ArrivalCounters { kept: Vec::new() });

/// At least `count` counters at zero on `device`, for the current stream: the newest ones kept,
/// unless they are too few, in which case `count` new ones are kept after them.
pub(crate) fn kept_arrivals(client: &Client, device: &CubeDevice, count: usize) -> Handle {
    let mut arrivals = ARRIVALS.lock();
    let stream = StreamId::current();
    let newest = arrivals
        .kept
        .iter()
        .rev()
        .find(|(on_device, on_stream, _, _)| on_device == device && *on_stream == stream);
    if let Some((_, _, capacity, handle)) = newest
        && *capacity >= count
    {
        return handle.clone();
    }
    let handle = client.create(Bytes::from_elems(alloc::vec![0u32; count]));
    arrivals
        .kept
        .push((device.clone(), stream, count, handle.clone()));
    handle
}

#[cfg(test)]
#[cfg(any(feature = "cuda", feature = "hip", feature = "wgpu", feature = "metal"))]
mod tests {
    use super::*;
    use cubecl::execution::{StreamMode, StreamModeOverride};

    /// **Counters made while launches are discarded are at zero once launches run.** An
    /// environment build's walk or a capture's planning run makes them while its launches are
    /// discarded, and every reduction after it counts in at the ones kept: the ones a freed buffer
    /// left in the memory the pool hands out again for them must not survive.
    #[test]
    fn counters_made_while_launches_are_discarded_start_at_zero() {
        std::thread::spawn(|| {
            let device = CubeDevice::default();
            let client = device.client();
            let count = 48;
            drop(client.create(Bytes::from_elems(alloc::vec![u32::MAX; count])));

            let discarding = StreamModeOverride::new(StreamMode::Discard, &client);
            let counters = kept_arrivals(&client, &device, count);
            drop(discarding);

            let bytes = client
                .read_one(counters)
                .expect("the counters should read back");
            let (words, _) = bytes[..count * size_of::<u32>()].as_chunks::<4>();
            let read: alloc::vec::Vec<u32> =
                words.iter().copied().map(u32::from_ne_bytes).collect();
            assert_eq!(read, alloc::vec![0u32; count]);
        })
        .join()
        .expect("the check should run to its end");
    }

    /// **Counters replaced by more stay kept.** A graph recorded over the fewer ones replays its
    /// counting into them, so their memory must never be handed to anything else.
    #[test]
    fn replaced_counters_stay_kept() {
        std::thread::spawn(|| {
            let device = CubeDevice::default();
            let client = device.client();
            kept_arrivals(&client, &device, 8);
            kept_arrivals(&client, &device, 16);

            let stream = StreamId::current();
            let kept: Vec<usize> = ARRIVALS
                .lock()
                .kept
                .iter()
                .filter(|(on_device, on_stream, _, _)| *on_device == device && *on_stream == stream)
                .map(|(_, _, count, _)| *count)
                .collect();
            assert_eq!(kept, alloc::vec![8, 16]);
        })
        .join()
        .expect("the check should run to its end");
    }
}
