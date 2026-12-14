//! The arrival counters of a single query's tile routines over a key/value cache.

use alloc::vec::Vec;

use crate::{CubeDevice, tensor::CubeTensor};
use burn_backend::cubecl::dtype_to_elem_type;
use burn_backend::{DType, Shape};
use burn_std::{Bytes, Metadata, id::StreamId, sync::Mutex};
#[cfg(any(
    feature = "cpu",
    feature = "cuda",
    feature = "hip",
    feature = "wgpu",
    all(feature = "metal", target_vendor = "apple")
))]
use cubecl::{__private::Runtime, server::ServerUtilities};
use cubecl::{client::Client, server::Handle, std::tensor::TensorHandle};
use cubecl_common::device::ServiceId;
#[cfg(any(
    feature = "cpu",
    feature = "cuda",
    feature = "hip",
    feature = "wgpu",
    all(feature = "metal", target_vendor = "apple")
))]
use cubecl_common::device_handle::DeviceHandle;

/// The `u32` counters a decode's cubes count themselves in at, kept per device and stream.
///
/// Every launch leaves them at zero, so one buffer serves every call on its stream, and a captured
/// decode replays over the counters it recorded. None is ever freed: a buffer replaced by a larger
/// one stays kept, so a graph recorded over it still counts into memory no other buffer is given.
/// A stream of its own keeps two decodes running at once from counting into the same buffer.
///
/// Retained counters start with a host copy because initialization launches may be discarded.
struct ArrivalCounters {
    /// Every buffer of counters made, with its device and stream, never removed. Keyed Usage: looked
    /// up by device and stream. Arrival Usage: of a device and stream's buffers, the newest, the
    /// last of them, is the one its calls count in at.
    kept: Vec<(CubeDevice, StreamId, CubeTensor)>,
}

static ARRIVALS: Mutex<ArrivalCounters> = Mutex::new(ArrivalCounters { kept: Vec::new() });

/// Reserves `u32` arrival counter buffers for decode attention launches, retaining them per
/// device and submission stream when requested.
///
/// # Assumptions
///
/// `device` matches `client`.
/// `partials.stream` is the submission stream of `client`.
/// Every launch using retained counters leaves them at zero upon completion.
/// Retaining counters during graph planning requires `burn-cubecl`'s matching runtime feature and
/// default server type for `device`.
pub struct ArrivalCounterReserver;

impl ArrivalCounterReserver {
    /// Reserves at least `count.max(1)` `u32` arrival counters on `client`.
    ///
    /// Returns an unzeroed 4-byte handle when `count == 0`. Otherwise returns zeroed counters,
    /// retaining and reusing them per `(device, partials.stream)` when `keep` is `true` and the
    /// stream is not recording a cache miss; falls back to launch-local GPU-zeroed counters
    /// otherwise.
    pub fn reserve(
        client: &Client,
        device: &CubeDevice,
        partials: &Handle,
        count: usize,
        keep: bool,
    ) -> Handle {
        if count == 0 {
            return client.empty(size_of::<u32>());
        }
        if keep && let Some(counters) = kept_arrivals(client, device, partials.stream, count) {
            return counters.handle;
        }
        TensorHandle::zeros(client, [count], dtype_to_elem_type(DType::U32)).handle
    }
}

/// A recording-only miss uses launch-local counters.
fn kept_arrivals(
    client: &Client,
    device: &CubeDevice,
    stream: StreamId,
    count: usize,
) -> Option<CubeTensor> {
    let find = |arrivals: &ArrivalCounters| {
        arrivals
            .kept
            .iter()
            .rev()
            .find(|(on_device, on_stream, _)| on_device == device && *on_stream == stream)
            .filter(|(_, _, counters)| counters.meta.shape()[0] >= count)
            .map(|(_, _, counters)| counters.clone())
    };
    if let Some(counters) = find(&ARRIVALS.lock()) {
        return Some(counters);
    }
    // A capture can fail without running the zeroing of a new buffer.
    if client.is_capturing() && !is_planning(device, client.service_id(), stream) {
        return None;
    }

    // Submitting the allocation can wait for the device thread, which also uses this cache.
    let counters = zeroed_counters(client, device, count);
    let mut arrivals = ARRIVALS.lock();
    if let Some(cached) = find(&arrivals) {
        return Some(cached);
    }
    arrivals
        .kept
        .push((device.clone(), stream, counters.clone()));
    Some(counters)
}

#[cfg(any(
    feature = "cpu",
    feature = "cuda",
    feature = "hip",
    feature = "wgpu",
    all(feature = "metal", target_vendor = "apple")
))]
fn is_planning(device: &CubeDevice, service: ServiceId, stream: StreamId) -> bool {
    match device {
        #[cfg(feature = "cpu")]
        CubeDevice::Cpu(_) => stream_is_planning::<cubecl::cpu::CpuRuntime>(service, stream),
        #[cfg(feature = "cuda")]
        CubeDevice::Cuda(_) => stream_is_planning::<cubecl::cuda::CudaRuntime>(service, stream),
        #[cfg(feature = "hip")]
        CubeDevice::Hip(_) => stream_is_planning::<cubecl::hip::HipRuntime>(service, stream),
        #[cfg(feature = "wgpu")]
        CubeDevice::Wgpu(_) => stream_is_planning::<cubecl::wgpu::WgpuRuntime>(service, stream),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        CubeDevice::Metal(_) => stream_is_planning::<cubecl::metal::MetalRuntime>(service, stream),
        _ => false,
    }
}

#[cfg(not(any(
    feature = "cpu",
    feature = "cuda",
    feature = "hip",
    feature = "wgpu",
    all(feature = "metal", target_vendor = "apple")
)))]
fn is_planning(_device: &CubeDevice, _service: ServiceId, _stream: StreamId) -> bool {
    false
}

#[cfg(any(
    feature = "cpu",
    feature = "cuda",
    feature = "hip",
    feature = "wgpu",
    all(feature = "metal", target_vendor = "apple")
))]
fn stream_is_planning<R: Runtime>(service: ServiceId, stream: StreamId) -> bool {
    if service != ServiceId::of::<R::Server>(service.device) {
        return false;
    }
    DeviceHandle::<R::Server>::new(service.device)
        .utilities()
        .downcast::<ServerUtilities>()
        .is_ok_and(|utilities| utilities.captures.is_planning(stream))
}

/// `count` `u32` counters at zero on `device`, written by a copy from the host, which runs whatever
/// the process does with launches.
fn zeroed_counters(client: &Client, device: &CubeDevice, count: usize) -> CubeTensor {
    let shape = Shape::new([count]);
    let bytes = Bytes::from_elems(alloc::vec![0u32; count]);
    let allocation = client.create_tensor(bytes, shape.clone(), DType::U32.size());
    CubeTensor::new(
        client.clone(),
        allocation.memory,
        Metadata::new(shape, allocation.strides),
        device.clone(),
        DType::U32,
    )
}

#[cfg(test)]
#[cfg(any(
    feature = "cpu",
    feature = "cuda",
    feature = "hip",
    feature = "wgpu",
    feature = "metal"
))]
mod tests {
    use super::*;
    use cubecl::execution::{StreamMode, StreamModeOverride};

    /// **Counters made while launches are discarded are at zero once launches run.** An
    /// environment build's walk or a capture's planning run makes them while its launches are
    /// discarded, and every decode after it counts in at the ones kept: the ones a freed buffer
    /// left in the memory the pool hands out again for them must not survive.
    #[test]
    fn counters_made_while_launches_are_discarded_start_at_zero() {
        // A thread of its own is a stream of its own: no other test's counters are kept for it,
        // and discarding its launches leaves every other test's launches running.
        std::thread::spawn(|| {
            let device = CubeDevice::default();
            let client = device.client();
            let count = 48;
            drop(client.create(Bytes::from_elems(alloc::vec![u32::MAX; count])));

            let discarding = StreamModeOverride::new(StreamMode::Discard, &client);
            let counters = kept_arrivals(&client, &device, StreamId::current(), count)
                .expect("discarding launches permits a host copy");
            drop(discarding);

            let bytes = client
                .read_one(counters.handle)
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
        // A thread of its own is a stream of its own: no other test's counters are kept for it.
        std::thread::spawn(|| {
            let device = CubeDevice::default();
            let client = device.client();
            let stream = StreamId::current();
            kept_arrivals(&client, &device, stream, 8).expect("eager counters are retained");
            kept_arrivals(&client, &device, stream, 16).expect("eager counters are retained");

            let kept: Vec<usize> = ARRIVALS
                .lock()
                .kept
                .iter()
                .filter(|(on_device, on_stream, _)| *on_device == device && *on_stream == stream)
                .map(|(_, _, counters)| counters.meta.shape()[0])
                .collect();
            assert_eq!(kept, alloc::vec![8, 16]);
        })
        .join()
        .expect("the check should run to its end");
    }

    fn has_retained_counters(stream: StreamId) -> bool {
        ARRIVALS
            .lock()
            .kept
            .iter()
            .any(|(_, on_stream, _)| *on_stream == stream)
    }

    #[cfg(feature = "cpu")]
    fn pinned_cpu_client() -> (impl Drop, CubeDevice, Client, Handle) {
        static CAPTURE_LOCK: Mutex<()> = Mutex::new(());
        let guard = CAPTURE_LOCK.lock();
        let device = CubeDevice::Cpu(Default::default());
        let mut client = device.client();
        // SAFETY: This client uses only its own scratch buffers on the capture stream.
        unsafe { client.set_stream(StreamId::allocate()) };
        let partials = client.empty(size_of::<u32>());
        (guard, device, client, partials)
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn recording_reuses_counters_retained_during_planning() {
        let (_guard, device, client, partials) = pinned_cpu_client();

        client.graph_prepare().expect("start planning");
        let planned = ArrivalCounterReserver::reserve(&client, &device, &partials, 2, true);
        client.graph_end_run().expect("finish planning");
        client.start_capture().expect("start recording");
        let recorded = ArrivalCounterReserver::reserve(&client, &device, &partials, 2, true);
        client.stop_capture().expect("finish recording");

        assert_eq!(
            planned.binding().memory.id(),
            recorded.binding().memory.id()
        );
    }

    #[test]
    #[cfg(feature = "cpu")]
    fn recording_a_cache_miss_leaves_eager_counters_unallocated() {
        let (_guard, device, client, partials) = pinned_cpu_client();

        client.graph_prepare().expect("start planning");
        drop(ArrivalCounterReserver::reserve(
            &client, &device, &partials, 2, false,
        ));
        client.graph_end_run().expect("finish planning");
        client.start_capture().expect("start recording");
        drop(ArrivalCounterReserver::reserve(
            &client, &device, &partials, 2, true,
        ));
        let recorded = client.stop_capture();

        assert!(!has_retained_counters(partials.stream));
        recorded.expect("launch-local counters fit the graph's plan");
    }

    #[test]
    fn retained_counters_are_isolated_by_submission_stream() {
        let device = CubeDevice::default();
        let mut first = device.client();
        let mut second = first.clone();
        // SAFETY: Each pinned client allocates and accesses only its own scratch buffers.
        unsafe {
            first.set_stream(StreamId::allocate());
            second.set_stream(StreamId::allocate());
        }
        let reserve = |client: &Client| {
            let partials = client.empty(4);
            ArrivalCounterReserver::reserve(client, &device, &partials, 2, true)
                .binding()
                .memory
                .id()
        };
        assert_ne!(reserve(&first), reserve(&second));
    }

    #[test]
    fn retained_counters_are_reused_on_same_stream() {
        let device = CubeDevice::default();
        let mut client = device.client();
        // SAFETY: This pinned client allocates and accesses only its own scratch buffers.
        unsafe { client.set_stream(StreamId::allocate()) };
        let partials = client.empty(4);
        let first = ArrivalCounterReserver::reserve(&client, &device, &partials, 2, true)
            .binding()
            .memory
            .id();
        let second = ArrivalCounterReserver::reserve(&client, &device, &partials, 2, true)
            .binding()
            .memory
            .id();
        assert_eq!(first, second);
    }

    #[test]
    fn launch_local_counters_are_not_retained() {
        StreamId::allocate().executes(|| {
            let device = CubeDevice::default();
            let client = device.client();
            let partials = client.empty(4);
            ArrivalCounterReserver::reserve(&client, &device, &partials, 2, false);
            assert!(!has_retained_counters(partials.stream));
        });
    }

    #[test]
    fn zero_count_counters_are_not_retained() {
        StreamId::allocate().executes(|| {
            let device = CubeDevice::default();
            let client = device.client();
            let partials = client.empty(4);
            ArrivalCounterReserver::reserve(&client, &device, &partials, 0, true);
            assert!(!has_retained_counters(partials.stream));
        });
    }
}
