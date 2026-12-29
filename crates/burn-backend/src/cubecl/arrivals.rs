//! Arrival counters shared by CubeCL kernels that reset them after each launch.

use alloc::vec::Vec;

use super::dtype_to_elem_type;
#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
use burn_std::DeviceHandle;
use burn_std::{Bytes, DType, device::ServiceId, id::StreamId, sync::Mutex};
#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
use cubecl::{__private::Runtime, server::ServerUtilities};
use cubecl::{Device, client::Client, server::Handle, std::tensor::TensorHandle};

/// The `u32` counters used by last-arrival kernels, kept per device and stream.
///
/// Every launch leaves the counters at zero. Concurrent streams need distinct buffers.
/// A recorded graph may replay after the stream switches to a larger buffer, so keep the
/// previous buffers alive too.
///
/// Retained counters start with a host copy because initialization launches may be discarded.
struct ArrivalCounters {
    /// The last allocation for each device and stream has the largest capacity.
    kept: Vec<(Device, StreamId, Handle)>,
}

static ARRIVALS: Mutex<ArrivalCounters> = Mutex::new(ArrivalCounters { kept: Vec::new() });

/// Reserves `u32` arrival counter buffers for last-arrival kernels, retaining them per
/// device and submission stream when requested.
///
/// # Assumptions
///
/// `device` matches `client`.
/// `partials.stream` is the submission stream of `client`.
/// Every launch using retained counters leaves them at zero upon completion.
/// Retaining counters during graph planning requires `burn-backend`'s matching runtime feature and
/// default server type for `device`.
pub struct ArrivalCounterReserver;

impl ArrivalCounterReserver {
    /// Reserves at least `count.max(1)` `u32` arrival counters on `client`.
    ///
    /// Returns an unzeroed 4-byte handle when `count == 0`. Otherwise returns zeroed counters,
    /// retaining and reusing them per `(device, partials.stream)` when `keep` is `true` and the
    /// stream can reuse or initialize them. A miss while recording uses launch-local counters
    /// zeroed on the device.
    pub fn reserve(
        client: &Client,
        device: &Device,
        partials: &Handle,
        count: usize,
        keep: bool,
    ) -> Handle {
        if count == 0 {
            return client.empty(size_of::<u32>());
        }
        if keep && let Some(counters) = kept_arrivals(client, device, partials.stream, count) {
            return counters;
        }
        TensorHandle::zeros(client, [count], dtype_to_elem_type(DType::U32)).handle
    }
}

/// A recording-only miss uses launch-local counters.
fn kept_arrivals(
    client: &Client,
    device: &Device,
    stream: StreamId,
    count: usize,
) -> Option<Handle> {
    let find = |arrivals: &ArrivalCounters| {
        arrivals
            .kept
            .iter()
            .rev()
            .find(|(on_device, on_stream, _)| on_device == device && *on_stream == stream)
            .filter(|(_, _, counters)| {
                counters.size_in_used() / size_of::<u32>() as u64 >= count as u64
            })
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
    let counters = client.create(Bytes::from_elems(alloc::vec![0u32; count]));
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
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
fn is_planning(device: &Device, service: ServiceId, stream: StreamId) -> bool {
    match device {
        #[cfg(feature = "cubecl-cpu")]
        Device::Cpu(_) => stream_is_planning::<cubecl::cpu::CpuRuntime>(service, stream),
        #[cfg(feature = "cubecl-cuda")]
        Device::Cuda(_) => stream_is_planning::<cubecl::cuda::CudaRuntime>(service, stream),
        #[cfg(feature = "cubecl-hip")]
        Device::Hip(_) => stream_is_planning::<cubecl::hip::HipRuntime>(service, stream),
        #[cfg(feature = "cubecl-wgpu")]
        Device::Wgpu(_) => stream_is_planning::<cubecl::wgpu::WgpuRuntime>(service, stream),
        #[cfg(all(feature = "cubecl-metal", target_vendor = "apple"))]
        Device::Metal(_) => stream_is_planning::<cubecl::metal::MetalRuntime>(service, stream),
        _ => false,
    }
}

#[cfg(not(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
)))]
fn is_planning(_device: &Device, _service: ServiceId, _stream: StreamId) -> bool {
    false
}

#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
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

#[cfg(test)]
#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
mod tests {
    use super::*;
    use cubecl::execution::{StreamMode, StreamModeOverride};

    /// A discarded launch must not leave stale pool contents for the first real launch.
    #[test]
    fn counters_made_while_launches_are_discarded_start_at_zero() {
        StreamId::allocate().executes(|| {
            let device = Device::default();
            let client = device.client();
            let count = 48;
            drop(client.create(Bytes::from_elems(alloc::vec![u32::MAX; count])));

            let discarding = StreamModeOverride::new(StreamMode::Discard, &client);
            let counters = kept_arrivals(&client, &device, StreamId::current(), count)
                .expect("discarding launches permits a host copy");
            drop(discarding);

            let bytes = client
                .read_one(counters)
                .expect("the counters should read back");
            let (words, _) = bytes[..count * size_of::<u32>()].as_chunks::<4>();
            let read: alloc::vec::Vec<u32> =
                words.iter().copied().map(u32::from_ne_bytes).collect();
            assert_eq!(read, alloc::vec![0u32; count]);
        });
    }

    /// A graph may still replay against the previous allocation after growth.
    #[test]
    fn replaced_counters_stay_kept() {
        StreamId::allocate().executes(|| {
            let device = Device::default();
            let client = device.client();
            let stream = StreamId::current();
            kept_arrivals(&client, &device, stream, 8).expect("eager counters are retained");
            kept_arrivals(&client, &device, stream, 16).expect("eager counters are retained");

            let kept: Vec<usize> = ARRIVALS
                .lock()
                .kept
                .iter()
                .filter(|(on_device, on_stream, _)| *on_device == device && *on_stream == stream)
                .map(|(_, _, counters)| counters.size_in_used() as usize / size_of::<u32>())
                .collect();
            assert_eq!(kept, alloc::vec![8, 16]);
        });
    }

    fn has_retained_counters(stream: StreamId) -> bool {
        ARRIVALS
            .lock()
            .kept
            .iter()
            .any(|(_, on_stream, _)| *on_stream == stream)
    }

    #[cfg(feature = "cubecl-cpu")]
    fn pinned_cpu_client() -> (impl Drop, Device, Client, Handle) {
        static CAPTURE_LOCK: Mutex<()> = Mutex::new(());
        let guard = CAPTURE_LOCK.lock();
        let device = Device::Cpu(Default::default());
        let mut client = device.client();
        // SAFETY: This client uses only its own scratch buffers on the capture stream.
        unsafe { client.set_stream(StreamId::allocate()) };
        let partials = client.empty(size_of::<u32>());
        (guard, device, client, partials)
    }

    #[test]
    #[cfg(feature = "cubecl-cpu")]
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
    #[cfg(feature = "cubecl-cpu")]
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
        let device = Device::default();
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
        let device = Device::default();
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
            let device = Device::default();
            let client = device.client();
            let partials = client.empty(4);
            ArrivalCounterReserver::reserve(&client, &device, &partials, 2, false);
            assert!(!has_retained_counters(partials.stream));
        });
    }

    #[test]
    fn zero_count_counters_are_not_retained() {
        StreamId::allocate().executes(|| {
            let device = Device::default();
            let client = device.client();
            let partials = client.empty(4);
            ArrivalCounterReserver::reserve(&client, &device, &partials, 0, true);
            assert!(!has_retained_counters(partials.stream));
        });
    }
}
