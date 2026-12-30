//! Arrival counters shared by CubeCL kernels that reset them after each launch.

use alloc::vec::Vec;

use super::dtype_to_elem_type;
use burn_std::{
    Bytes, DType,
    device::ServiceId,
    id::StreamId,
    sync::{LazyLock, Mutex},
};
use cubecl::{Device as CubeDevice, client::Client, server::Handle, std::tensor::TensorHandle};
use hashbrown::HashMap;

/// The counters of one device and submission stream.
///
/// Every launch leaves them at zero, so one buffer serves every call on its stream, and a captured
/// graph replays over the counters it recorded. A stream can replace its eager buffer freely,
/// but the address of every recorded buffer must remain valid even after the pool grows.
#[derive(Default)]
struct ArrivalCounters {
    eager: Option<Handle>,
    recorded: Vec<Handle>,
}

impl ArrivalCounters {
    fn get(&mut self, count: usize, recording: bool) -> Option<Handle> {
        let buffer = self.eager.as_ref().or_else(|| self.recorded.last())?;
        if buffer.size_in_used() / (size_of::<u32>() as u64) < count as u64 {
            return None;
        }
        let handle = buffer.clone();
        if recording && let Some(buffer) = self.eager.take() {
            self.recorded.push(buffer);
        }
        Some(handle)
    }
}

type CounterCache = HashMap<(CubeDevice, StreamId), ArrivalCounters>;

static ARRIVALS: LazyLock<Mutex<CounterCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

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
        device: &CubeDevice,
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

    /// Drop eager scratch on memory cleanup. Graphs can still replay on this device.
    pub fn cleanup(device: &CubeDevice) {
        ARRIVALS.lock().retain(|(on_device, _), counters| {
            if on_device != device {
                return true;
            }
            counters.eager = None;
            !counters.recorded.is_empty()
        });
    }

    /// Forget this device's buffers before releasing its server. No graph may still use them.
    pub fn release(device: &CubeDevice) {
        ARRIVALS
            .lock()
            .retain(|(on_device, _), _| on_device != device);
    }
}

fn kept_arrivals(
    client: &Client,
    device: &CubeDevice,
    stream: StreamId,
    count: usize,
) -> Option<Handle> {
    let key = (device.clone(), stream);
    let recording = client.is_capturing() && !is_planning(device, client.service_id(), stream);
    if let Some(counters) = ARRIVALS.lock().get_mut(&key)
        && let Some(handle) = counters.get(count, recording)
    {
        return Some(handle);
    }
    // A recording cannot issue a host write. Its zeroing dispatch might never run, so a
    // recording-only miss must stay local to that graph.
    if recording {
        return None;
    }

    // A host copy runs even when launches are discarded. Grow geometrically so even all the
    // recorded generations together occupy less than twice the largest allocation.
    // Submitting the allocation can wait for the device thread, which also uses this cache.
    let capacity = count.next_power_of_two();
    let buffer = client.create(Bytes::from_elems(alloc::vec![0u32; capacity]));
    let mut arrivals = ARRIVALS.lock();
    let counters = arrivals.entry(key).or_default();
    if let Some(cached) = counters.get(count, false) {
        return Some(cached);
    }
    counters.eager = Some(buffer.clone());
    Some(buffer)
}

#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
fn is_planning(device: &CubeDevice, service: ServiceId, stream: StreamId) -> bool {
    match device {
        #[cfg(feature = "cubecl-cpu")]
        CubeDevice::Cpu(_) => stream_is_planning::<cubecl::cpu::CpuRuntime>(service, stream),
        #[cfg(feature = "cubecl-cuda")]
        CubeDevice::Cuda(_) => stream_is_planning::<cubecl::cuda::CudaRuntime>(service, stream),
        #[cfg(feature = "cubecl-hip")]
        CubeDevice::Hip(_) => stream_is_planning::<cubecl::hip::HipRuntime>(service, stream),
        #[cfg(feature = "cubecl-wgpu")]
        CubeDevice::Wgpu(_) => stream_is_planning::<cubecl::wgpu::WgpuRuntime>(service, stream),
        #[cfg(all(feature = "cubecl-metal", target_vendor = "apple"))]
        CubeDevice::Metal(_) => stream_is_planning::<cubecl::metal::MetalRuntime>(service, stream),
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
fn is_planning(_device: &CubeDevice, _service: ServiceId, _stream: StreamId) -> bool {
    false
}

#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
fn stream_is_planning<R: cubecl::__private::Runtime>(service: ServiceId, stream: StreamId) -> bool {
    use burn_std::DeviceHandle;
    use cubecl::server::ServerUtilities;

    if service != ServiceId::of::<R::Server>(service.device) {
        return false;
    }
    DeviceHandle::<R::Server>::new(service.device)
        .utilities()
        .downcast::<ServerUtilities>()
        .is_ok_and(|utilities| utilities.captures.is_planning(stream))
}

// Another crate can enable `cubecl-device` with a test runtime in a Flex-only build.
// These tests open a client, so require an explicitly selected runtime.
#[cfg(test)]
#[cfg(any(
    feature = "cubecl-cpu",
    feature = "cubecl-cuda",
    feature = "cubecl-hip",
    feature = "cubecl-wgpu",
    feature = "cubecl-wgpu-msl",
    feature = "cubecl-vulkan",
    feature = "cubecl-webgpu",
    all(feature = "cubecl-metal", target_vendor = "apple")
))]
#[serial_test::serial(arrivals)]
mod tests {
    use super::*;
    use cubecl::execution::{StreamMode, StreamModeOverride};

    /// A discarded launch must not leave stale pool contents for the first real launch.
    #[test]
    fn counters_made_while_launches_are_discarded_start_at_zero() {
        StreamId::allocate().executes(|| {
            let device = CubeDevice::default();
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

    #[test]
    fn eager_counters_reuse_spare_capacity_until_cleanup() {
        let device = CubeDevice::default();
        let client = device.client();
        StreamId::allocate().executes(|| {
            let stream = StreamId::current();
            let reserve = |count| kept_arrivals(&client, &device, stream, count).unwrap();
            let first = reserve(8);
            let next = reserve(9);
            let reused = reserve(10);
            assert_ne!(first.binding().memory.id(), next.to_binding().memory.id());
            assert_eq!(next.binding().memory.id(), reused.binding().memory.id());

            ArrivalCounterReserver::cleanup(&device);
            assert!(!has_retained_counters(stream));
        });
    }

    fn has_retained_counters(stream: StreamId) -> bool {
        ARRIVALS
            .lock()
            .keys()
            .any(|(_, on_stream)| *on_stream == stream)
    }

    #[cfg(feature = "cubecl-cpu")]
    fn pinned_cpu_client() -> (CubeDevice, Client, Handle) {
        let device = CubeDevice::Cpu(Default::default());
        let mut client = device.client();
        // SAFETY: This client uses only its own scratch buffers on the capture stream.
        unsafe { client.set_stream(StreamId::allocate()) };
        let partials = client.empty(size_of::<u32>());
        (device, client, partials)
    }

    #[test]
    #[cfg(feature = "cubecl-cpu")]
    fn recorded_counters_survive_growth_and_cleanup_until_release() {
        let (device, client, partials) = pinned_cpu_client();
        let reserve =
            |count| ArrivalCounterReserver::reserve(&client, &device, &partials, count, true);

        client.graph_prepare().expect("start planning");
        let planned = reserve(2);
        client.graph_end_run().expect("finish planning");
        client.start_capture().expect("start recording");
        let recorded = reserve(2);
        let graph = client.stop_capture().expect("finish recording");

        let id = planned.binding().memory.id();
        assert_eq!(id, recorded.binding().memory.id());
        assert_ne!(id, reserve(8).binding().memory.id());
        ArrivalCounterReserver::cleanup(&device);
        assert_eq!(id, reserve(2).binding().memory.id());

        drop(graph);
        ArrivalCounterReserver::release(&device);
        assert!(!has_retained_counters(partials.stream));
    }

    #[test]
    #[cfg(feature = "cubecl-cpu")]
    fn recording_a_cache_miss_leaves_eager_counters_unallocated() {
        let (device, client, partials) = pinned_cpu_client();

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
        // A different workspace on the same stream shares its counters.
        let partials = client.empty(4);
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
