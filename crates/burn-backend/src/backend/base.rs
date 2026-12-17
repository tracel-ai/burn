use crate::RandomKey;
use burn_std::DType;
pub use burn_std::{ExecutionError, backtrace::BackTrace};

use crate::distributed::DistributedOps;
pub use crate::element::Element;
use crate::ops::*;
use crate::tensor::{BoolTensor, FloatTensor, IntTensor, QuantizedTensor};
use crate::{TensorData, TensorMetadata};
use alloc::string::String;
use alloc::vec::Vec;
use enumset::{EnumSet, EnumSetType};

use crate::distributed::{DistributedParamId, DistributedParams};

use super::DeviceOps;
use super::profile::profile_unsupported;
use super::{
    DeviceDescription, DeviceTelemetry, HostTransfer, MemoryReport, Peak, PeakError, PeakKey,
};
use super::{
    EnvironmentBundle, EnvironmentError, EnvironmentId, EnvironmentOrigin, EnvironmentSummary,
    PruneOptions, Pruned, SaveOptions,
};
use super::{ExecutionMode, ExecutionModeToken, ExecutionStatistics, UnknownExecutionMode};
use super::{ProfileDuration, ProfileOptions, ProfileToken, profile_system_time};

/// The mapping of types used by Backend and traits.
pub trait BackendTypes: Clone + Send + Sync + core::fmt::Debug + 'static {
    /// Device type.
    type Device: DeviceOps;

    /// Tensor primitive to be used for all float operations.
    type FloatTensorPrimitive: TensorMetadata<Device = Self::Device> + 'static;

    /// Tensor primitive to be used for all int operations.
    type IntTensorPrimitive: TensorMetadata<Device = Self::Device> + 'static;

    /// Tensor primitive to be used for all bool operations.
    type BoolTensorPrimitive: TensorMetadata<Device = Self::Device> + 'static;

    /// Tensor primitive to be used for all quantized operations.
    type QuantizedTensorPrimitive: TensorMetadata<Device = Self::Device> + 'static;

    /// Captured graph primitive returned by [`Backend::graph_stop_capture`] and
    /// consumed by [`Backend::graph_replay`]: a backend-owned recording of a
    /// launch sequence that replays as a single dispatch.
    ///
    /// Backends without graph-capture support use [`GraphUnsupported`], an
    /// uninhabited type — their capture methods only ever error, so no value of
    /// it can exist.
    type GraphPrimitive: Clone + Send + Sync + core::fmt::Debug + 'static;
}

/// Captured graph primitive type used by the backend (see
/// [`BackendTypes::GraphPrimitive`]).
pub type BackendGraph<B> = <B as BackendTypes>::GraphPrimitive;

/// Placeholder [graph primitive](BackendTypes::GraphPrimitive) for backends
/// without graph-capture support.
///
/// Uninhabited: `graph_stop_capture` on such backends always errors, so a value
/// of this type can never be constructed (and `graph_replay` can never be called).
#[derive(Debug, Clone, Copy)]
pub enum GraphUnsupported {}

/// The error returned by the default (unsupported) graph-capture methods.
fn graph_unsupported() -> ExecutionError {
    ExecutionError::Generic {
        reason: alloc::string::String::from("graph capture is not supported by this backend"),
        backtrace: BackTrace::capture(),
    }
}

/// This trait defines all types and functions needed for a backend to be used with burn.
///
/// ## Design
///
/// This trait aims to be as unopinionated as possible and allows implementations to define
/// their own types and patterns. Therefore, there are few pre-defined abstractions baked
/// into this trait.
///
/// Backends must define their own tensor types for each data type: `float`, `int`, and `bool`.
/// Since we minimize assumptions, we chose to separate these types, as they are used in
/// different contexts. However, some backends may have a generic tensor type that is used
/// for all data types.
///
/// ### Eager Mode
///
/// Because burn supports dynamic graphs, the backend trait is designed around kernel
/// implementations that can be called without any mutable context or graph. This may not be
/// ideal for backends that want to configure their computational graphs and execute them
/// multiple times.
///
/// To implement this kind of backend, channels could be used to communicate with a backend
/// server thread to build the computation graphs and re-execute the ones that are repeated,
/// with some form of cache. Once that pattern has matured, a graph mode backend trait could
/// be extracted from it, allowing other backends of the same kind to be quickly integrated
/// with burn. This pattern could also be used to create an operation fusion trait, which
/// allows backends to define what kind of graph structures can be fused into one operation.
///
/// ### Multi-Threaded
///
/// Backend tensor types are all `Clone` + `Send`, which allows them to be safely
/// sent between threads. It is recommended to wrap tensors with [Arc](alloc::sync::Arc),
/// which avoids copying the tensor's buffer. Note that it is still possible to mutate and
/// reuse tensors' buffer without locking; see the next section on the Mutable API.
///
/// ### Mutable API
///
/// There is no mutable or inplace operation API to implement, but that does not mean that
/// backends cannot support them. Using [try_unwrap](alloc::sync::Arc::try_unwrap) and
/// [get_mut](alloc::sync::Arc::get_mut) allows backends to have access to an owned or mutable
/// reference to their tensor buffer data structure if the tensor is not shared. In that case,
/// backends can dispatch to their owned inplace operations for better performance.
///
/// ## Documentation
///
/// Most of the documentation for each function can be found on the user API
#[cfg_attr(doc, doc = crate::doc_tensor!())]
#[cfg_attr(not(doc), doc = "`Tensor`")]
/// struct in the `burn-tensor` crate.
/// For modules, public functions are often created, which can be used by `burn-core` modules.
pub trait Backend:
    BackendTypes
    + FloatTensorOps<Self>
    + BoolTensorOps<Self>
    + IntTensorOps<Self>
    + ModuleOps<Self>
    + ActivationOps<Self>
    + QTensorOps<Self>
    + TransactionOps<Self>
    + DistributedOps<Self>
    + CollectiveOps<Self>
    + Clone
    + Default
    + Sized
    + Send
    + Sync
    + core::fmt::Debug
    + 'static
{
    /// If autodiff is enabled.
    fn ad_enabled(_device: &Self::Device) -> bool {
        false
    }

    /// Sets the current allocation mode to persistent.
    #[allow(unused_variables)]
    fn memory_persistent_allocations<
        Output: Send,
        Input: Send,
        Func: Fn(Input) -> Output + Send,
    >(
        device: &Self::Device,
        input: Input,
        func: Func,
    ) -> Output {
        func(input)
    }

    /// Manually triggers a memory cleanup on the given device.
    #[allow(unused_variables)]
    fn memory_cleanup(device: &Self::Device) {}

    /// Release what the process holds on `device`, its memory, compiled kernels and driver
    /// context included. A backend that holds nothing between calls keeps the default, which
    /// does nothing.
    ///
    /// # Assumptions
    ///
    /// No tensor of the device is alive, and no thread holds back the drop of one it dropped
    /// while panicking.
    ///
    /// # Guarantees
    ///
    /// On success, the next use of the device starts it again. Every other device keeps
    /// serving, another backend's device of the same index included.
    ///
    /// # Errors
    ///
    /// When the device does not reach the release in time. It may still hold what it held.
    #[allow(unused_variables)]
    fn release_device(device: &Self::Device) -> Result<(), ExecutionError> {
        Ok(())
    }

    /// What `device` is, as its driver states it, without opening it: cheap
    /// enough to describe every device a machine has. `None` from a backend
    /// whose driver states nothing.
    #[allow(unused_variables)]
    fn device_description(device: &Self::Device) -> Option<DeviceDescription> {
        None
    }

    /// One reading of the counters of the card behind `device`. Every figure
    /// is `None` from a backend that reads none.
    #[allow(unused_variables)]
    fn measure_telemetry(device: &Self::Device) -> DeviceTelemetry {
        DeviceTelemetry::default()
    }

    /// What `device`'s allocator holds now, after the work registered so far
    /// on the calling stream. `None` from a backend that does not report it,
    /// or whose stream has failed.
    #[allow(unused_variables)]
    fn measure_memory(device: &Self::Device) -> Option<MemoryReport> {
        None
    }

    /// The peak throughput of `device` for each of `keys`, in order, or an error.
    /// Backends may reuse cached measurements or probe supported keys when probing is enabled.
    /// The default implementation returns [`PeakError::Unsupported`] for every key.
    #[allow(unused_variables)]
    fn measure_peaks(device: &Self::Device, keys: &[PeakKey]) -> Vec<Result<Peak, PeakError>> {
        keys.iter().map(|_| Err(PeakError::Unsupported)).collect()
    }

    /// Measure every peak the backend's kernel estimates read on `device`, and keep each where
    /// they read it, so no estimate launches a probe while kernels are gathered or tunes measured.
    /// A peak already kept is not measured again. A backend whose estimates read no peak measures
    /// nothing.
    #[allow(unused_variables)]
    fn measure_device_peaks(device: &Self::Device) {}

    /// The peak throughput of the link from `from` to `to` for each of `sizes`, in order, in bytes
    /// per second when one transfer moves that many bytes: the peak, or why the link has none.
    /// Every size is [unsupported](PeakError::Unsupported) by a backend that runs no link probe,
    /// and between a device and itself.
    #[allow(unused_variables)]
    fn measure_link(
        from: &Self::Device,
        to: &Self::Device,
        sizes: &[u64],
    ) -> Vec<Result<Peak, PeakError>> {
        sizes.iter().map(|_| Err(PeakError::Unsupported)).collect()
    }

    /// The peak throughput of the link between the calling process and `device` for each of
    /// `sizes`, in order, in bytes per second when one transfer moves that many bytes the way
    /// `transfer` names: the peak, or why the link has none. It depends on where the caller is, so
    /// a remote device answers for this process's network. Every size is
    /// [unsupported](PeakError::Unsupported) by a backend that runs no host link probe.
    #[allow(unused_variables)]
    fn measure_host_link(
        device: &Self::Device,
        transfer: HostTransfer,
        sizes: &[u64],
    ) -> Vec<Result<Peak, PeakError>> {
        sizes.iter().map(|_| Err(PeakError::Unsupported)).collect()
    }

    /// Name of the backend.
    fn name(device: &Self::Device) -> String;

    /// Seeds the backend on the specified device.
    ///
    /// There is no guarantee that only the specified device will be seeded, but it is guaranteed
    /// that at least the specified device will be seeded.
    ///
    /// In all cases, this should ensure deterministic execution for a single-threaded program.
    /// Random operations already requested retain their reserved keys, even if not yet executed.
    fn seed(device: &Self::Device, seed: u64);

    /// Advances the backend's implicit random generator and returns a key for one random operation.
    ///
    /// Call before queueing work. The returned key remains valid after reseeding, and
    /// executing an explicitly keyed operation must not advance this generator.
    fn next_random_key(device: &Self::Device) -> RandomKey;

    /// Sync the backend, ensure that all computation are finished.
    fn sync(_device: &Self::Device) -> Result<(), ExecutionError> {
        Ok(())
    }

    /// Measure how long the device spends on the work `func` puts on the
    /// calling stream, in device time.
    ///
    /// The window opens where the stream is when the call is made and closes
    /// where the stream is when `func` returns: work the stream still owed
    /// from before falls in, and work a backend queues past the end (a
    /// batching backend's last operations, unless `options` flush) falls out.
    /// Nothing is waited on — the [`ProfileDuration`] resolves later, when
    /// the device has stamped both ends — so windows nest without the inner
    /// ones being charged to the outer. Work on other streams is not kept
    /// out, and not counted. A window that nothing ran in reads as no time.
    ///
    /// The default is [`profile_system_time`]: wall-clock time between two
    /// syncs, for a backend with no device clock to read. That one does wait,
    /// and an inner window's syncs are charged to the outer.
    ///
    /// # Errors
    ///
    /// The device refused to open or close the window, or work inside it
    /// failed and took the measurement with it. `func` has run by then — a
    /// window that could not be opened does not cancel the work it was asked
    /// to measure — and its output is lost with the error, as it would be on
    /// the read that the failure surfaces on without a window.
    ///
    /// **A failure that the device only reports later is not here.** The
    /// measurement is resolved after this returns, so anything the device
    /// learns in between — and everything a *remote* server reports, which
    /// travels back with the measurement rather than ahead of it — arrives as
    /// a window that resolves to no measurement, with the reason in the log.
    /// A caller that must distinguish "nothing ran" from "the server failed"
    /// cannot do it from the `Result` alone.
    fn profile<O: Send + 'static>(
        device: &Self::Device,
        options: ProfileOptions,
        func: impl FnOnce() -> O + Send,
    ) -> Result<(O, ProfileDuration), ExecutionError> {
        let _ = options;
        profile_system_time::<Self, O>(device, func)
    }

    /// Open a [profiling window](Self::profile) at the calling stream's
    /// current position, to be closed with
    /// [`profile_end`](Self::profile_end) from the same stream.
    ///
    /// For a caller that cannot bracket the work in a closure: a backend that
    /// forwards operations to be executed on another thread opens and closes
    /// the window from that thread, in order with the operations.
    ///
    /// `None` from a backend that opens no windows and measures only with
    /// [`profile`](Self::profile) — the default — so the caller can bracket
    /// with [`profile_system_time`] instead.
    fn profile_start(_device: &Self::Device) -> Result<Option<ProfileToken>, ExecutionError> {
        Ok(None)
    }

    /// Close the window `token` at the calling stream's current position.
    ///
    /// When `options` flush, the work the backend still holds queued for the
    /// stream executes first, so it falls inside the window. A backend that
    /// forwards the close passes `options` along, so a queue further down
    /// the chain — a remote server's fusion, say — is flushed too.
    ///
    /// Errors on a backend whose [`profile_start`](Self::profile_start) hands
    /// out no token.
    fn profile_end(
        _device: &Self::Device,
        _token: ProfileToken,
        _options: ProfileOptions,
    ) -> Result<ProfileDuration, ExecutionError> {
        Err(profile_unsupported())
    }

    /// Drop the window `token` opened without measuring it, for a caller that
    /// will never reach [`profile_end`](Self::profile_end).
    ///
    /// **An open window is not free**, and the cost is not paid once: a
    /// backend holds a start event, keeps timestamp writes on, or retains
    /// command buffers for as long as one is open, and on wgpu every later
    /// pass keeps rewriting the live window's end slot. So a window whose
    /// caller unwound between the two calls is abandoned rather than left,
    /// which is what [`profile_with_tokens`](crate::profile_with_tokens) does
    /// on the panic path.
    ///
    /// Cannot fail and answers nothing: it is called while a panic is already
    /// unwinding, where there is nobody left to tell. The default closes the
    /// window and discards the measurement, which every backend can already
    /// do; one that can drop a window without recording an end does that
    /// instead.
    fn profile_abandon(device: &Self::Device, token: ProfileToken) {
        let _ = Self::profile_end(device, token, ProfileOptions::default());
    }

    /// Open `mode` on `device` until
    /// [`execution_mode_close`](Self::execution_mode_close).
    ///
    /// - A [`ProcessMode`](super::ProcessMode) applies to all the device's work, and counts what
    ///   that work triggers into the token's
    ///   [statistics](Self::execution_mode_statistics).
    /// - A [`StreamMode`](super::StreamMode) applies to the calling stream's work alone, whatever
    ///   the process mode says: what a step that has to run for real inside a
    ///   pass that discards launches opens. It counts nothing.
    ///
    /// Opens after every operation registered so far on the calling stream:
    /// a backend that queues operations runs those first, under the mode they
    /// were registered in. Operations another stream still holds queued are
    /// not waited for, and may run under the new mode.
    ///
    /// `None`, the default, from a backend that compiles nothing and so runs
    /// every launch whatever the mode: the work runs, and nothing is counted.
    ///
    /// The contract is the device's: at least `device` runs under a process
    /// mode. A backend whose runtime only applies one to the whole process
    /// applies it to every device of that process — on a server, to the work
    /// of all its clients — and refuses a second process mode while one is
    /// open there.
    ///
    /// # Errors
    ///
    /// Another process mode is open where this one would apply, or the device
    /// could not be reached.
    fn execution_mode_open(
        _device: &Self::Device,
        _mode: ExecutionMode,
    ) -> Result<Option<ExecutionModeToken>, ExecutionError> {
        Ok(None)
    }

    /// What the work run under the mode `token` opened has triggered so far;
    /// nothing, for a stream mode. Opens and closes nothing, so it can be read
    /// from any thread while the work runs.
    ///
    /// # Errors
    ///
    /// The backend has no mode open under `token`, or the device could not be
    /// reached.
    fn execution_mode_statistics(
        _device: &Self::Device,
        _token: ExecutionModeToken,
    ) -> Result<ExecutionStatistics, ExecutionError> {
        Err(UnknownExecutionMode.into())
    }

    /// Close the mode `token` opened, after every operation registered so far
    /// on [the stream it was opened on](ExecutionModeToken::opened_on), and
    /// answer what the work run under it triggered.
    ///
    /// A backend that fails to run the queued operations still closes the
    /// mode, and answers the failure: a mode left open would discard every
    /// later launch.
    ///
    /// # Errors
    ///
    /// The backend has no mode open under `token`, the queued operations
    /// failed, or the device could not be reached.
    fn execution_mode_close(
        _device: &Self::Device,
        _token: ExecutionModeToken,
    ) -> Result<ExecutionStatistics, ExecutionError> {
        Err(UnknownExecutionMode.into())
    }

    /// Create the compute environment `name` in the storage `device` reaches,
    /// holding what `origin` says, and answer its id. It is active nowhere
    /// until [activated](Self::environment_activate).
    ///
    /// An environment of that name already in the storage is replaced.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment, the environment to replace is
    /// active, a fork's source lives in a storage `device` does not reach, or
    /// the storage refused the write.
    fn environment_create(
        _device: &Self::Device,
        _name: String,
        _origin: EnvironmentOrigin,
    ) -> Result<EnvironmentId, EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// Make `id` the compute environment `device`'s work reads and writes,
    /// after every operation registered so far on the calling stream, and
    /// answer the one it replaces.
    ///
    /// The contract is the device's: at least `device` works in it. A backend
    /// whose runtime keeps one environment for the whole process activates it
    /// for every device of that process — on a server, for every client.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment, or `id` lives in a storage
    /// `device` does not reach.
    fn environment_activate(
        _device: &Self::Device,
        _id: EnvironmentId,
    ) -> Result<EnvironmentId, EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// The compute environment `device`'s work reads and writes now.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment.
    fn environment_active(_device: &Self::Device) -> Result<EnvironmentId, EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// Serialize the compute environment `id` whole, after every operation
    /// registered so far on the calling stream, so what that work compiled
    /// and tuned is in it. The bundle carries the name `options` gives it and
    /// the [stamp](super::BuildStamp) of the executable that saved it, the
    /// server's for a remote device.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment, `id` lives in a storage
    /// `device` does not reach, or the storage refused the read.
    fn environment_save(
        _device: &Self::Device,
        _id: EnvironmentId,
        _options: SaveOptions,
    ) -> Result<EnvironmentBundle, EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// Count what the compute environment `id` holds as it stands, without
    /// saving it and without waiting on the operations registered before:
    /// cheap enough to ask after every step of a build.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment, `id` lives in a storage
    /// `device` does not reach, or the storage refused the read.
    fn environment_summary(
        _device: &Self::Device,
        _id: EnvironmentId,
    ) -> Result<EnvironmentSummary, EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// Bring what `origin` holds into the compute environment `id`, after
    /// every operation registered so far on the calling stream: a key `id`
    /// already holds keeps its value, and every other entry of `origin` is
    /// added. The merge only writes entries and never activates an
    /// environment, so the active one is not switched. Merging an
    /// environment into itself changes nothing.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment, `id` or a fork's source lives
    /// in a storage `device` does not reach, or the storage refused the write.
    fn environment_merge(
        _device: &Self::Device,
        _id: EnvironmentId,
        _origin: EnvironmentOrigin,
    ) -> Result<(), EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// Remove from the compute environment `id` the compiled kernels the work
    /// never loaded, after every operation registered so far on the calling
    /// stream: those only an autotune race loaded, those another executable
    /// compiled, and the build records `options` does not keep. What the work
    /// loaded and the autotune answers stay. A
    /// [save](Self::environment_save) after it holds no space the removed
    /// entries took.
    ///
    /// # Errors
    ///
    /// The backend keeps no compute environment, `id` lives in a storage
    /// `device` does not reach, or the storage refused the write.
    fn environment_prune(
        _device: &Self::Device,
        _id: EnvironmentId,
        _options: PruneOptions,
    ) -> Result<Pruned, EnvironmentError> {
        Err(EnvironmentError::unsupported())
    }

    /// Prepare `device` for an upcoming graph capture and start planning the work it will
    /// record: until [`graph_start_capture`](Backend::graph_start_capture), the work's launches
    /// do everything short of running, so kernels compile, tunes measure and the memory grows
    /// to what the recording needs. Each run of the work ends with
    /// [`graph_end_run`](Backend::graph_end_run). No-op by default.
    ///
    /// The closure-based `capture` helper of `burn-tensor` drives this whole sequence.
    ///
    /// # Errors
    ///
    /// An implementation fails when a capture is already under way on the calling stream,
    /// leaving it as it was.
    fn graph_prepare(_device: &Self::Device) -> Result<(), ExecutionError> {
        Ok(())
    }

    /// End one planning run of the work, with what it returned still held, and answer whether
    /// it allocated what the run before it did: the work has settled, and the recording can
    /// follow it. What the last run left allocated is the work's output, which the recording
    /// keeps off the memory the device's other graphs replay over.
    ///
    /// An implementation answers once every operation registered before it on the calling stream
    /// has been issued, so the run's temporaries are released and only what the caller holds
    /// counts as an output. `true` by default, for a backend that needs no planning runs.
    ///
    /// # Errors
    ///
    /// An implementation fails when the calling stream is not planning a capture, and ends
    /// the capture it was planning when it fails for any other reason: the stream runs its
    /// launches again, and the caller has nothing left to end.
    fn graph_end_run(_device: &Self::Device) -> Result<bool, ExecutionError> {
        Ok(true)
    }

    /// Start the next planning run of the work, once the last one ended with
    /// [`graph_end_run`](Backend::graph_end_run): the first starts with
    /// [`graph_prepare`](Backend::graph_prepare). Between two runs, what the device allocates, a
    /// fresh input say, is not the work's: it is left out of the plan, and kept off the memory
    /// the device's other graphs replay over.
    ///
    /// An implementation starts it once every operation registered before it on the calling
    /// stream has been issued, so what was registered between the runs stays out of it. `Ok` by
    /// default, for a backend that needs no planning runs.
    ///
    /// # Errors
    ///
    /// An implementation fails when the calling stream is not planning a capture or a run is
    /// already under way, and ends the capture it was planning when it fails: the stream runs
    /// its launches again, and the caller has nothing left to end.
    fn graph_start_run(_device: &Self::Device) -> Result<(), ExecutionError> {
        Ok(())
    }

    /// Begin recording launches on `device` into a graph (see
    /// [`graph_stop_capture`](Backend::graph_stop_capture)). Errors on backends
    /// without hardware graph support, so callers fall back to re-running.
    fn graph_start_capture(_device: &Self::Device) -> Result<(), ExecutionError> {
        Err(graph_unsupported())
    }

    /// Stop recording and return the captured [graph](BackendTypes::GraphPrimitive),
    /// ready to [`graph_replay`](Backend::graph_replay).
    fn graph_stop_capture(_device: &Self::Device) -> Result<BackendGraph<Self>, ExecutionError> {
        Err(graph_unsupported())
    }

    /// Replay a captured [graph](BackendTypes::GraphPrimitive) — one dispatch
    /// re-running the recorded launches against their original buffers.
    ///
    /// # Safety
    ///
    /// The replay dispatches raw device work against the exact buffers recorded
    /// at capture time, with nothing tracking whether those buffers are still
    /// valid. The caller must guarantee, for every tensor the captured closure
    /// read or wrote:
    ///
    /// - its buffer is still alive — no tensor referenced by the graph has been
    ///   freed (and its memory possibly reallocated) since capture;
    /// - it is not concurrently read or written by work on another stream or
    ///   thread while the replay executes;
    /// - input refreshes and output reads are issued on the stream the graph
    ///   was captured on, so they order correctly against the replay.
    unsafe fn graph_replay(
        _device: &Self::Device,
        _graph: &BackendGraph<Self>,
    ) -> Result<(), ExecutionError> {
        Err(graph_unsupported())
    }

    /// Flush any pending operation of the backend.
    ///
    /// # Errors
    ///
    /// Returns an [`ExecutionError`] when the pending operations cannot be dispatched, e.g. on
    /// a device that is poisoned.
    fn flush(_device: &Self::Device) -> Result<(), ExecutionError>;

    /// Marks the given data as being used as a staging buffer for transfer between CPU and
    /// accelerators like GPUs.
    ///
    /// The given data might be transferred to pinned memory or another format to improve data transfer
    /// speed.
    fn staging<'a, Iter>(_data: Iter, _device: &Self::Device)
    where
        Iter: Iterator<Item = &'a mut TensorData>,
    {
    }

    /// Whether the type is fully supported by the specified device for general operations.
    ///
    /// A type is considered supported if it can be used for the full suite of tensor
    /// operations, including storage, conversion, and basic arithmetic.
    ///
    /// Returning `false` does not necessarily mean the device cannot handle the type at all.
    /// For instance, a device might support a type only for specialized hardware
    /// acceleration (e.g., matrix multiplication) but lack general arithmetic support. Such
    /// types should return `false` here as they are not globally supported.
    fn supports_dtype(device: &Self::Device, dtype: DType) -> bool {
        Self::dtype_usage(device, dtype).is_superset(DTypeUsage::general())
    }

    /// Returns the [DTypeUsageSet] for the given [DType] on the specified device.
    fn dtype_usage(device: &Self::Device, dtype: DType) -> DTypeUsageSet;

    /// Returns the number of devices available on this backend.
    /// `device` is a reference device used to determine the underlying backend that should be queried.
    /// A CUDA device will return all devices available to CUDA, a Vulkan device will return all
    /// devices available to Vulkan, etc.
    fn device_count(type_id: u16) -> usize;
}

/// Trait that allows a backend to support autodiff.
pub trait AutodiffBackend: Backend {
    /// The inner backend type.
    type InnerBackend: Backend<Device = Self::Device>;

    /// Gradients type.
    type Gradients: Send;

    /// Backward pass.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor is the last node of computational graph where the gradients are computed.
    ///
    /// # Returns
    ///
    /// The gradients.
    fn backward(tensor: FloatTensor<Self>) -> Self::Gradients;

    /// Returns the gradients of a tensor.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to extract the gradients from.
    ///
    /// # Returns
    ///
    /// An optional tensor containing the gradient.
    fn grad(
        tensor: &FloatTensor<Self>,
        grads: &Self::Gradients,
    ) -> Option<FloatTensor<Self::InnerBackend>>;

    /// Pops the gradients of a tensor and returns them.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to pop the gradients from.
    /// * `grads` - The gradients.
    ///
    /// # Returns
    ///
    /// An optional tensor containing the given gradients.
    fn grad_remove(
        tensor: &FloatTensor<Self>,
        grads: &mut Self::Gradients,
    ) -> Option<FloatTensor<Self::InnerBackend>>;

    /// Replace the gradients of a tensor with the one provided.
    ///
    /// If no gradient existed for the provided tensor, register it.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to pop the gradients from.
    /// * `grads` - The gradients.
    /// * `grad` - The updated grad tensor.
    fn grad_replace(
        tensor: &FloatTensor<Self>,
        grads: &mut Self::Gradients,
        grad: FloatTensor<Self::InnerBackend>,
    );

    /// Returns the tensor with inner backend type.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to get the inner backend tensor for.
    ///
    /// # Returns
    ///
    /// The inner backend tensor.
    fn inner(tensor: FloatTensor<Self>) -> FloatTensor<Self::InnerBackend>;

    /// Returns the tensor with inner backend type.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to get the inner backend tensor for.
    ///
    /// # Returns
    ///
    /// The inner backend tensor.
    fn int_inner(tensor: IntTensor<Self>) -> IntTensor<Self::InnerBackend>;

    /// Returns the tensor with inner backend type.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to get the inner backend tensor for.
    ///
    /// # Returns
    ///
    /// The inner backend tensor.
    fn bool_inner(tensor: BoolTensor<Self>) -> BoolTensor<Self::InnerBackend>;

    /// Returns the tensor with inner backend type.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The tensor to get the inner backend tensor for.
    ///
    /// # Returns
    ///
    /// The inner backend tensor.
    fn q_inner(tensor: QuantizedTensor<Self>) -> QuantizedTensor<Self::InnerBackend>;

    /// Converts the inner backend tensor to the autodiff backend tensor.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The inner backend tensor to convert.
    ///
    ///
    /// # Returns
    ///
    /// The autodiff backend tensor.
    fn from_inner(tensor: FloatTensor<Self::InnerBackend>) -> FloatTensor<Self>;

    /// Converts the inner backend tensor to the autodiff backend tensor.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The inner backend tensor to convert.
    ///
    ///
    /// # Returns
    ///
    /// The autodiff backend tensor.
    fn int_from_inner(tensor: IntTensor<Self::InnerBackend>) -> IntTensor<Self>;

    /// Converts the inner backend tensor to the autodiff backend tensor.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The inner backend tensor to convert.
    ///
    ///
    /// # Returns
    ///
    /// The autodiff backend tensor.
    fn bool_from_inner(tensor: BoolTensor<Self::InnerBackend>) -> BoolTensor<Self>;

    /// Converts the inner backend tensor to the autodiff backend tensor.
    ///
    /// # Arguments
    ///
    /// * `tensor` - The inner backend tensor to convert.
    ///
    ///
    /// # Returns
    ///
    /// The autodiff backend tensor.
    fn q_from_inner(tensor: QuantizedTensor<Self::InnerBackend>) -> QuantizedTensor<Self>;

    /// Mark the tensor as distributed across multiple devices.
    /// The gradients will be aggregated during the backward pass.
    ///
    /// This function does nothing when distributed training is not available.
    fn set_distributed_params(
        tensor: FloatTensor<Self>,
        _param_id: DistributedParamId,
    ) -> FloatTensor<Self> {
        tensor
    }

    /// Returns the distributed parameters if the tensor was marked as distributed.
    fn distributed_params(_tensor: &FloatTensor<Self>) -> Option<DistributedParams> {
        None
    }

    /// Returns true if the tensor was marked as distributed.
    fn is_distributed(_tensor: &FloatTensor<Self>) -> bool {
        false
    }
}

/// Describes how a data type can be used on a given device.
///
/// A data type may be supported for different classes of operations. Not all
/// data types that appear in hardware or kernel implementations are suitable
/// for general-purpose tensor operations.
#[derive(Debug, EnumSetType)]
pub enum DTypeUsage {
    /// The type can be stored in device memory and converted to and from
    /// other supported data types.
    Storage,
    /// The type supports general-purpose arithmetic and common tensor
    /// operations (e.g. elementwise ops, reductions, etc.).
    Arithmetic,
    /// The type is supported by hardware-accelerated execution paths.
    ///
    /// This typically indicates support for accelerator-backed compute units (e.g., tensor
    /// cores executing MMA instructions) for high-performance operations such as matrix
    /// multiplication and operations that lower to it.
    ///
    /// # Notes
    /// - A type can be both [`Arithmetic`](DTypeUsage::Arithmetic) and
    ///   [`Accelerated`](DTypeUsage::Accelerated) if it supports general-purpose operations
    ///   *and* accelerated paths.
    /// - If a type is marked as `Accelerated` but not `Arithmetic`, it is not
    ///   suitable for general-purpose tensor operations and may only be used
    ///   in specific accelerated operations.
    ///
    /// `Accelerated` is a **flag**, not a detailed descriptor. It does not enumerate which
    /// operations are accelerated or which accelerator features are available.
    Accelerated,
}

/// A set of [DTypeUsage] representing the total capabilities of a data type on a device.
pub type DTypeUsageSet = EnumSet<DTypeUsage>;

impl DTypeUsage {
    /// Returns the usage set required for general-purpose tensor support.
    pub fn general() -> DTypeUsageSet {
        DTypeUsage::Storage | DTypeUsage::Arithmetic
    }
}
