use super::{RouterChannel, RouterClient, RouterGraph, RouterTensor, get_client};
use alloc::{format, string::String, vec::Vec};
use burn_backend::RandomKey;
use burn_backend::{
    Backend, BackendGraph, BackendTypes, DType, DeviceDescription, DeviceTelemetry,
    EnvironmentBundle, EnvironmentError, EnvironmentId, EnvironmentOrigin, EnvironmentSummary,
    ExecutionError, ExecutionMode, ExecutionModeToken, ExecutionStatistics, HostTransfer,
    MemoryReport, Peak, PeakError, PeakKey, ProfileDuration, ProfileOptions, ProfileToken,
    PruneOptions, Pruned, SaveOptions, profile_with_tokens,
};
use core::marker::PhantomData;

/// A backend that forwards the tensor operations to the appropriate backend (given multiple backends).
pub struct BackendRouter<R: RouterChannel> {
    r: PhantomData<R>,
}

impl<R: RouterChannel> core::fmt::Debug for BackendRouter<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_fmt(format_args!("router"))
    }
}

impl<R: RouterChannel> Clone for BackendRouter<R> {
    fn clone(&self) -> Self {
        Self { r: PhantomData }
    }
}

impl<R: RouterChannel> Default for BackendRouter<R> {
    fn default() -> Self {
        Self { r: PhantomData }
    }
}

impl<R: RouterChannel> BackendTypes for BackendRouter<R> {
    type Device = R::Device;

    type FloatTensorPrimitive = RouterTensor<R::Client>;
    type IntTensorPrimitive = RouterTensor<R::Client>;
    type BoolTensorPrimitive = RouterTensor<R::Client>;
    type QuantizedTensorPrimitive = RouterTensor<R::Client>;

    type GraphPrimitive = RouterGraph<R::Client>;
}

impl<R: RouterChannel> Backend for BackendRouter<R> {
    fn name(device: &Self::Device) -> String {
        format!("router<{}>", R::name(device))
    }

    fn seed(device: &Self::Device, seed: u64) {
        let client = get_client::<R>(device);
        client.seed(seed);
    }

    fn next_random_key(device: &Self::Device) -> RandomKey {
        get_client::<R>(device).next_random_key()
    }

    fn sync(device: &Self::Device) -> Result<(), ExecutionError> {
        let client = get_client::<R>(device);
        client.sync()
    }

    fn profile<O: Send + 'static>(
        device: &Self::Device,
        options: ProfileOptions,
        func: impl FnOnce() -> O + Send,
    ) -> Result<(O, ProfileDuration), ExecutionError> {
        // The interpreter is where the window opens; the flush travels to it
        // with the close, for the queue of the backend behind it to drain.
        profile_with_tokens::<Self, O>(device, options, func)
    }

    fn profile_start(device: &Self::Device) -> Result<Option<ProfileToken>, ExecutionError> {
        let client = get_client::<R>(device);
        client.profile_start()
    }

    fn profile_end(
        device: &Self::Device,
        token: ProfileToken,
        options: ProfileOptions,
    ) -> Result<ProfileDuration, ExecutionError> {
        let client = get_client::<R>(device);
        client.profile_end(token, options)
    }

    fn profile_abandon(device: &Self::Device, token: ProfileToken) {
        let client = get_client::<R>(device);
        client.profile_abandon(token);
    }

    fn execution_mode_open(
        device: &Self::Device,
        mode: ExecutionMode,
    ) -> Result<Option<ExecutionModeToken>, ExecutionError> {
        let client = get_client::<R>(device);
        client.execution_mode_open(mode)
    }

    fn execution_mode_statistics(
        device: &Self::Device,
        token: ExecutionModeToken,
    ) -> Result<ExecutionStatistics, ExecutionError> {
        let client = get_client::<R>(device);
        client.execution_mode_statistics(token)
    }

    fn execution_mode_close(
        device: &Self::Device,
        token: ExecutionModeToken,
    ) -> Result<ExecutionStatistics, ExecutionError> {
        let client = get_client::<R>(device);
        client.execution_mode_close(token)
    }

    fn environment_create(
        device: &Self::Device,
        name: String,
        origin: EnvironmentOrigin,
    ) -> Result<EnvironmentId, EnvironmentError> {
        let client = get_client::<R>(device);
        client.environment_create(name, origin)
    }

    fn environment_activate(
        device: &Self::Device,
        id: EnvironmentId,
    ) -> Result<EnvironmentId, EnvironmentError> {
        let client = get_client::<R>(device);
        client.environment_activate(id)
    }

    fn environment_active(device: &Self::Device) -> Result<EnvironmentId, EnvironmentError> {
        let client = get_client::<R>(device);
        client.environment_active()
    }

    fn environment_save(
        device: &Self::Device,
        id: EnvironmentId,
        options: SaveOptions,
    ) -> Result<EnvironmentBundle, EnvironmentError> {
        let client = get_client::<R>(device);
        client.environment_save(id, options)
    }

    fn environment_summary(
        device: &Self::Device,
        id: EnvironmentId,
    ) -> Result<EnvironmentSummary, EnvironmentError> {
        get_client::<R>(device).environment_summary(id)
    }

    fn environment_merge(
        device: &Self::Device,
        id: EnvironmentId,
        origin: EnvironmentOrigin,
    ) -> Result<(), EnvironmentError> {
        get_client::<R>(device).environment_merge(id, origin)
    }

    fn environment_prune(
        device: &Self::Device,
        id: EnvironmentId,
        options: PruneOptions,
    ) -> Result<Pruned, EnvironmentError> {
        get_client::<R>(device).environment_prune(id, options)
    }

    fn device_description(device: &Self::Device) -> Option<DeviceDescription> {
        get_client::<R>(device).device_description()
    }

    fn measure_telemetry(device: &Self::Device) -> DeviceTelemetry {
        get_client::<R>(device).measure_telemetry()
    }

    fn measure_memory(device: &Self::Device) -> Option<MemoryReport> {
        get_client::<R>(device).measure_memory()
    }

    fn measure_peaks(device: &Self::Device, keys: &[PeakKey]) -> Vec<Result<Peak, PeakError>> {
        get_client::<R>(device).measure_peaks(keys)
    }

    fn measure_link(
        from: &Self::Device,
        to: &Self::Device,
        sizes: &[u64],
    ) -> Vec<Result<Peak, PeakError>> {
        get_client::<R>(from).measure_link(to, sizes)
    }

    fn measure_host_link(
        device: &Self::Device,
        transfer: HostTransfer,
        sizes: &[u64],
    ) -> Vec<Result<Peak, PeakError>> {
        get_client::<R>(device).measure_host_link(transfer, sizes)
    }

    fn supports_dtype(device: &Self::Device, dtype: DType) -> bool {
        get_client::<R>(device).supports_dtype(dtype)
    }

    fn dtype_usage(device: &Self::Device, dtype: DType) -> burn_backend::DTypeUsageSet {
        let client = get_client::<R>(device);
        client.dtype_usage(dtype)
    }

    fn device_count(_: u16) -> usize {
        // This is what was there before, not sure if it's actually correct
        1
    }

    fn flush(device: &Self::Device) -> Result<(), ExecutionError> {
        let client = get_client::<R>(device);
        client.flush()
    }

    fn graph_prepare(device: &Self::Device) -> Result<(), ExecutionError> {
        let client = get_client::<R>(device);
        client.graph_prepare()
    }

    fn graph_end_run(device: &Self::Device) -> Result<bool, ExecutionError> {
        let client = get_client::<R>(device);
        client.graph_end_run()
    }

    fn graph_start_run(device: &Self::Device) -> Result<(), ExecutionError> {
        let client = get_client::<R>(device);
        client.graph_start_run()
    }

    // The interpreter records the graph on its own backend, so the capture opens and closes
    // there, in order with the operations around it.
    fn graph_start_capture(device: &Self::Device) -> Result<(), ExecutionError> {
        let client = get_client::<R>(device);
        client.graph_start_capture()
    }

    fn graph_stop_capture(device: &Self::Device) -> Result<BackendGraph<Self>, ExecutionError> {
        let client = get_client::<R>(device);
        let id = client.graph_stop_capture()?;
        Ok(RouterGraph::new(id, client))
    }

    unsafe fn graph_replay(
        _device: &Self::Device,
        graph: &BackendGraph<Self>,
    ) -> Result<(), ExecutionError> {
        // Safety: forwarded verbatim from this method's own contract.
        unsafe { graph.replay() }
    }
}
