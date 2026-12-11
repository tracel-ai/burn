use super::*;
use crate::{CustomOpRegistry, TensorInterpreter};
use burn_backend::{
    DTypeUsageSet, DeviceDescription, DeviceTelemetry, EnvironmentBundle, EnvironmentError,
    EnvironmentId, EnvironmentOrigin, EnvironmentSummary, ExecutionMode, ExecutionModeToken,
    ExecutionStatistics, HostTransfer, MemoryReport, Peak, PeakError, PeakKey, ProfileDuration,
    ProfileOptions, ProfileToken, PruneOptions, Pruned, RandomKey, SaveOptions,
};
use burn_ir::HandleContainer;

// Device controls cross the same type-erasure boundary as operation submission. Their signatures
// are identical on the client and the native backend, apart from the native device argument.
macro_rules! device_operations {
    ($emit:ident) => {
        $emit! {
            fn sync() -> Result<(), ExecutionError>;
            fn flush() -> Result<(), ExecutionError>;
            fn seed(seed: u64);
            fn next_random_key() -> RandomKey;
            fn supports_dtype(dtype: DType) -> bool;
            fn dtype_usage(dtype: DType) -> DTypeUsageSet;
            fn profile_start() -> Result<Option<ProfileToken>, ExecutionError>;
            fn profile_end(token: ProfileToken, options: ProfileOptions) -> Result<ProfileDuration, ExecutionError>;
            fn profile_abandon(token: ProfileToken);
            fn execution_mode_open(mode: ExecutionMode) -> Result<Option<ExecutionModeToken>, ExecutionError>;
            fn execution_mode_statistics(token: ExecutionModeToken) -> Result<ExecutionStatistics, ExecutionError>;
            fn execution_mode_close(token: ExecutionModeToken) -> Result<ExecutionStatistics, ExecutionError>;
            fn environment_create(name: String, origin: EnvironmentOrigin) -> Result<EnvironmentId, EnvironmentError>;
            fn environment_activate(id: EnvironmentId) -> Result<EnvironmentId, EnvironmentError>;
            fn environment_active() -> Result<EnvironmentId, EnvironmentError>;
            fn environment_save(id: EnvironmentId, options: SaveOptions) -> Result<EnvironmentBundle, EnvironmentError>;
            fn environment_summary(id: EnvironmentId) -> Result<EnvironmentSummary, EnvironmentError>;
            fn environment_merge(id: EnvironmentId, origin: EnvironmentOrigin) -> Result<(), EnvironmentError>;
            fn environment_prune(id: EnvironmentId, options: PruneOptions) -> Result<Pruned, EnvironmentError>;
            fn device_description() -> Option<DeviceDescription>;
            fn measure_telemetry() -> DeviceTelemetry;
            fn measure_memory() -> Option<MemoryReport>;
            fn measure_peaks(keys: &[PeakKey]) -> Vec<Result<Peak, PeakError>>;
            fn measure_host_link(transfer: HostTransfer, sizes: &[u64]) -> Vec<Result<Peak, PeakError>>;
        }
    };
}

macro_rules! declare_operations {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) $(-> $out:ty)?;)*) => {
        $(fn $name(&self, $($arg: $ty),*) $(-> $out)?;)*
    };
}

macro_rules! native_operations {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) $(-> $out:ty)?;)*) => {
        $(fn $name(&self, $($arg: $ty),*) $(-> $out)? {
            B::$name(&self.device, $($arg),*)
        })*
    };
}

macro_rules! client_operations {
    ($(fn $name:ident($($arg:ident: $ty:ty),*) $(-> $out:ty)?;)*) => {
        $(fn $name(&self, $($arg: $ty),*) $(-> $out)? {
            self.executor().$name($($arg),*)
        })*
    };
}

pub(super) trait Executor: Send + Sync {
    fn upload(&self, id: TensorId, data: TensorData);
    fn register_op(&self, op: OperationIr);
    fn register_alias(&self, new_id: TensorId, src_id: TensorId);
    fn read_tensor_async(&self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>>;
    fn read_tensors_async(
        &self,
        tensors: &[TensorIr],
    ) -> DynFut<Result<Vec<TensorData>, ExecutionError>>;
    fn replay(&self, graph: &Graph, bindings: GraphBindings);
    device_operations!(declare_operations);
}

pub(super) struct LocalExecutor<B: IrBackend> {
    device: B::Device,
    handles: Mutex<HandleContainer<B::Handle>>,
    custom_ops: CustomOpRegistry<B>,
}

impl<B: IrBackend> LocalExecutor<B> {
    pub(super) fn new(device: B::Device) -> Self {
        Self {
            handles: Mutex::new(HandleContainer::new()),
            custom_ops: CustomOpRegistry::default(),
            device,
        }
    }
}

impl<B: IrBackend> Executor for LocalExecutor<B> {
    fn upload(&self, id: TensorId, data: TensorData) {
        let handle = TensorInterpreter::<B>::handle_from_data(data, &self.device);
        self.handles.lock().register_handle(id, handle);
    }

    fn register_op(&self, op: OperationIr) {
        TensorInterpreter::<B>::execute_op(&self.device, &self.custom_ops, &mut &self.handles, &op)
    }

    fn register_alias(&self, new_id: TensorId, src_id: TensorId) {
        TensorInterpreter::<B>::alias_handle(&mut self.handles.lock(), new_id, src_id)
    }

    fn read_tensor_async(&self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>> {
        TensorInterpreter::<B>::read_with(&mut &self.handles, tensor)
    }

    fn read_tensors_async(
        &self,
        tensors: &[TensorIr],
    ) -> DynFut<Result<Vec<TensorData>, ExecutionError>> {
        TensorInterpreter::<B>::read_batch_with(&mut &self.handles, tensors)
    }

    fn replay(&self, graph: &Graph, bindings: GraphBindings) {
        graph.for_each_bound_operation(bindings, |op| self.register_op(op))
    }

    device_operations!(native_operations);
}

impl RouterClient for ExternalClient {
    type Device = ExternalDevice;

    fn device(&self) -> Self::Device {
        self.device.clone()
    }

    fn create_empty_handle(&self) -> TensorId {
        // The low 16 bits identify the owner. Graph replay reserves the high bit for intermediates.
        let local = self
            .registration()
            .next_tensor
            .fetch_add(1, Ordering::Relaxed);
        assert!(local < 1 << 47, "External device exhausted its tensor IDs");
        TensorId::new(local << 16 | u64::from(self.registration().index))
    }

    fn register_tensor_data(&self, data: TensorData) -> RouterTensor<Self> {
        let (shape, dtype) = (data.shape().clone(), data.dtype());
        let id = self.create_empty_handle();
        self.executor().upload(id, data);
        RouterTensor::new(id, shape, dtype, self.clone())
    }

    fn register_op(&self, op: OperationIr) {
        let owner = self.registration().index;
        if let Some(foreign) = op.inputs().find(|tensor| tensor.id.value() as u16 != owner) {
            // into_ir transferred final-use handles to this operation. Release them on their
            // owners before rejecting the operation, including those on a different client.
            for tensor in op
                .inputs()
                .filter(|tensor| tensor.status == TensorStatus::ReadWrite)
            {
                if let Some(owner) = ExternalDevice::lookup(tensor.id.value() as u16) {
                    owner
                        .0
                        .executor
                        .register_op(OperationIr::Drop(tensor.clone()));
                }
            }
            panic!(
                "External operation inputs belong to different device registrations: {} belongs to {} but the operation runs on {owner}",
                foreign.id,
                foreign.id.value() as u16
            );
        }
        self.executor().register_op(op)
    }

    fn read_tensor_async(&self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>> {
        self.executor().read_tensor_async(tensor)
    }

    fn read_tensors_async(
        &self,
        tensors: Vec<TensorIr>,
    ) -> DynFut<Result<Vec<TensorData>, ExecutionError>> {
        self.executor().read_tensors_async(&tensors)
    }

    fn reserve_shared_input(&self, id: TensorId) -> Option<TensorId> {
        let alias = self.create_empty_handle();
        self.executor().register_alias(alias, id);
        Some(alias)
    }

    fn register_alias(&self, new_id: TensorId, src_id: TensorId) {
        self.executor().register_alias(new_id, src_id)
    }

    fn register_and_execute_graph(
        &self,
        graph_id: GraphId,
        ops: Vec<OperationIr>,
        bindings: GraphBindings,
    ) {
        let graph = Graph::new(ops);
        self.registration()
            .graphs
            .lock()
            .insert(graph_id, graph.clone());
        self.executor().replay(&graph, bindings)
    }

    fn execute_graph(&self, graph_id: GraphId, bindings: GraphBindings) {
        let graph = self
            .registration()
            .graphs
            .lock()
            .get(&graph_id)
            .cloned()
            .expect("An external graph must be registered before execution");
        self.executor().replay(&graph, bindings)
    }

    device_operations!(client_operations);
}
