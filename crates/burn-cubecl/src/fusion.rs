use crate::{CubeBackend, CubeDevice, kernel, tensor::CubeTensor};
use burn_backend::tensor::{BoolTensor, FloatTensor, IntTensor, QuantizedTensor};
use burn_backend::{DType, Shape};
pub use burn_cubecl_fusion::{CubeFusionHandle, FallbackOperation, Tiles};
use burn_fusion::{
    Collective, CollectivePart, FusionBackend, FusionRuntime,
    stream::{FallbackOp, OrderedExecution},
};
use burn_ir::{BackendIr, TensorHandle};

mod elector;
mod registry;
pub use burn_cubecl_fusion::optim::{CubeOptimization, CubeOptimizationState, FusedOperation};
pub use registry::{
    BUILTIN_NAMES, CubeFuser, OptimizationProvider, RegistryError, register, remove,
};

impl burn_fusion::Optimization<FusionCubeRuntime> for CubeOptimization {
    fn execute(
        &mut self,
        context: &mut burn_fusion::stream::Context<
            <FusionCubeRuntime as FusionRuntime>::FusionHandle,
        >,
        execution: &OrderedExecution<FusionCubeRuntime>,
    ) {
        self.run(context, &|index| {
            let operation = execution.operation_within_optimization(index);
            Box::new(FallbackOperationWrapper::new(operation))
        })
    }

    fn to_state(&self) -> CubeOptimizationState {
        Self::to_state(self)
    }

    fn from_state(device: &CubeDevice, state: CubeOptimizationState) -> Self {
        registry::restore(device, state)
    }
}

struct FallbackOperationWrapper<O: Clone> {
    operation: O,
}

impl<O: Clone> FallbackOperationWrapper<O> {
    fn new(op: O) -> Self {
        Self { operation: op }
    }
}

impl FallbackOperation for FallbackOperationWrapper<FallbackOp<FusionCubeRuntime>> {
    fn run(&self, context: &mut burn_fusion::stream::Context<CubeFusionHandle>) {
        // Through `FallbackOp`, so unfused work inside a fused block obeys the
        // same rule as unfused work outside one: an operation whose input a
        // failure claims does not run, and its outputs take that failure.
        self.operation.execute(&mut context.handles);
    }
}

impl BackendIr for CubeBackend {
    type Handle = CubeFusionHandle;

    fn float_tensor(handle: TensorHandle<Self::Handle>) -> FloatTensor<Self> {
        into_tensor(handle.handle, handle.shape)
    }

    fn int_tensor(handle: TensorHandle<Self::Handle>) -> IntTensor<Self> {
        into_tensor(handle.handle, handle.shape)
    }

    fn bool_tensor(handle: TensorHandle<Self::Handle>) -> BoolTensor<Self> {
        into_tensor(handle.handle, handle.shape)
    }

    fn quantized_tensor(handle: TensorHandle<Self::Handle>) -> QuantizedTensor<Self> {
        into_tensor(handle.handle, handle.shape)
    }

    fn float_tensor_handle(tensor: FloatTensor<Self>) -> Self::Handle {
        tensor.into()
    }

    fn int_tensor_handle(tensor: IntTensor<Self>) -> Self::Handle {
        tensor.into()
    }

    fn bool_tensor_handle(tensor: BoolTensor<Self>) -> Self::Handle {
        tensor.into()
    }

    fn quantized_tensor_handle(tensor: QuantizedTensor<Self>) -> Self::Handle {
        tensor.into()
    }
}

impl FusionRuntime for FusionCubeRuntime {
    type OptimizationState = CubeOptimizationState;
    type Optimization = CubeOptimization;
    type FusionHandle = CubeFusionHandle;
    type FusionDevice = CubeDevice;

    fn fusers(device: CubeDevice) -> Vec<Box<dyn burn_fusion::OperationFuser<Self::Optimization>>> {
        registry::fusers(&device)
    }
}

/// Fusion runtime for JIT runtimes.
#[derive(Debug)]
pub struct FusionCubeRuntime;

impl FusionBackend for CubeBackend {
    type FusionRuntime = FusionCubeRuntime;

    type FullPrecisionBackend = CubeBackend;

    fn cast_float(tensor: FloatTensor<Self>, dtype: DType) -> Self::Handle {
        kernel::cast(tensor, dtype).into()
    }

    fn memory_persistent(device: &Self::Device, enabled: bool) {
        use cubecl::MemoryAllocationMode;

        let client = device.client();
        let mode = match enabled {
            true => MemoryAllocationMode::Persistent,
            false => MemoryAllocationMode::Auto,
        };
        // Safety: called from the fusion execution thread, whose stream is the
        // one every fused operation allocates on.
        unsafe { client.allocation_mode(mode) };
    }

    fn collective_parts(
        devices: &[Self::Device],
        shape: &Shape,
        dtype: DType,
        collective: Collective,
    ) -> Option<Vec<Box<dyn CollectivePart<Self>>>> {
        crate::ops::collective_parts(devices, shape, dtype, collective)
    }
}

fn into_tensor(handle: CubeFusionHandle, shape: Shape) -> CubeTensor {
    CubeTensor {
        client: handle.client.clone(),
        handle: handle.handle.clone(),
        device: handle.device.clone(),
        meta: Box::new(handle.metadata(shape)),
        dtype: handle.dtype,
        qparams: handle.qparams.clone(),
    }
}

impl From<CubeTensor> for CubeFusionHandle {
    fn from(value: CubeTensor) -> Self {
        Self {
            client: value.client.clone(),
            handle: value.handle.clone(),
            device: value.device.clone(),
            strides: value.meta.strides.clone(),
            tiles: value.meta.is_tiled().then(|| Tiles {
                shape: value.meta.shape.clone(),
                tiling: value.meta.tiling,
            }),
            dtype: value.dtype,
            qparams: value.qparams.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{CubeBackend, CubeDevice, ops::into_data_sync};
    use burn_backend::{
        BoolStore, DType, Scalar, TensorData,
        ops::{BoolTensorOps, FloatTensorOps, IntTensorOps},
    };
    use burn_fusion::Fusion;

    type Fused = Fusion<CubeBackend>;

    #[test]
    fn a_backend_int_tensor_is_an_operand_of_fused_operations() {
        let device = CubeDevice::default();
        let tensor = CubeBackend::int_from_data(TensorData::from([[1u32, 7], [42, 9]]), &device);

        let added = Fused::int_add_scalar(Fused::int_from_backend(tensor), Scalar::from(1u32));
        let read = added
            .client
            .clone()
            .resolve_tensor_int::<CubeBackend>(added)
            .unwrap();

        into_data_sync(read).assert_eq(&TensorData::from([[2u32, 8], [43, 10]]), true);
    }

    #[test]
    #[should_panic(expected = "an int tensor holds integers")]
    fn a_backend_float_tensor_is_no_int_tensor() {
        let device = CubeDevice::default();
        let tensor = CubeBackend::float_from_data(TensorData::from([1.0f32, 2.0]), &device);

        Fused::int_from_backend(tensor);
    }

    #[test]
    fn a_backend_float_tensor_is_an_operand_of_fused_operations() {
        let device = CubeDevice::default();
        let tensor = CubeBackend::float_from_data(TensorData::from([1.0f32, -2.5]), &device);

        let added =
            Fused::float_add_scalar(Fused::float_from_backend(tensor), Scalar::from(1.0f32));
        let read = added
            .client
            .clone()
            .resolve_tensor_float::<CubeBackend>(added)
            .unwrap();

        into_data_sync(read).assert_eq(&TensorData::from([2.0f32, -1.5]), true);
    }

    #[test]
    #[should_panic(expected = "a float tensor holds floats")]
    fn a_backend_int_tensor_is_no_float_tensor() {
        let device = CubeDevice::default();
        let tensor = CubeBackend::int_from_data(TensorData::from([1u32, 2]), &device);

        Fused::float_from_backend(tensor);
    }

    #[test]
    fn a_backend_bool_tensor_is_an_operand_of_fused_operations() {
        let device = CubeDevice::default();
        let data = TensorData::from([true, false]).convert_dtype(DType::Bool(BoolStore::U8));
        let tensor = CubeBackend::bool_from_data(data, &device);

        let negated = Fused::bool_not(Fused::bool_from_backend(tensor));
        let read = negated
            .client
            .clone()
            .resolve_tensor_bool::<CubeBackend>(negated)
            .unwrap();

        into_data_sync(read).assert_eq(
            &TensorData::from([false, true]).convert_dtype(DType::Bool(BoolStore::U8)),
            true,
        );
    }

    #[test]
    #[should_panic(expected = "a bool tensor holds booleans")]
    fn a_backend_int_tensor_is_no_bool_tensor() {
        let device = CubeDevice::default();
        let tensor = CubeBackend::int_from_data(TensorData::from([1u32, 0]), &device);

        Fused::bool_from_backend(tensor);
    }
}
