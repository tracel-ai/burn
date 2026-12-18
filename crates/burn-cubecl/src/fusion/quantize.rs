//! Fuse a pointwise producer with symmetric calibration and the packed stores that consume it.
//! Each scale belongs to one cube. All moments of the same update share the producer trace.
mod kernel;

use crate::CubeDevice;
use burn_backend::{
    DType,
    quantization::{BlockExtent, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype},
};
use burn_cubecl_fusion::{
    CubeFusionHandle, FallbackOperation,
    engine::{
        codegen::ir::FuseArg,
        fuser::TraceOperationFuser,
        launch::FuseTraceLauncher,
        settings::{FuseSettings, RefLayoutSetting},
        trace::FuseTrace,
    },
    optim::{CubeOptimization, FusedOperation, elemwise::ElemwiseRunner},
};
use burn_fusion::{FuserProperties, FuserStatus, OperationFuser, stream::Context};
use burn_ir::{
    FloatOperationIr, OperationIr, QuantizeOpIr, QuantizeParamsIr, TensorId, TensorStatus,
};
use burn_std::quantization::inner_level;
use serde::{Deserialize, Serialize};

#[derive(Clone)]
pub(super) struct QuantizeFuser {
    device: CubeDevice,
    producer: TraceOperationFuser,
    fallback: Option<(QuantScheme, FuseTrace)>,
    stores: Vec<Store>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Store {
    local: FuseArg,
    output: TensorId,
}

impl QuantizeFuser {
    pub(super) fn new(device: CubeDevice) -> Self {
        let bindings = device.client().properties().hardware.max_bindings;
        let settings = FuseSettings {
            broadcast: false,
            ref_layout: RefLayoutSetting::OnlyContiguous,
            ..Default::default()
        };
        Self {
            device,
            producer: TraceOperationFuser::new(bindings, settings),
            fallback: None,
            stores: Vec::new(),
        }
    }

    // Shape entries are relative ids here. Only fixed extents can rule out
    // four-value words before the launch sees the actual dimensions.
    fn packable(size: BlockSize, rank: usize) -> bool {
        if size == BlockSize::TENSOR {
            return true;
        }
        let mut axes = size.extents_in_rank(rank);
        let aligned = match axes.next_back() {
            Some(BlockExtent::WholeAxis) => true,
            Some(BlockExtent::Values(width)) => width.get().is_multiple_of(4),
            None => false,
        };
        aligned && axes.all(|axis| axis == BlockExtent::VALUE)
    }

    fn store(&mut self, op: &QuantizeOpIr) -> Option<Store> {
        let scheme = op.scheme;
        if self.producer.len() == 0
            || !matches!(scheme.store, QuantStore::PackedU32(0) | QuantStore::Native)
            || !matches!(scheme.value, QuantValue::Q8S | QuantValue::Q8F)
            || scheme.levels().count() != 1
            || inner_level(&scheme).dtype != ScaleDtype::F32
            || !Self::packable(inner_level(&scheme).size, op.tensor.shape.num_dims())
            || !matches!(op.qparams, QuantizeParamsIr::Dynamic)
            || op.tensor.dtype != DType::F32
            || op.tensor.status != TensorStatus::ReadWrite
        {
            return None;
        }

        // Keep the producer's ordinary writes before local_output consumes them.
        // All packed stores in a launch must share a scheme.
        match &self.fallback {
            Some((first, _)) if *first != scheme => return None,
            None => self.fallback = Some((scheme, self.producer.finish())),
            _ => {}
        }
        // Each quantized output binds its codes and scales separately.
        let bindings = 2 * (self.stores.len() as u32 + 1);
        let local = self.producer.local_output(&op.tensor, bindings)?;
        Some(Store {
            local,
            output: op.out.id,
        })
    }
}

impl OperationFuser<CubeOptimization> for QuantizeFuser {
    fn fuse(&mut self, op: &OperationIr) {
        if self.status() == FuserStatus::Closed {
            return;
        }
        match op {
            OperationIr::Float(_, FloatOperationIr::Quantize(desc)) => {
                if let Some(store) = self.store(desc) {
                    self.stores.push(store);
                } else {
                    self.producer.close();
                }
            }
            _ if self.stores.is_empty() => self.producer.fuse(op),
            _ => self.producer.close(),
        }
    }

    fn finish(&mut self) -> CubeOptimization {
        let (_, trace_fallback) = self.fallback.as_ref().expect("at least one store");
        CubeOptimization::new(QuantizeOptimization {
            device: self.device.clone(),
            state: QuantizeState {
                trace: self.producer.finish(),
                trace_fallback: trace_fallback.clone(),
                stores: self.stores.clone(),
                len: self.len(),
            },
        })
    }

    fn reset(&mut self) {
        self.producer.reset();
        self.fallback = None;
        self.stores.clear();
    }

    fn status(&self) -> FuserStatus {
        self.producer.status()
    }

    fn finish_before_independent_ops(&self) -> bool {
        !self.stores.is_empty()
    }

    fn properties(&self) -> FuserProperties {
        if self.stores.is_empty() {
            return FuserProperties::default();
        }
        let mut properties = self.producer.properties();
        // The producer already scores the removed write. Calibration and packing
        // would each have read the materialized input once.
        properties.score += 200 * self.stores.len() as u64;
        properties
    }

    fn len(&self) -> usize {
        self.producer.len() + self.stores.len()
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<CubeOptimization>> {
        Box::new(self.clone())
    }
}

pub(super) struct QuantizeOptimization {
    state: QuantizeState,
    device: CubeDevice,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct QuantizeState {
    trace: FuseTrace,
    trace_fallback: FuseTrace,
    stores: Vec<Store>,
    len: usize,
}

impl Store {
    /// Relative dimensions can change on replay. Check packing before consuming inputs.
    fn geometry(&self, context: &Context<CubeFusionHandle>) -> Option<(usize, QuantScheme)> {
        let output = &context.tensors[&self.output];
        let DType::QFloat(scheme) = output.dtype else {
            return None;
        };
        let shape = &output.shape;
        let last = *shape.last()?;
        if shape.num_elements() == 0 || !last.is_multiple_of(4) {
            return None;
        }
        let size = inner_level(&scheme).size;
        if size == BlockSize::TENSOR {
            return Some((shape.num_elements(), scheme));
        }
        let block = size.values(shape.as_slice());
        let (&width, other) = block.split_last()?;
        if !other.iter().all(|&b| b == 1) || !width.is_multiple_of(4) || !last.is_multiple_of(width)
        {
            return None;
        }
        Some((width, scheme))
    }
}

impl QuantizeOptimization {
    fn launch(&self, context: &mut Context<CubeFusionHandle>) -> Option<()> {
        let state = &self.state;
        let first = state.stores.first()?;
        let (width, scheme) = first.geometry(context)?;
        let shape = context.tensors[&first.output].shape.clone();
        for store in &state.stores[1..] {
            if context.tensors[&store.output].shape != shape
                || store.geometry(context)? != (width, scheme)
            {
                return None;
            }
        }
        let client = self.device.client();
        let runner = kernel::Runner::new(&self.device, &shape, width, scheme, &state.stores)?;
        FuseTraceLauncher::new(&state.trace, &runner)
            .launch(&client, &self.device, context)
            .ok()?;
        for (store, tensor) in state.stores.iter().zip(runner.outputs) {
            context
                .handles
                .register_handle(context.tensors[&store.output].id, tensor.into());
        }
        Some(())
    }
}

impl FusedOperation for QuantizeOptimization {
    const NAME: &'static str = "Quantize";
    type State = QuantizeState;

    fn num_ops_fused(&self) -> usize {
        self.state.len
    }

    fn max_relative_shape_id(&self) -> Option<usize> {
        self.state.trace.max_relative_shape_id()
    }

    fn run(
        &mut self,
        context: &mut Context<CubeFusionHandle>,
        fallback: &dyn Fn(usize) -> Box<dyn FallbackOperation>,
    ) {
        if self.launch(context).is_some() {
            return;
        }
        // Relative shapes can outgrow the packed kernel on replay. Only replay
        // the stores individually when the ordinary producer can still launch.
        let state = &self.state;
        let producer = FuseTraceLauncher::new(&state.trace_fallback, &ElemwiseRunner);
        let start = if producer
            .launch(&self.device.client(), &self.device, context)
            .is_ok()
        {
            state.len - state.stores.len()
        } else {
            0
        };
        for index in start..state.len {
            fallback(index).run(context);
        }
    }

    fn to_state(&self) -> Self::State {
        self.state.clone()
    }

    fn from_state(device: &CubeDevice, state: Self::State) -> Self {
        Self {
            device: device.clone(),
            state,
        }
    }
}
