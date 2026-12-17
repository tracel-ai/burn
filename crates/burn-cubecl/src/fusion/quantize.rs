//! Fuse a pointwise producer with symmetric calibration and the packed stores that consume it.
//! Each scale belongs to one cube. All moments of the same update share the producer trace.
mod kernel;

use crate::CubeDevice;
use burn_backend::{
    DType,
    quantization::{BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype},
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
    optim::{CubeOptimization, FusedOperation},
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
            stores: Vec::new(),
        }
    }

    fn store(&mut self, op: &QuantizeOpIr) -> Option<Store> {
        let scheme = op.scheme;
        if !matches!(scheme.store, QuantStore::PackedU32(0) | QuantStore::Native)
            || !matches!(scheme.value, QuantValue::Q8S | QuantValue::Q8F)
            || scheme.levels().count() != 1
            || inner_level(&scheme).dtype != ScaleDtype::F32
            || !matches!(op.qparams, QuantizeParamsIr::Dynamic)
            || op.tensor.dtype != DType::F32
            || op.tensor.status != TensorStatus::ReadWrite
        {
            return None;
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
        CubeOptimization::new(QuantizeOptimization {
            device: self.device.clone(),
            state: QuantizeState {
                trace: self.producer.finish(),
                stores: self.stores.clone(),
                len: self.len(),
            },
        })
    }

    fn reset(&mut self) {
        self.producer.reset();
        self.stores.clear();
    }

    fn status(&self) -> FuserStatus {
        self.producer.status()
    }

    fn properties(&self) -> FuserProperties {
        if self.stores.is_empty() {
            return FuserProperties::default();
        }
        let mut properties = self.producer.properties();
        // Each store removes a write of the producer and two reads for calibration and packing.
        properties.score += 300 * self.stores.len() as u64;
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
        if self.launch(context).is_none() {
            for index in 0..self.state.len {
                fallback(index).run(context);
            }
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
