use super::{
    ReduceSettings,
    optimization::{FusedReduce, ReduceInstruction, ReduceOptimization},
};
use crate::{
    engine::{
        codegen::ir::FuseType,
        fuser::TraceOperationFuser,
        settings::{FuseSettings, RefLayoutSetting, VectorizationSetting},
    },
    optim::CubeOptimization,
};
use burn_fusion::{FuserStatus, OperationFuser};
use burn_ir::{BaseOperationIr, NumericOperationIr, OperationIr, ReduceDimOpIr};
use burn_std::Shape;

/// Fuses element wise operations around a reduce operation.
pub struct ReduceFuser {
    pub(crate) fuser: TraceOperationFuser,
    /// `fuser` as it stood at the reduce, its read block closed: the trace the fused reduce runs,
    /// whose write block runs after it as its own launch (`fuser_write_fallback`).
    fuser_read: Option<TraceOperationFuser>,
    pub(crate) fuser_read_fallback: TraceOperationFuser,
    fuser_write_fallback: TraceOperationFuser,
    settings_write: FuseSettings,
    pub(crate) device: cubecl::Device,
    pub(crate) reduce: Option<FusedReduce>,
    settings: ReduceSettings,
    allow_empty_read: bool,
}

impl Clone for ReduceFuser {
    fn clone(&self) -> Self {
        Self {
            fuser: self.fuser.clone(),
            fuser_read: self.fuser_read.clone(),
            fuser_read_fallback: self.fuser_read_fallback.clone(),
            fuser_write_fallback: self.fuser_write_fallback.clone(),
            settings_write: self.settings_write,
            device: self.device.clone(),
            reduce: self.reduce.clone(),
            settings: self.settings,
            allow_empty_read: self.allow_empty_read,
        }
    }
}

#[derive(Debug)]
pub enum ReduceFuserInfo {
    FusedReduce { shape_input_id: Shape, axis: usize },
    FusedElemwise { shape_id: Shape },
}

impl ReduceFuser {
    pub fn new(device: cubecl::Device, settings: ReduceSettings) -> Self {
        Self::new_inner(device, settings, false)
    }

    /// Create a [`ReduceFuser`] that also accepts a reduction with zero preceding read operations
    /// (an identity read block), used by [`ReduceBroadcastedFuser`](super::super::reduce_broadcasted::ReduceBroadcastedFuser)
    /// to capture Softmax and LayerNorm chains that open directly with `max_dim` or `mean_dim`.
    pub(crate) fn new_with_empty_read(device: cubecl::Device, settings: ReduceSettings) -> Self {
        Self::new_inner(device, settings, true)
    }

    fn new_inner(device: cubecl::Device, settings: ReduceSettings, allow_empty_read: bool) -> Self {
        let client = device.client();
        let props = client.properties();
        let max_bindings = props.hardware.max_bindings;
        let settings_read = FuseSettings {
            // Inplace would work, but not when we have a concrete output to write too.
            inplace: true,
            ref_layout: RefLayoutSetting::OnlyContiguous,
            choose_output_layout: false,
            broadcast: false,
            output_shape_updates: true,
            vectorization: VectorizationSetting::Activated,
        };
        let settings_write = FuseSettings {
            inplace: false,
            output_shape_updates: false,
            vectorization: VectorizationSetting::SmallerOrEqualThanPreviousBlock { block_pos: 0 },
            broadcast: false,
            ref_layout: RefLayoutSetting::OnlyContiguous,
            choose_output_layout: false,
        };
        let settings_fallback = FuseSettings::default();

        Self {
            fuser: TraceOperationFuser::new(max_bindings, settings_read),
            fuser_read: None,
            fuser_read_fallback: TraceOperationFuser::new(max_bindings, settings_fallback),
            fuser_write_fallback: TraceOperationFuser::new(max_bindings, settings_fallback),
            settings_write,
            device,
            reduce: None,
            settings,
            allow_empty_read,
        }
    }

    pub fn reduce_info(&self) -> ReduceFuserInfo {
        match &self.reduce {
            Some(reduce) => {
                let shape_input_id = reduce.op.input.shape.clone();
                let axis = reduce.axis;

                ReduceFuserInfo::FusedReduce {
                    shape_input_id,
                    axis,
                }
            }
            None => {
                let shape_id = self.fuser_read_fallback.current_output_shape.clone();
                ReduceFuserInfo::FusedElemwise { shape_id }
            }
        }
    }

    fn on_reduce(&mut self, op: &ReduceDimOpIr, inst: ReduceInstruction) {
        if self.allow_empty_read && self.fuser.len() == 0 {
            self.fuser.current_output_shape = op.input.shape.clone();
        } else if self.fuser.current_output_shape != op.input.shape {
            self.fuser.close();
            self.fuser_read_fallback.close();
            return;
        }

        let mut fuser_read = self.fuser.clone();
        fuser_read.next_block([&op.input], self.settings_write, false);
        fuser_read.current_output_shape = op.out.shape.clone();
        fuser_read.close();
        self.fuser_read = Some(fuser_read);

        let [input] = self
            .fuser
            .next_block([&op.input], self.settings_write, false);

        let output = self.fuser.output_unhandled(&op.out);
        let axis = op.axis;

        let fuse_on_write_activated = match self.settings {
            ReduceSettings::Always => true,
            // We only activate fuse-on-write when the reduction isn't on the last dimension, otherwise
            // vectorization is impossible. Only [VectorizationMode::Perpendicular] supports vectorization.
            //
            // We could still fuse some output operations, but it would probably lead to worse performance.
            ReduceSettings::OnlyParallel => axis != op.input.shape.rank() - 1,
            ReduceSettings::Never => false,
        };

        if !fuse_on_write_activated {
            self.fuser.close();
        }

        let acc = match inst {
            ReduceInstruction::Mean | ReduceInstruction::Prod | ReduceInstruction::Sum => {
                match input.precision() {
                    FuseType::F16 | FuseType::BF16 => FuseType::F32,
                    FuseType::I16 | FuseType::I8 => FuseType::I32,
                    FuseType::U16 | FuseType::U8 => FuseType::U32,
                    _ => input.precision(),
                }
            }
            _ => input.precision(),
        };

        self.reduce = Some(FusedReduce {
            input,
            output,
            acc,
            axis,
            op: op.clone(),
            use_planes: false,
            shared: false,
            inst,
        });

        self.fuser_read_fallback.close();
    }

    fn on_elemwise_read(&mut self, operation: &OperationIr) {
        let can_register =
            self.fuser.can_fuse(operation) && self.fuser_read_fallback.can_fuse(operation);

        match can_register {
            true => {
                self.fuser.fuse(operation);
                self.fuser_read_fallback.fuse(operation);
            }
            false => {
                self.fuser.close();
                self.fuser_read_fallback.close();
            }
        };
    }

    fn on_elemwise_write(&mut self, operation: &OperationIr) {
        let can_register =
            self.fuser.can_fuse(operation) && self.fuser_write_fallback.can_fuse(operation);

        match can_register {
            true => {
                self.fuser.fuse(operation);
                self.fuser_write_fallback.fuse(operation);
            }
            false => {
                self.fuser.close();
                self.fuser_write_fallback.close();
            }
        };
    }

    /// Build the reduce optimization from the fused operations. The typed
    /// counterpart of [`OperationFuser::finish`], for callers that compose the
    /// optimization further (the broadcasted-reduce blocks reuse its info).
    pub(crate) fn finish_reduce(&mut self) -> ReduceOptimization {
        let client = self.device.client();
        let trace = self.fuser.finish();
        let trace_read = self
            .fuser_read
            .as_mut()
            .expect("a fused reduce closed its read block at the reduce")
            .finish();
        let trace_read_fallback = self.fuser_read_fallback.finish();
        let trace_write_fallback = self.fuser_write_fallback.finish();
        let fuse_reduce = self.reduce.as_ref().unwrap();

        ReduceOptimization::new(
            trace,
            trace_read,
            trace_read_fallback,
            trace_write_fallback,
            client,
            self.device.clone(),
            self.len(),
            self.fuser_read_fallback.len(),
            fuse_reduce.clone(),
            self.settings,
        )
    }
}

impl OperationFuser<CubeOptimization> for ReduceFuser {
    fn fuse(&mut self, operation: &OperationIr) {
        if let FuserStatus::Closed = self.fuser.status() {
            return;
        }

        if self.reduce.is_none() {
            if let OperationIr::NumericFloat(_, op) = operation {
                match op {
                    NumericOperationIr::SumDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Sum);
                    }
                    NumericOperationIr::MeanDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Mean);
                    }
                    NumericOperationIr::ProdDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Prod);
                    }
                    NumericOperationIr::ArgMax(op) => {
                        self.on_reduce(op, ReduceInstruction::ArgMax);
                    }
                    NumericOperationIr::ArgMin(op) => {
                        self.on_reduce(op, ReduceInstruction::ArgMin);
                    }
                    NumericOperationIr::MinDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Min);
                    }
                    NumericOperationIr::MaxDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Max);
                    }
                    NumericOperationIr::MaxAbsDim(op) => {
                        self.on_reduce(op, ReduceInstruction::MaxAbs);
                    }
                    _ => {
                        self.on_elemwise_read(operation);
                    }
                };
            } else if let OperationIr::NumericInt(_, op) = operation {
                match op {
                    NumericOperationIr::SumDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Sum);
                    }
                    NumericOperationIr::MeanDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Mean);
                    }
                    NumericOperationIr::ProdDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Prod);
                    }
                    NumericOperationIr::ArgMax(op) => {
                        self.on_reduce(op, ReduceInstruction::ArgMax);
                    }
                    NumericOperationIr::ArgMin(op) => {
                        self.on_reduce(op, ReduceInstruction::ArgMin);
                    }
                    NumericOperationIr::MinDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Min);
                    }
                    NumericOperationIr::MaxDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Max);
                    }
                    NumericOperationIr::MaxAbsDim(op) => {
                        self.on_reduce(op, ReduceInstruction::MaxAbs);
                    }
                    _ => {
                        self.on_elemwise_read(operation);
                    }
                };
            } else if let OperationIr::BaseBool(op)
            | OperationIr::BaseFloat(op)
            | OperationIr::BaseInt(op) = operation
            {
                match op {
                    BaseOperationIr::AnyDim(op) => {
                        self.on_reduce(op, ReduceInstruction::Any);
                    }
                    BaseOperationIr::AllDim(op) => {
                        self.on_reduce(op, ReduceInstruction::All);
                    }
                    _ => {
                        self.on_elemwise_read(operation);
                    }
                }
            } else {
                self.on_elemwise_read(operation);
            }
        } else {
            self.on_elemwise_write(operation);
        }
    }

    fn finish(&mut self) -> CubeOptimization {
        CubeOptimization::new(self.finish_reduce())
    }

    fn reset(&mut self) {
        self.fuser.reset();
        self.fuser_read = None;
        self.fuser_read_fallback.reset();
        self.fuser_write_fallback.reset();
        self.reduce = None;
    }

    fn status(&self) -> burn_fusion::FuserStatus {
        self.fuser.status()
    }

    fn properties(&self) -> burn_fusion::FuserProperties {
        let mut properties = self.fuser.properties();
        properties.ready = self.reduce.is_some();
        properties
    }

    fn len(&self) -> usize {
        self.fuser.len() + if self.reduce.is_some() { 1 } else { 0 }
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<CubeOptimization>> {
        Box::new(self.clone())
    }
}
