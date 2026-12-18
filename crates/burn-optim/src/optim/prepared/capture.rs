use super::{Bound, PreparedOptimizer, Source, StepContext};
use crate::{DynOptimizer, DynState, OptimizerStateMapper, dispatch_rank};
use burn_core::tensor::{Bool, GraphTensors, GraphValue, Int, Tensor, TensorData};
use std::{cell::RefCell, sync::Arc};

/// Type-erased bindings used by the training plan.
#[doc(hidden)]
pub trait UpdateGraph: Send + Sync {
    fn write(&self, state: &DynState, output: &mut GraphTensors) -> usize;
    fn read(&self, state: &DynState, input: &mut GraphTensors, time: usize) -> DynState;
    fn inputs(&self, lr: f64, time: usize, double: bool) -> TensorData;
    fn bind(&self, inputs: Tensor<1>) -> Arc<dyn DynOptimizer>;
}

impl<O: PreparedOptimizer> UpdateGraph for O {
    fn write(&self, state: &DynState, output: &mut GraphTensors) -> usize {
        dispatch_rank!(state.rank(), D => {
            let state = state.downcast_ref::<O::State<D>>();
            O::map_state::<D, _>(state.clone(), &Leaves::Write(RefCell::new(output)));
            O::time::<D>(state)
        })
    }

    fn read(&self, state: &DynState, input: &mut GraphTensors, time: usize) -> DynState {
        dispatch_rank!(state.rank(), D => {
            let state = state.downcast_ref::<O::State<D>>().clone();
            let mut state = O::map_state::<D, _>(state, &Leaves::Read(RefCell::new(input)));
            O::set_time::<D>(&mut state, time);
            DynState::create(state, D)
        })
    }

    fn inputs(&self, lr: f64, time: usize, double: bool) -> TensorData {
        let mut inputs = None;
        self.prepare(StepContext(Source::Host {
            lr,
            time,
            output: Some(&mut |values| {
                let shape = [values.len()];
                inputs = Some(if double {
                    TensorData::new(values.to_vec(), shape)
                } else {
                    TensorData::new(values.iter().map(|&v| v as f32).collect(), shape)
                });
            }),
        }));
        inputs.expect("Prepared optimizer must call StepContext::values")
    }

    fn bind(&self, inputs: Tensor<1>) -> Arc<dyn DynOptimizer> {
        let step = self.prepare(StepContext(Source::Inputs(&inputs)));
        Arc::new(Bound {
            optimizer: self.clone(),
            step,
        })
    }
}

enum Leaves<'a> {
    Write(RefCell<&'a mut GraphTensors>),
    Read(RefCell<&'a mut GraphTensors>),
}

impl Leaves<'_> {
    fn visit<T: GraphValue + Clone>(&self, tensor: T) -> T {
        match self {
            Self::Write(output) => {
                tensor.clone().encode(&mut output.borrow_mut());
                tensor
            }
            Self::Read(input) => T::decode(&mut input.borrow_mut()),
        }
    }
}

impl OptimizerStateMapper for Leaves<'_> {
    fn map<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        self.visit(tensor)
    }
    fn map_int<const D: usize>(&self, tensor: Tensor<D, Int>) -> Tensor<D, Int> {
        self.visit(tensor)
    }
    fn map_bool<const D: usize>(&self, tensor: Tensor<D, Bool>) -> Tensor<D, Bool> {
        self.visit(tensor)
    }
}
