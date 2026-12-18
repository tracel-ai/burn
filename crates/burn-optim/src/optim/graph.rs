//! Opt-in graph bindings. Eager optimizers have no state mapping or input layout requirements.
use crate::{
    DynOptimizer, DynState, LearningRate, MappableOptimizer, Optimizer, OptimizerStateMapper,
    dispatch_rank,
};
use burn_core::tensor::{Bool, Device, GraphTensors, GraphValue, Int, Tensor, TensorData};
use std::{cell::RefCell, sync::Arc};

/// An optimizer whose tensor update can be replayed with `N` changing host values.
///
/// Return `Some(OptimizerGraph::new(self))` from [Optimizer::graph] to opt in.
/// The optimizer can use [crate::PreparedOptimizer::prepare] for shared host math.
/// It must return a state for each active parameter (use `Some(())` for stateless
/// updates) and keep its tensor layout stable after the first update. Only the
/// counter exposed by [Self::update_count] may change on the host during replay.
pub trait CapturableOptimizer<const N: usize>: MappableOptimizer {
    /// Compute all changing scalar inputs from the effective rate and the
    /// one-based update number. Without a counter, the number is always one.
    fn graph_inputs(&self, lr: LearningRate, update: usize) -> [f64; N];

    /// Record the tensor part of [Optimizer::step]. The inputs are broadcastable
    /// singleton tensors in the same order as [Self::graph_inputs], converted to
    /// the weight's dtype. The update must match eager execution.
    fn apply_graph<const D: usize>(
        &self,
        inputs: [Tensor<D>; N],
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>);

    /// Locate the completed-update count for both recording and restoration.
    /// Leave this unset for optimizers whose update is independent of the count.
    fn update_count<const D: usize>(_state: &mut Self::State<D>) -> Option<&mut usize> {
        None
    }
}

/// Type-erased graph support returned by [Optimizer::graph].
pub struct OptimizerGraph(pub(crate) Box<dyn UpdateGraph>);

impl OptimizerGraph {
    /// Register a fixed, nonempty set of host inputs for an optimizer.
    pub fn new<const N: usize, O: CapturableOptimizer<N>>(optimizer: &O) -> Self {
        const { assert!(N > 0, "Optimizer graphs require a nonempty input vector") }
        Self(Box::new(Adapter::<O, N>(optimizer.clone())))
    }
}

pub(crate) trait UpdateGraph: Send + Sync {
    fn write(&self, state: &DynState, output: &mut GraphTensors) -> Option<usize>;
    fn read(&self, state: &DynState, input: &mut GraphTensors, time: Option<usize>) -> DynState;
    fn inputs(&self, lr: LearningRate, time: usize, double: bool) -> TensorData;
    fn bind(&self, inputs: Tensor<1>) -> Arc<dyn DynOptimizer>;
}

struct Adapter<O, const N: usize>(O);

impl<const N: usize, O: CapturableOptimizer<N>> UpdateGraph for Adapter<O, N> {
    fn write(&self, state: &DynState, output: &mut GraphTensors) -> Option<usize> {
        dispatch_rank!(state.rank(), D => {
            let mut state = state.downcast_ref::<O::State<D>>().clone();
            let time = O::update_count::<D>(&mut state).copied();
            O::map_state::<D, _>(state, &Leaves::Write(RefCell::new(output)));
            time
        })
    }

    fn read(&self, state: &DynState, input: &mut GraphTensors, time: Option<usize>) -> DynState {
        dispatch_rank!(state.rank(), D => {
            let state = state.downcast_ref::<O::State<D>>().clone();
            let mut state = O::map_state::<D, _>(state, &Leaves::Read(RefCell::new(input)));
            if let Some(count) = O::update_count::<D>(&mut state) {
                *count = time.expect("Optimizer changed its update counter layout");
            }
            DynState::create(state, D)
        })
    }

    fn inputs(&self, lr: LearningRate, time: usize, double: bool) -> TensorData {
        let values = self.0.graph_inputs(lr, time);
        if double {
            TensorData::new(values.to_vec(), [N])
        } else {
            TensorData::new(values.map(|v| v as f32).to_vec(), [N])
        }
    }

    fn bind(&self, inputs: Tensor<1>) -> Arc<dyn DynOptimizer> {
        assert_eq!(inputs.dims(), [N]);
        let values = core::array::from_fn(|i| {
            let range = i..i + 1;
            inputs.clone().slice([range])
        });
        Arc::new(Bound::<O, N> {
            optimizer: self.0.clone(),
            values,
        })
    }
}

// Reuse the module's rank dispatch, parameter traversal and state representation.
#[derive(Clone)]
struct Bound<O, const N: usize> {
    optimizer: O,
    values: [Tensor<1>; N],
}

impl<const N: usize, O: CapturableOptimizer<N>> Optimizer for Bound<O, N> {
    type State<const D: usize> = O::State<D>;

    fn step<const D: usize>(
        &self,
        _: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let inputs = self
            .values
            .each_ref()
            .map(|value| value.clone().cast(tensor.dtype()).reshape([1usize; D]));
        self.optimizer.apply_graph(inputs, tensor, grad, state)
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        O::to_device::<D>(state, device)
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
