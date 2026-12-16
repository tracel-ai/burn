use crate::{Tensor, bridge::BridgeTensor, kind::Basic};
use std::collections::VecDeque;

/// A tensor or a fixed collection of tensors accepted or returned by [`capture_fn`](crate::capture_fn).
///
/// Derive `GraphValue` on named or tuple structs whose fields are themselves graph values.
/// Each field keeps the same rank, shape, dtype and device across replays.
///
/// # Assumptions
///
/// Implementations encode each tensor once in a fixed order and decode in that same order.
/// The structure and field types must be independent of the tensors' contents.
pub trait GraphValue: Sized {
    /// Append the tensor leaves of this value in declaration order.
    #[doc(hidden)]
    fn encode(self, tensors: &mut GraphTensors);
    /// Rebuild a value by consuming exactly its leaves in declaration order.
    #[doc(hidden)]
    fn decode(tensors: &mut GraphTensors) -> Self;
}

/// Tensor storage used by the `GraphValue` derive.
#[derive(Default)]
#[doc(hidden)]
pub struct GraphTensors(pub(super) VecDeque<BridgeTensor>);

impl GraphTensors {
    pub(super) fn collect(value: impl GraphValue) -> Self {
        let mut tensors = Self::default();
        value.encode(&mut tensors);
        tensors
    }

    pub(super) fn unpack<T: GraphValue>(mut self) -> T {
        let value = T::decode(&mut self);
        assert!(self.0.is_empty(), "GraphValue::decode left tensors unused");
        value
    }
}

impl<const D: usize, K: Basic> GraphValue for Tensor<D, K> {
    fn encode(self, tensors: &mut GraphTensors) {
        tensors.0.push_back(self.primitive);
    }

    fn decode(tensors: &mut GraphTensors) -> Self {
        let leaf = tensors
            .0
            .pop_front()
            .expect("GraphValue::decode exhausted its inputs");
        assert_eq!(leaf.rank(), D, "Wrong tensor rank in GraphValue::decode");
        let dtype = leaf.dtype();
        let kind = if dtype.is_bool() {
            crate::kind::Kind::Bool
        } else if dtype.is_int() || dtype.is_uint() {
            crate::kind::Kind::Int
        } else {
            crate::kind::Kind::Float
        };
        assert_eq!(K::KIND, kind, "Wrong tensor kind in GraphValue::decode");
        Self::new(leaf)
    }
}

macro_rules! tuple {
    ($($index:tt: $ty:ident),+) => {
        impl<$($ty: GraphValue),+> GraphValue for ($($ty,)+) {
            fn encode(self, tensors: &mut GraphTensors) {
                $(self.$index.encode(tensors);)+
            }
            fn decode(tensors: &mut GraphTensors) -> Self {
                ($($ty::decode(tensors),)+)
            }
        }
    };
}

tuple!(0: A, 1: B);
tuple!(0: A, 1: B, 2: C);
tuple!(0: A, 1: B, 2: C, 3: D);
