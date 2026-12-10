use crate::{RecordState, StateSink, StateSource, join_path};
use burn_core::tensor::Device;
use burn_pack::Scalar;

const WEIGHT_AUX_KEY: &str = "__precision.weight_aux";
// Declare the auxiliary outside its subtree so checked resume detects a missing payload.
const HAS_AUXILIARY_KEY: &str = "__precision.has-auxiliary";
const STATELESS_KEY: &str = "__precision.stateless";

#[derive(Clone)]
pub(super) struct PrecisionState<S, A> {
    pub statistics: Option<S>,
    pub auxiliary: Option<A>,
}

impl<S: RecordState, A: RecordState> RecordState for PrecisionState<S, A> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        match &self.statistics {
            Some(state) => state.state_flatten(prefix, out),
            None => out.push_scalar(prefix, STATELESS_KEY, true.into()),
        }
        if let Some(auxiliary) = &self.auxiliary {
            out.push_scalar(prefix, HAS_AUXILIARY_KEY, true.into());
            auxiliary.state_flatten(&join_path(prefix, WEIGHT_AUX_KEY), out);
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        read_precision_state(
            prefix,
            src,
            |path, src| S::state_unflatten(path, src, device),
            |path, src| A::state_unflatten(path, src, device),
        )
    }

    fn state_validate(prefix: &str, src: &mut StateSource) -> Option<()> {
        read_precision_state(prefix, src, S::state_validate, A::state_validate).map(|_| ())
    }
}

fn read_precision_state<S, A>(
    prefix: &str,
    src: &mut StateSource,
    read_statistics: impl FnOnce(&str, &mut StateSource) -> Option<S>,
    read_auxiliary: impl FnOnce(&str, &mut StateSource) -> Option<A>,
) -> Option<PrecisionState<S, A>> {
    let auxiliary = match src.take_scalar(prefix, HAS_AUXILIARY_KEY) {
        Some(Scalar::Bool(true)) => {
            let path = join_path(prefix, WEIGHT_AUX_KEY);
            Some(src.restore_required(prefix, WEIGHT_AUX_KEY, |src| {
                src.with_native_tensors(|src| read_auxiliary(&path, src))
            })?)
        }
        None => None,
        Some(_) => return None,
    };
    let statistics = match src.take_scalar(prefix, STATELESS_KEY) {
        None => Some(read_statistics(prefix, src)?),
        Some(Scalar::Bool(true)) if auxiliary.is_some() => None,
        Some(_) => return None,
    };
    Some(PrecisionState {
        statistics,
        auxiliary,
    })
}
