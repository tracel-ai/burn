use crate::{RecordState, StateSink, StateSource, join_path};
use burn_core::tensor::Device;

const WEIGHT_AUX_KEY: &str = "__precision.weight_aux";

#[derive(Clone)]
pub(super) struct PrecisionState<S, A> {
    pub statistics: Option<S>,
    pub auxiliary: Option<A>,
}

impl<S: RecordState, A: RecordState> RecordState for PrecisionState<S, A> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        if let Some(state) = &self.statistics {
            state.state_flatten(prefix, out);
        }
        if let Some(auxiliary) = &self.auxiliary {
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
    let path = join_path(prefix, WEIGHT_AUX_KEY);
    let auxiliary = if src.has_record(&path) {
        Some(src.with_native_tensors(|src| read_auxiliary(&path, src))?)
    } else {
        None
    };
    let statistics = if src.has_optimizer_statistics(prefix) {
        Some(read_statistics(prefix, src)?)
    } else {
        None
    };
    Some(PrecisionState {
        statistics,
        auxiliary,
    })
}
