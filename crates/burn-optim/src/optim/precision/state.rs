use crate::{RecordState, StateSink, StateSource, join_path, optim::state::STORED_STATISTICS_KEY};
use burn_core::tensor::Device;
use burn_pack::Scalar;

const MASTER_KEY: &str = "__precision.master";
// Older records only identify an auxiliary by its leaves. New records also say when
// one was saved, so losing the complete subtree cannot turn a resume into a warm start.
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
            Some(state) => {
                state.state_flatten(prefix, out);
                out.push_scalar(prefix, STORED_STATISTICS_KEY, true.into());
            }
            None => out.push_scalar(prefix, STATELESS_KEY, true.into()),
        }
        if let Some(auxiliary) = &self.auxiliary {
            out.push_scalar(prefix, HAS_AUXILIARY_KEY, true.into());
            out.push_present(&join_path(prefix, MASTER_KEY), auxiliary);
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        let path = join_path(prefix, MASTER_KEY);
        src.with_recorded_dtypes(|src| {
            let expected = match src.take_scalar(prefix, HAS_AUXILIARY_KEY) {
                Some(Scalar::Bool(true)) => true,
                None => false,
                Some(_) => return None,
            };
            let auxiliary = if expected || src.has_record(&path) {
                let value = src.restore_required(prefix, MASTER_KEY, |src| {
                    src.restore_optional(&path, |src| A::state_unflatten(&path, src, device))
                })?;
                src.check_auxiliary(&path);
                Some(value)
            } else {
                None
            };
            let statistics = match src.take_scalar(prefix, STATELESS_KEY) {
                None => Some(S::state_unflatten(prefix, src, device)?),
                Some(Scalar::Bool(true)) if auxiliary.is_some() => None,
                Some(_) => return None,
            };
            Some(Self {
                statistics,
                auxiliary,
            })
        })
    }
}
