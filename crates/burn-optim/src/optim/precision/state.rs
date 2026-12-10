use crate::{
    Optimizer, OptimizerStateStorage, RecordState, StateSink, StateSource, WeightStorage,
    join_path, optim::state::STORED_STATISTICS_KEY,
};
use burn_core::tensor::Device;
use burn_pack::Scalar;

const WEIGHT_AUX_KEY: &str = "__precision.weight_aux";
// Older records only identify an auxiliary by its leaves. New records also say when
// one was saved, so losing the complete subtree cannot turn a resume into a warm start.
const HAS_AUXILIARY_KEY: &str = "__precision.has-auxiliary";
const STATELESS_KEY: &str = "__precision.stateless";

#[derive(Clone)]
pub(super) struct PrecisionState<
    O: Optimizer,
    S: OptimizerStateStorage<O>,
    W: WeightStorage,
    const D: usize,
> {
    pub statistics: Option<S::Stored<D>>,
    pub auxiliary: Option<W::Auxiliary<D>>,
}

impl<O: Optimizer, S: OptimizerStateStorage<O>, W: WeightStorage, const D: usize> RecordState
    for PrecisionState<O, S, W, D>
{
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        match &self.statistics {
            Some(state) => {
                state.state_flatten(prefix, out);
                if !S::PRESERVES_NATIVE_STATE {
                    out.push_scalar(prefix, STORED_STATISTICS_KEY, true.into());
                }
            }
            None => out.push_scalar(prefix, STATELESS_KEY, true.into()),
        }
        if let Some(auxiliary) = &self.auxiliary {
            out.push_scalar(prefix, HAS_AUXILIARY_KEY, true.into());
            out.push_present(&join_path(prefix, WEIGHT_AUX_KEY), auxiliary);
        }
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        let (statistics, auxiliary) = read_precision_state(
            prefix,
            src,
            S::PRESERVES_NATIVE_STATE,
            |path, src| S::Stored::<D>::state_unflatten(path, src, device),
            |path, src| W::Auxiliary::<D>::state_unflatten(path, src, device),
        )?;
        Some(Self {
            statistics,
            auxiliary,
        })
    }

    fn state_validate(prefix: &str, src: &mut StateSource) -> Option<()> {
        read_precision_state(
            prefix,
            src,
            S::PRESERVES_NATIVE_STATE,
            S::Stored::<D>::state_validate,
            W::Auxiliary::<D>::state_validate,
        )
        .map(|_| ())
    }
}

fn read_precision_state<S, A>(
    prefix: &str,
    src: &mut StateSource,
    preserves_native_state: bool,
    read_statistics: impl FnOnce(&str, &mut StateSource) -> Option<S>,
    read_auxiliary: impl FnOnce(&str, &mut StateSource) -> Option<A>,
) -> Option<(Option<S>, Option<A>)> {
    src.with_recorded_dtypes(prefix, preserves_native_state, |src| {
        let expected = match src.take_scalar(prefix, HAS_AUXILIARY_KEY) {
            Some(Scalar::Bool(true)) => true,
            None => false,
            Some(_) => return None,
        };
        let mut path = join_path(prefix, WEIGHT_AUX_KEY);
        if !src.has_record(&path) {
            let legacy = join_path(prefix, "__precision.master");
            if src.has_record(&legacy) {
                path = legacy;
            }
        }
        let auxiliary = if expected || src.has_record(&path) {
            Some(src.restore_required("", &path, |src| {
                src.restore_optional(&path, |src| read_auxiliary(&path, src))
            })?)
        } else {
            None
        };
        let statistics = match src.take_scalar(prefix, STATELESS_KEY) {
            None => Some(read_statistics(prefix, src)?),
            Some(Scalar::Bool(true)) if auxiliary.is_some() => None,
            Some(_) => return None,
        };
        Some((statistics, auxiliary))
    })
}
