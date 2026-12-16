//! Forward attention execution facade over `cubek::attention::Attention`.

use crate::tune::GroupPriority;
use cubecl::Device;
use cubecl::client::Client;
use cubek::attention::{Attention, AttentionScoring, AttentionTensors, Strategy};

/// Group priorities for forward attention races.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionAutotuneGroups {
    /// Priority for many-query (prefill) calls.
    pub prefill: GroupPriority,
    /// Priority for single-query (decode) calls.
    pub decode: GroupPriority,
}

impl Default for AttentionAutotuneGroups {
    fn default() -> Self {
        Self {
            prefill: GroupPriority::DEFAULT,
            decode: GroupPriority::DEFAULT,
        }
    }
}

/// Runs forward attention through `cubek::attention::Attention`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionAutotune {
    #[allow(dead_code)]
    groups: AttentionAutotuneGroups,
}

impl AttentionAutotune {
    /// Configures forward attention execution with `groups`.
    pub fn new(groups: AttentionAutotuneGroups) -> Self {
        Self { groups }
    }

    /// Writes the attention of `tensors` with `scoring` on `client`.
    pub fn execute(
        &self,
        client: &Client,
        _device: &Device,
        tensors: AttentionTensors,
        scoring: AttentionScoring,
    ) {
        Attention::new(Strategy::Heuristic)
            .execute(client, tensors, scoring)
            .unwrap_or_else(|why| panic!("cubek attention failed: {why:?}"));
    }
}
