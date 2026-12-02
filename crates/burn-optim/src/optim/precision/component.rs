use crate::StateMappable;
use burn_core::tensor::FloatDType;

/// Encodes a reusable component within an optimizer's statistics.
///
/// # Assumptions
///
/// The update device supports the requested dtypes and storage formats.
///
/// # Guarantees
///
/// Encoding preserves the component's bookkeeping and keeps its payload on the update device.
/// Decoding restores the logical shape of every statistic in the requested compute dtype.
pub trait ComponentEncoder<Component> {
    /// Checkpointable, device-mappable representation of this component.
    type Encoded: StateMappable;

    /// Encode a freshly updated component for storage between optimizer steps.
    fn encode(&self, component: Component) -> Self::Encoded;

    /// Recover the component for the next update, decoding its statistics in `compute`.
    fn decode(&self, stored: Self::Encoded, compute: FloatDType) -> Component;
}
