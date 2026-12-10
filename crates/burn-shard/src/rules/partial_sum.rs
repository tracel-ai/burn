use burn_std::DType;

/// Whether each member can hold its partial sum in `dtype`. A member stores it before the
/// reduction, so in FP16 or BF16 it can overflow or round away what the whole sum keeps.
pub fn can_hold_partial_sum(dtype: DType) -> bool {
    !matches!(dtype, DType::F16 | DType::BF16)
}
