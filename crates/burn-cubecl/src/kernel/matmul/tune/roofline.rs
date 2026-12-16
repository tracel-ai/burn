//! Compute-or-memory roofline ceiling for matrix products.

use crate::tune::{Ceiling, MatrixLists, PRODUCT_ACCUMULATOR};
use cubecl::ir::ElemType;
use cubecl::throughput::{CmmaDims, MemoryAccess, ThroughputKey};
use cubek::std::Hardware;

/// The compute-or-memory roofline ceiling of a matrix product at `elem` on `hw`.
pub fn matmul_ceiling(hw: &Hardware, elem: ElemType) -> Ceiling {
    Ceiling::Either {
        compute: ThroughputKey::compute(
            cmma_instruction(hw, elem, elem),
            elem,
            PRODUCT_ACCUMULATOR,
        ),
        memory: MemoryAccess::Read,
    }
}

fn cmma_instruction(hw: &Hardware, lhs: ElemType, rhs: ElemType) -> Option<CmmaDims> {
    MatrixLists::Cooperative.largest_instruction(hw, lhs, rhs, PRODUCT_ACCUMULATOR)
}
