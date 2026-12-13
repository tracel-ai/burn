//! The matrix instruction a product is priced at: the largest one a device offers for its
//! operands, read from the instruction lists the price names.

use cubecl::ir::{ElemType, FloatKind};
use cubecl::throughput::CmmaDims;
use cubek::std::{Hardware, Instructions, manual_mma};

/// The accumulator a float product is priced in.
pub const PRODUCT_ACCUMULATOR: ElemType = ElemType::Float(FloatKind::F32);

/// Which of a device's matrix-instruction lists a price reads, in the order it reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixLists {
    /// The cooperative matrix list (`features.matmul.cmma`) alone: what the matmul roofline
    /// names.
    Cooperative,
    /// The cooperative matrix list, then the instructions a plane issues by hand
    /// ([`manual_mma`]): what the predictor and the convolution autotune name.
    CooperativeAndManual,
}

impl MatrixLists {
    /// The largest instruction these lists hold on `hw` multiplying `lhs` by `rhs` into `acc`,
    /// by area and then by depth, a tie going to the one read last; `None` where they hold none.
    pub fn largest_instruction(
        self,
        hw: &Hardware,
        lhs: ElemType,
        rhs: ElemType,
        acc: ElemType,
    ) -> Option<CmmaDims> {
        let manual = match self {
            Self::Cooperative => None,
            Self::CooperativeAndManual => Some(manual_mma(hw)),
        };
        hw.properties
            .features
            .matmul
            .cmma
            .iter()
            .copied()
            .chain(manual.into_iter().flatten())
            .for_triple(lhs, rhs, acc)
            .largest()
            .map(|instruction| CmmaDims {
                m: instruction.m as usize,
                n: instruction.n as usize,
                k: instruction.k as usize,
            })
    }
}
