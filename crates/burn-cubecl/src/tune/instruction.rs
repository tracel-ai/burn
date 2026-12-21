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

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubek::std::devices;

    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);

    /// A device offering `bf16` products in its cooperative list and `e4m3` ones only in its
    /// manual list, as CUDA does from sm_89.
    fn fp8_under_mma_only() -> Hardware {
        let bf16 = MmaConfig {
            a_type: BF16,
            b_type: BF16,
            cd_type: PRODUCT_ACCUMULATOR,
            m: 16,
            n: 16,
            k: 16,
        };
        let e4m3 = MmaConfig {
            a_type: E4M3,
            b_type: E4M3,
            cd_type: PRODUCT_ACCUMULATOR,
            m: 16,
            n: 8,
            k: 32,
        };
        devices::offering_mma(devices::offering_cmma(devices::h100(), [bf16]), [e4m3])
    }

    #[test]
    fn the_cooperative_list_names_no_manual_instruction() {
        let hw = fp8_under_mma_only();
        let largest =
            MatrixLists::Cooperative.largest_instruction(&hw, E4M3, E4M3, PRODUCT_ACCUMULATOR);
        assert_eq!(largest, None);
    }

    #[test]
    fn the_cooperative_and_manual_lists_find_a_manual_instruction() {
        let hw = fp8_under_mma_only();
        let largest = MatrixLists::CooperativeAndManual.largest_instruction(
            &hw,
            E4M3,
            E4M3,
            PRODUCT_ACCUMULATOR,
        );
        assert_eq!(largest, Some(CmmaDims { m: 16, n: 8, k: 32 }));
    }

    /// The manual list is read after the cooperative one, so of two tiles as large and as deep,
    /// the manual one is named.
    #[test]
    fn a_tie_between_the_lists_goes_to_the_manual_instruction() {
        let wide = MmaConfig {
            a_type: F16,
            b_type: F16,
            cd_type: PRODUCT_ACCUMULATOR,
            m: 32,
            n: 8,
            k: 16,
        };
        let square = MmaConfig {
            m: 16,
            n: 16,
            ..wide
        };
        let hw = devices::offering_mma(devices::offering_cmma(devices::h100(), [wide]), [square]);
        let largest = MatrixLists::CooperativeAndManual.largest_instruction(
            &hw,
            F16,
            F16,
            PRODUCT_ACCUMULATOR,
        );
        assert_eq!(
            largest,
            Some(CmmaDims {
                m: 16,
                n: 16,
                k: 16
            })
        );
    }
}
