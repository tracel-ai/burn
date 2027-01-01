//! The rooflines a round of the few-rows, many-rows and block-scaled autotunes may stop at: what
//! a product costs, against the ceiling each autotune's routines are bound by.

use super::base::MatmulTuneCall;
use crate::tune::{Arithmetic, Ceiling, MatrixLists, PRODUCT_ACCUMULATOR, Roofline, probes_peaks};
use cubecl::client::Client;
use cubecl::ir::{ElemType, FloatKind};
use cubecl::std::throughput::faster_peak_key;
use cubecl::throughput::{
    CmmaDims, ComputeCmmaConfig, MemoryAccess, ThroughputKey, ThroughputMode,
};
use cubecl::tune::Work;
use cubek::matmul::definition::{MatmulCost, MatmulGlobalElems, MatmulInputBytes};
use cubek::matmul::kernels::{MatmulKey, MatmulReading, MatmulRoutineProblem};
use cubek::std::matmul_dimensions::{K, M, N};
use cubek::std::{Hardware, block_scaled_for};

/// What a product costs, for the roofline a round may stop at: the contraction's operations and the
/// bytes of the three operands, read from the call's actual logical extents rather than the
/// bucketed tuning key. A packed input counts its packed bytes, what a kernel streaming it at its
/// stored width reads, so the floor every candidate is measured against is the same. The inputs'
/// elements are the ones the product contracts in ([`contraction_elements`]) on the problem `key`
/// states on the call's device, and the key's own where it states none.
fn work(key: &MatmulKey, call: &MatmulTuneCall) -> Work {
    let lhs_shape = call
        .lhs
        .logical_meta([M, K])
        .logical_shape()
        .expect("a tensor's tiling describes its own rank");
    let rhs_shape = call
        .rhs
        .logical_meta([K, N])
        .logical_shape()
        .expect("a tensor's tiling describes its own rank");
    let lhs_rank = lhs_shape.rank();
    let rhs_rank = rhs_shape.rank();
    let m = lhs_shape[lhs_rank - 2];
    let k = lhs_shape[lhs_rank - 1];
    let n = rhs_shape[rhs_rank - 1];
    let batch_rank = lhs_rank.max(rhs_rank) - 2;
    let batches: usize = (0..batch_rank)
        .map(|i| {
            let l_idx = i.checked_sub(batch_rank - (lhs_rank - 2));
            let r_idx = i.checked_sub(batch_rank - (rhs_rank - 2));
            let l = l_idx.map_or(1, |idx| lhs_shape[idx]);
            let r = r_idx.map_or(1, |idx| rhs_shape[idx]);
            if l == 0 || r == 0 { 0 } else { l.max(r) }
        })
        .product();
    let (lhs, rhs) = key
        .to_problem(&call.hw)
        .map_or((key.elements.lhs, key.elements.rhs), |problem| {
            contraction_elements(&problem)
        });
    MatmulCost {
        batches,
        m,
        n,
        k,
        elems: MatmulGlobalElems {
            lhs,
            rhs,
            out: call.out,
        },
        inputs: MatmulInputBytes::Stored {
            lhs_bytes: call.lhs.bytes(),
            rhs_bytes: call.rhs.bytes(),
        },
    }
    .work()
}

/// The few-rows autotune's roofline: the bus, read. A routine that does not stage streams its rhs
/// past a handful of lhs rows and writes a fraction of what it reads, so its ceiling is the read
/// bandwidth at the product's footprint.
pub fn few_rows(key: &MatmulKey, call: &MatmulTuneCall) -> Roofline {
    Roofline {
        client: call.client.clone(),
        ceiling: Ceiling::Memory(MemoryAccess::Read),
        work: work(key, call),
    }
}

/// The many-rows autotune's roofline: both walls, and the key picks. Past the few-rows line the rhs
/// is reused across the rows, so the arithmetic starts to bind, but not on every key a prompt
/// makes: a product's flops per byte is roughly its rows, and the device's own balance sits
/// among them. So the autotune names the largest cooperative matrix instruction the device offers
/// at the key's contraction element accumulating in `f32`, plain arithmetic where it offers none,
/// and the read bus, and argues the stop from whichever is higher for the key
/// ([`Ceiling::Either`]). Two inputs of 8-bit integers may also contract in packed dot products,
/// whose rate is the arithmetic's where the device measured it the higher.
pub fn many_rows(key: &MatmulKey, call: &MatmulTuneCall) -> Roofline {
    Roofline {
        client: call.client.clone(),
        ceiling: many_rows_measured_ceiling(&call.client, &call.hw, key),
        work: work(key, call),
    }
}

/// The block-scaled autotune's roofline: both walls, naming the matching block-scaled tensor-core
/// instruction against the read bus so the round stops at whichever wall is higher for the key
/// ([`Ceiling::Either`]) and reads cold when the operands fit the last-level cache.
pub fn block_scaled(key: &MatmulKey, call: &MatmulTuneCall) -> Roofline {
    Roofline {
        client: call.client.clone(),
        ceiling: block_scaled_ceiling(&call.hw, key),
        work: work(key, call),
    }
}

/// The element `problem` is priced at on `hw`'s throughput probes.
///
/// Only `features.matmul.cmma` is consulted. The matrix throughput probe resolves an instruction
/// from the cooperative matrix list, then manual `mma`, then block-scaled `mma`, so a device
/// advertising an 8-bit matrix instruction only under manual `mma` (CUDA from sm_89) is priced at
/// `problem.elements.out` although its probe would measure that `mma`.
///
/// # Guarantees
///
/// - Returns the lhs contraction element when `hw`'s cooperative matrix list advertises both the
///   contraction operand pair and the homogeneous probe instruction for its lhs accumulating in
///   `f32`.
/// - Returns `problem.elements.out` otherwise.
pub fn problem_pricing_element(hw: &Hardware, problem: &MatmulRoutineProblem) -> ElemType {
    let (lhs, rhs) = contraction_elements(problem);
    let supported = cmma_instruction(hw, lhs, rhs).is_some()
        && (lhs == rhs || cmma_instruction(hw, lhs, lhs).is_some());
    match supported {
        true => lhs,
        false => problem.elements.out,
    }
}

/// The arithmetic peaks a block-scaled routine computing `problem` is timed at on `hw`.
///
/// # Guarantees
///
/// - When both operands are packed with scale blocks along `K` and `hw` offers a matching
///   block-scaled matrix instruction, returns `matrix: Some(key)` for the largest such
///   instruction using its canonical input type accumulating in `f32`, paired with plain `f32`
///   vector arithmetic for `problem.elements.out`.
/// - Falls back to [`Arithmetic::product`] at [`problem_pricing_element`] when either operand is
///   not packed along `K` or `hw` offers no matching block-scaled instruction.
pub fn block_scaled_arithmetic(hw: &Hardware, problem: &MatmulRoutineProblem) -> Arithmetic {
    match block_scaled_compute_key(hw, problem) {
        Some(matrix) => Arithmetic {
            vector: ThroughputKey::compute(None, problem.elements.out, PRODUCT_ACCUMULATOR),
            matrix: Some(matrix),
            packed_dot: None,
        },
        None => Arithmetic::product(hw, problem_pricing_element(hw, problem)),
    }
}

/// The compute-or-memory roofline ceiling of a matrix product at `elem` on `hw`.
///
/// # Guarantees
///
/// Pairs `MemoryAccess::Read` with the largest cooperative matrix instruction `hw` advertises for
/// `(elem, elem, f32)`, or plain `f32` arithmetic (`ThroughputKey::compute(None, elem, f32)`) when
/// `hw` advertises none.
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

/// The ceiling of `key` in the many-rows autotune on `hw`: [`matmul_ceiling`] at the contraction
/// element [`pricing_element`] chooses for `key`.
fn many_rows_ceiling(hw: &Hardware, key: &MatmulKey) -> Ceiling {
    matmul_ceiling(hw, pricing_element(hw, key))
}

/// [`many_rows_ceiling`] of `key` on `client`'s device, `hw`, its arithmetic in packed dot products
/// where `key` contracts in them ([`packed_dot_key`]) and the device runs them faster. A device
/// whose peaks are not probed (a CPU runtime) keeps the plain arithmetic.
fn many_rows_measured_ceiling(client: &Client, hw: &Hardware, key: &MatmulKey) -> Ceiling {
    match (many_rows_ceiling(hw, key), packed_dot_key(hw, key)) {
        (Ceiling::Either { compute, memory }, Some(packed_dot)) if probes_peaks(client) => {
            Ceiling::Either {
                compute: faster_peak_key(client, compute, packed_dot),
                memory,
            }
        }
        (ceiling, _) => ceiling,
    }
}

/// The packed dot products a routine contracts the inputs of `key` in as they are stored, where
/// both hold 8-bit integers.
pub(super) fn packed_dot_key(hw: &Hardware, key: &MatmulKey) -> Option<ThroughputKey> {
    let problem = key.to_problem(hw)?;
    let integers = [problem.inputs.lhs, problem.inputs.rhs]
        .iter()
        .all(|input| {
            input
                .packing()
                .is_some_and(|packing| packing.holds_8_bit_integers())
        });
    integers.then_some(ThroughputKey {
        mode: ThroughputMode::ComputePackedDot,
    })
}

/// The ceiling of `key` in the block-scaled autotune on `hw`: [`Ceiling::Either`] pairing the
/// matching block-scaled matrix instruction with [`MemoryAccess::Read`], falling back to
/// [`many_rows_ceiling`] when `key` states no packed problem or `hw` offers no matching
/// block-scaled instruction.
fn block_scaled_ceiling(hw: &Hardware, key: &MatmulKey) -> Ceiling {
    match key
        .to_problem(hw)
        .and_then(|problem| block_scaled_compute_key(hw, &problem))
    {
        Some(compute) => Ceiling::Either {
            compute,
            memory: MemoryAccess::Read,
        },
        None => many_rows_ceiling(hw, key),
    }
}

/// The matrix throughput key of the largest block-scaled instruction `hw` offers for both packed
/// operands of `problem` along `K`, or `None` when either operand is not packed along `K` or `hw`
/// offers no matching block-scaled instruction.
fn block_scaled_compute_key(
    hw: &Hardware,
    problem: &MatmulRoutineProblem,
) -> Option<ThroughputKey> {
    let lhs = problem.inputs.lhs.packing()?;
    let rhs = problem.inputs.rhs.packing()?;
    let lhs_block = lhs.operand.scale(K)?;
    let rhs_block = rhs.operand.scale(K)?;
    let instruction = block_scaled_for(hw, (&lhs.scheme, lhs_block), (&rhs.scheme, rhs_block))
        .find(|instruction| instruction.shape.a_type == instruction.shape.b_type)?;
    let dims = CmmaDims::from(&instruction.shape);
    let input = ComputeCmmaConfig::canonical_input(instruction.shape.a_type);
    Some(ThroughputKey::compute(
        Some(dims),
        input,
        PRODUCT_ACCUMULATOR,
    ))
}

/// A rounded product can use TF32 matrix instructions while its register candidates still
/// compute in F32. Keep the two rates separate when ranking the candidates.
pub(super) fn float_arithmetic(hw: &Hardware, key: &MatmulKey) -> Arithmetic {
    let arithmetic = Arithmetic::product(hw, key.elements.out);
    match key.reading == MatmulReading::RoundedTf32 && key.index.is_none() {
        true => arithmetic.rounded_to_tf32(hw),
        false => arithmetic,
    }
}

/// Price a rounded product at the cooperative TF32 rate only when the device offers it.
fn pricing_element(hw: &Hardware, key: &MatmulKey) -> ElemType {
    if !key.is_packed() {
        let tf32 = ElemType::Float(FloatKind::TF32);
        if key.reading == MatmulReading::RoundedTf32
            && key.index.is_none()
            && cmma_instruction(hw, tf32, tf32).is_some()
        {
            return tf32;
        }
        return key.elements.out;
    }
    match key.to_problem(hw) {
        Some(problem) => problem_pricing_element(hw, &problem),
        None => key.elements.out,
    }
}

/// The operand elements `problem` contracts in: where one input is packed, both operands decode
/// into the unpacked input's element; where both are packed, they contract in the output element;
/// where neither is packed, each stays at its own element.
fn contraction_elements(problem: &MatmulRoutineProblem) -> (ElemType, ElemType) {
    match (problem.inputs.lhs.packing(), problem.inputs.rhs.packing()) {
        (None, Some(_)) => (problem.elements.lhs, problem.elements.lhs),
        (Some(_), None) => (problem.elements.rhs, problem.elements.rhs),
        (Some(_), Some(_)) => (problem.elements.out, problem.elements.out),
        (None, None) => (problem.elements.lhs, problem.elements.rhs),
    }
}

/// The largest cooperative matrix tile `hw` advertises for `(lhs, rhs, f32)`, or `None` when none
/// matches.
fn cmma_instruction(hw: &Hardware, lhs: ElemType, rhs: ElemType) -> Option<CmmaDims> {
    MatrixLists::Cooperative.largest_instruction(hw, lhs, rhs, PRODUCT_ACCUMULATOR)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::features::MmaConfig;
    use cubecl::quant::scheme::{
        BlockExtent, BlockScale, BlockSize, QuantScheme, QuantStore, QuantValue, ScaleDtype,
    };
    use cubek::matmul::kernels::{
        MatmulBatching, OperandKey, OperandKind, OperandLayout, TileStrips,
    };
    use cubek::std::devices;
    use cubek::std::layout::tile_order::{TileWords, nvfp4_row_scheme, nvfp4_scheme};
    use cubek::std::matmul_dimensions::{K, N};

    const BF16: ElemType = ElemType::Float(FloatKind::BF16);
    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const E2M1X2: ElemType = ElemType::Float(FloatKind::E2M1x2);
    const E4M3: ElemType = ElemType::Float(FloatKind::E4M3);
    const E5M2: ElemType = ElemType::Float(FloatKind::E5M2);

    fn mma_config(a_type: ElemType, b_type: ElemType, cd_type: ElemType, k: u32) -> MmaConfig {
        MmaConfig {
            a_type,
            b_type,
            cd_type,
            m: 16,
            n: 16,
            k,
        }
    }

    fn rdna4_like() -> Hardware {
        devices::offering_cmma(
            devices::strix_halo(),
            [
                mma_config(BF16, BF16, PRODUCT_ACCUMULATOR, 16),
                mma_config(E4M3, E4M3, PRODUCT_ACCUMULATOR, 16),
                mma_config(E4M3, E4M3, PRODUCT_ACCUMULATOR, 32),
                mma_config(E5M2, E5M2, PRODUCT_ACCUMULATOR, 32),
                mma_config(E4M3, E5M2, PRODUCT_ACCUMULATOR, 32),
            ],
        )
    }

    fn mma_only_fp8() -> Hardware {
        let with_bf16 = devices::offering_cmma(
            devices::h100(),
            [mma_config(BF16, BF16, PRODUCT_ACCUMULATOR, 16)],
        );
        devices::offering_mma(
            with_bf16,
            [MmaConfig {
                a_type: E4M3,
                b_type: E4M3,
                cd_type: PRODUCT_ACCUMULATOR,
                m: 16,
                n: 8,
                k: 32,
            }],
        )
    }

    fn per_col_f32() -> BlockSize {
        BlockSize {
            extents: [
                BlockExtent::VALUE,
                BlockExtent::WholeAxis,
                BlockExtent::VALUE,
                BlockExtent::VALUE,
                BlockExtent::VALUE,
            ],
            rest: BlockExtent::VALUE,
        }
    }

    fn fp8_per_col(value: QuantValue) -> QuantScheme {
        QuantScheme::default()
            .with_value(value)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_block(per_col_f32(), ScaleDtype::F32)])
    }

    fn mxfp4_rhs_scheme() -> QuantScheme {
        QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([
                BlockScale::per_block([32, 1], ScaleDtype::UE8M0),
                BlockScale::per_block(per_col_f32(), ScaleDtype::F32),
            ])
    }

    fn mxfp4_lhs_scheme() -> QuantScheme {
        QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(0))
            .with_levels([
                BlockScale::per_block([1, 32], ScaleDtype::UE8M0),
                BlockScale::per_tensor(ScaleDtype::F32),
            ])
    }

    fn quantized_operand(scheme: QuantScheme) -> OperandKey {
        OperandKey {
            kind: OperandKind::Quantized(scheme),
            ..OperandKey::float(Some(K), MatmulBatching::Shared)
        }
    }

    fn packed_rhs_operand(scheme: QuantScheme) -> OperandKey {
        OperandKey {
            layout: OperandLayout::Tiles(
                K,
                (128, 16),
                TileWords::RowByRow,
                TileStrips::Staggered {
                    transaction_bits: 1024,
                },
            ),
            ..quantized_operand(scheme)
        }
    }

    fn matmul_key(lhs: OperandKey, rhs: OperandKey) -> MatmulKey {
        MatmulKey::dense(BF16, 2048, 34816, 5120, 1, lhs, rhs)
    }

    fn fp8_lhs_packed_rhs_key(lhs_scheme: QuantScheme) -> MatmulKey {
        matmul_key(
            OperandKey {
                layout: OperandLayout::Tiles(
                    K,
                    (16, 32),
                    TileWords::RowByRow,
                    TileStrips::BackToBack,
                ),
                ..quantized_operand(lhs_scheme)
            },
            packed_rhs_operand(mxfp4_rhs_scheme()),
        )
    }

    #[test]
    fn rounded_products_use_a_tf32_matrix_rate_and_an_f32_vector_rate() {
        let f32 = ElemType::Float(FloatKind::F32);
        let tf32 = ElemType::Float(FloatKind::TF32);
        let hw = devices::offering_cmma(devices::h100(), [mma_config(tf32, tf32, f32, 8)]);
        let mut key = MatmulKey::dense(
            f32,
            256,
            128,
            128,
            32,
            OperandKey::float(Some(K), MatmulBatching::new(&[32])),
            OperandKey::float(Some(N), MatmulBatching::new(&[32])),
        );
        assert_eq!(pricing_element(&hw, &key), f32);
        key.reading = MatmulReading::RoundedTf32;
        assert_eq!(pricing_element(&hw, &key), tf32);
        assert_eq!(pricing_element(&devices::cpu_12(), &key), f32);
        let rates = float_arithmetic(&hw, &key);
        assert_eq!(rates.vector, ThroughputKey::compute(None, f32, f32));
        assert_eq!(
            rates.matrix,
            Some(ThroughputKey::compute(
                Some(CmmaDims { m: 16, n: 16, k: 8 }),
                tf32,
                f32,
            ))
        );
    }

    #[test]
    fn fp8_lhs_against_packed_rhs_selects_largest_e4m3_cmma_ceiling() {
        let hw = rdna4_like();
        let key = fp8_lhs_packed_rhs_key(QuantScheme::fp8_per_row());
        let problem = key.to_problem(&hw).expect("valid packed problem");
        assert!(problem.inputs.lhs.packing().is_none());
        assert!(problem.inputs.rhs.packing().is_some());
        assert_eq!(pricing_element(&hw, &key), E4M3);
        let Ceiling::Either { compute, memory } = many_rows_ceiling(&hw, &key) else {
            panic!("many-rows ceiling should pair compute and memory");
        };
        assert_eq!(
            compute,
            ThroughputKey::compute(
                Some(CmmaDims {
                    m: 16,
                    n: 16,
                    k: 32
                }),
                E4M3,
                PRODUCT_ACCUMULATOR
            )
        );
        assert_eq!(memory, MemoryAccess::Read);
    }

    /// A key of an lhs and a rhs of `value`s along `K` in words, under a scale every 32 of them.
    fn along_k_key(lhs: QuantValue, rhs: QuantValue) -> MatmulKey {
        let scheme = |value, block, axis| {
            QuantScheme::new(value, QuantStore::PackedU32(axis))
                .with_levels([BlockScale::per_block(block, ScaleDtype::F16)])
        };
        matmul_key(
            quantized_operand(scheme(lhs, [1, 32], 0)),
            quantized_operand(scheme(rhs, [32, 1], 1)),
        )
    }

    #[test]
    fn only_two_8_bit_integer_inputs_contract_in_packed_dots() {
        let hw = devices::bare_h100();
        let integers = along_k_key(QuantValue::Q8S, QuantValue::Q8S);
        assert_eq!(
            packed_dot_key(&hw, &integers),
            Some(ThroughputKey {
                mode: ThroughputMode::ComputePackedDot,
            })
        );
        let float_lhs = MatmulKey {
            lhs: OperandKey::float(Some(K), MatmulBatching::Shared),
            ..integers
        };
        let four_bits = along_k_key(QuantValue::Q8S, QuantValue::Q4S);
        for key in [float_lhs, four_bits] {
            assert_eq!(packed_dot_key(&hw, &key), None);
        }
    }

    #[test]
    fn packed_lhs_against_fp8_rhs_prices_at_e5m2_when_cmma_supports_it() {
        let hw = rdna4_like();
        let key = matmul_key(
            quantized_operand(mxfp4_lhs_scheme()),
            quantized_operand(fp8_per_col(QuantValue::E5M2)),
        );
        let problem = key.to_problem(&hw).expect("valid packed lhs problem");
        assert!(problem.inputs.lhs.packing().is_some());
        assert!(problem.inputs.rhs.packing().is_none());
        assert_eq!(pricing_element(&hw, &key), E5M2);
    }

    #[test]
    fn both_fp8_scales_along_prices_at_e4m3_when_cmma_supports_it() {
        let hw = rdna4_like();
        let key = matmul_key(
            quantized_operand(QuantScheme::fp8_per_row()),
            quantized_operand(fp8_per_col(QuantValue::E4M3)),
        );
        let problem = key.to_problem(&hw).expect("valid fp8x8 problem");
        assert!(problem.inputs.lhs.packing().is_none());
        assert!(problem.inputs.rhs.packing().is_none());
        assert_eq!(pricing_element(&hw, &key), E4M3);
    }

    #[test]
    fn mixed_e4m3_and_e5m2_prices_at_e4m3_when_mixed_and_probe_cmma_exist() {
        let hw = rdna4_like();
        let key = matmul_key(
            quantized_operand(QuantScheme::fp8_per_row()),
            quantized_operand(fp8_per_col(QuantValue::E5M2)),
        );
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(pricing_element(&hw, &key), E4M3);
    }

    #[test]
    fn mixed_e4m3_and_e5m2_falls_back_without_probeable_cmma() {
        let hw = devices::offering_cmma(
            devices::strix_halo(),
            [mma_config(E4M3, E5M2, PRODUCT_ACCUMULATOR, 32)],
        );
        let key = matmul_key(
            quantized_operand(QuantScheme::fp8_per_row()),
            quantized_operand(fp8_per_col(QuantValue::E5M2)),
        );
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(pricing_element(&hw, &key), BF16);
    }

    #[test]
    fn mixed_fp8_and_float_falls_back_to_key_elem() {
        let hw = rdna4_like();
        let key = matmul_key(
            quantized_operand(QuantScheme::fp8_per_row()),
            OperandKey::float(Some(N), MatmulBatching::Shared),
        );
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(pricing_element(&hw, &key), BF16);
    }

    #[test]
    fn fp8_lhs_falls_back_to_key_elem_when_fp8_is_mma_only() {
        let hw = mma_only_fp8();
        let key = fp8_lhs_packed_rhs_key(QuantScheme::fp8_per_row());
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(pricing_element(&hw, &key), BF16);
        let Ceiling::Either { compute, .. } = many_rows_ceiling(&hw, &key) else {
            panic!("many-rows ceiling should pair compute and memory");
        };
        assert_eq!(
            compute,
            ThroughputKey::compute(
                Some(CmmaDims {
                    m: 16,
                    n: 16,
                    k: 16
                }),
                BF16,
                PRODUCT_ACCUMULATOR
            )
        );
    }

    #[test]
    fn fp8_cmma_accumulating_outside_f32_is_ignored() {
        let hw = devices::offering_cmma(devices::strix_halo(), [mma_config(E4M3, E4M3, F16, 32)]);
        let key = fp8_lhs_packed_rhs_key(QuantScheme::fp8_per_row());
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(pricing_element(&hw, &key), BF16);
    }

    #[test]
    fn fp8_lhs_falls_back_to_key_elem_without_cmma() {
        let hw = devices::wgpu_no_subgroups();
        let key = fp8_lhs_packed_rhs_key(QuantScheme::fp8_per_row());
        assert!(key.to_problem(&hw).is_some());
        assert_eq!(pricing_element(&hw, &key), BF16);
    }

    #[test]
    fn float_key_prices_at_key_elem() {
        let hw = rdna4_like();
        let key = matmul_key(
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey::float(Some(N), MatmulBatching::Shared),
        );
        assert!(!key.is_packed());
        assert_eq!(pricing_element(&hw, &key), BF16);
    }

    #[test]
    fn both_block_packed_contracts_in_output_elem() {
        let hw = rdna4_like();
        let key = matmul_key(
            quantized_operand(mxfp4_lhs_scheme()),
            packed_rhs_operand(mxfp4_rhs_scheme()),
        );
        let problem = key.to_problem(&hw).expect("valid both-packed problem");
        assert!(problem.inputs.lhs.packing().is_some());
        assert!(problem.inputs.rhs.packing().is_some());
        assert_eq!(contraction_elements(&problem), (BF16, BF16));
        assert_eq!(pricing_element(&hw, &key), BF16);
    }

    fn nvfp4_pair_key() -> MatmulKey {
        matmul_key(
            quantized_operand(nvfp4_row_scheme()),
            quantized_operand(nvfp4_scheme()),
        )
    }

    fn blackwell_nvfp4() -> Hardware {
        devices::offering_nvfp4(devices::offering_cmma(
            devices::rtx_pro_6000(),
            [mma_config(BF16, BF16, PRODUCT_ACCUMULATOR, 16)],
        ))
    }

    fn h100_bf16() -> Hardware {
        devices::offering_cmma(
            devices::h100(),
            [mma_config(BF16, BF16, PRODUCT_ACCUMULATOR, 16)],
        )
    }

    #[test]
    fn matmul_ceiling_falls_back_to_plain_f32_without_cmma() {
        let hw = devices::wgpu_no_subgroups();
        let Ceiling::Either { compute, memory } = matmul_ceiling(&hw, BF16) else {
            panic!("matmul ceiling should pair compute and memory");
        };
        assert_eq!(
            compute,
            ThroughputKey::compute(None, BF16, ElemType::Float(FloatKind::F32))
        );
        assert_eq!(memory, MemoryAccess::Read);
    }

    #[test]
    fn block_scaled_arithmetic_uses_scaled_mma_on_blackwell_nvfp4() {
        let hw = blackwell_nvfp4();
        let key = nvfp4_pair_key();
        let problem = key.to_problem(&hw).expect("valid nvfp4 problem");
        let arithmetic = block_scaled_arithmetic(&hw, &problem);
        assert_eq!(
            arithmetic.matrix,
            Some(ThroughputKey::compute(
                Some(CmmaDims { m: 16, n: 8, k: 64 }),
                E2M1X2,
                PRODUCT_ACCUMULATOR,
            ))
        );
        assert_eq!(
            arithmetic.vector,
            ThroughputKey::compute(None, BF16, PRODUCT_ACCUMULATOR)
        );
    }

    #[test]
    fn block_scaled_ceiling_pairs_scaled_mma_with_read_on_blackwell_nvfp4() {
        let hw = blackwell_nvfp4();
        let key = nvfp4_pair_key();
        let Ceiling::Either { compute, memory } = block_scaled_ceiling(&hw, &key) else {
            panic!("block-scaled ceiling should pair compute and memory");
        };
        assert_eq!(
            compute,
            ThroughputKey::compute(
                Some(CmmaDims { m: 16, n: 8, k: 64 }),
                E2M1X2,
                PRODUCT_ACCUMULATOR,
            )
        );
        assert_eq!(memory, MemoryAccess::Read);
    }

    #[test]
    fn block_scaled_arithmetic_falls_back_on_h100_without_scaled_mma() {
        let hw = h100_bf16();
        let key = nvfp4_pair_key();
        let problem = key.to_problem(&hw).expect("valid nvfp4 problem");
        assert_eq!(
            block_scaled_arithmetic(&hw, &problem),
            Arithmetic::product(&hw, BF16)
        );
    }

    #[test]
    fn block_scaled_ceiling_falls_back_to_many_rows_on_h100_without_scaled_mma() {
        let hw = h100_bf16();
        let key = nvfp4_pair_key();
        let Ceiling::Either { compute, memory } = block_scaled_ceiling(&hw, &key) else {
            panic!("block-scaled fallback ceiling should pair compute and memory");
        };
        assert_eq!(
            compute,
            ThroughputKey::compute(
                Some(CmmaDims {
                    m: 16,
                    n: 16,
                    k: 16,
                }),
                BF16,
                PRODUCT_ACCUMULATOR,
            )
        );
        assert_eq!(memory, MemoryAccess::Read);
    }

    #[test]
    fn block_scaled_arithmetic_falls_back_to_plain_without_subgroups() {
        let hw = devices::wgpu_no_subgroups();
        let key = nvfp4_pair_key();
        let problem = key.to_problem(&hw).expect("valid nvfp4 problem");
        let arithmetic = block_scaled_arithmetic(&hw, &problem);
        assert_eq!(arithmetic, Arithmetic::product(&hw, BF16));
        assert_eq!(arithmetic.matrix, None);
    }

    #[test]
    fn block_scaled_ceiling_falls_back_to_plain_without_subgroups() {
        let hw = devices::wgpu_no_subgroups();
        let key = nvfp4_pair_key();
        let Ceiling::Either { compute, memory } = block_scaled_ceiling(&hw, &key) else {
            panic!("block-scaled fallback ceiling should pair compute and memory");
        };
        assert_eq!(
            compute,
            ThroughputKey::compute(None, BF16, PRODUCT_ACCUMULATOR)
        );
        assert_eq!(memory, MemoryAccess::Read);
    }

    #[test]
    fn block_scaled_arithmetic_falls_back_when_one_operand_is_float() {
        let hw = blackwell_nvfp4();
        let key = matmul_key(
            OperandKey::float(Some(K), MatmulBatching::Shared),
            quantized_operand(nvfp4_scheme()),
        );
        let problem = key.to_problem(&hw).expect("valid mixed problem");
        assert_eq!(block_scaled_compute_key(&hw, &problem), None);
        assert_eq!(
            block_scaled_arithmetic(&hw, &problem),
            Arithmetic::product(&hw, BF16)
        );
    }
}
