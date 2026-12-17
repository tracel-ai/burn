//! The fused matmul on cubek's tile routines.
//!
//! A routine stores its product through a destination the caller chooses, so the fused one is
//! the unfused routine's own kernel storing into the trace's element-wise block ([`TraceSink`](sink::TraceSink))
//! instead of a buffer. Which routine runs is the one the backend's matmul autotune elected for
//! the product ([`elected`]); the autotune then races it fused against the fallback, the routine
//! storing its product and the block running as its own kernel.

mod operand;
mod runner;
mod sink;

use super::optimization::{MatmulOptimizationInfo, MatmulOptimizationTuneArg};
use crate::{
    CubeFusionHandle,
    elector::elected_matmul,
    engine::{
        launch::FuseTraceLauncher,
        trace::{TraceError, TuneOutput},
    },
    tune::{FusionInputGen, TuneInput},
};
use burn_backend::cubecl::autotune::{RACED_PRIORITY, raced_group};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_fusion::stream::Context;
use cubecl::{
    AutotuneKey, CubeTuneId,
    tile::launch::Decline,
    tune::{LocalTuner, Tunable, TunableSet, local_tuner},
};
use cubek::matmul::Matmul;
use cubek::matmul::kernels::{
    CandidateGroup, MatmulCandidate, MatmulKey, MatmulRace, MatmulReading, MatmulRoutineSettings,
    MatmulTensors, MatmulWorkspace, OperandLayout, OperandMetadata, tensor::StoredTensor,
};
use cubek::microkernel::matmul::{MatmulDestination, MatmulRowsKind};
use cubek::std::{
    Hardware,
    matmul_dimensions::{K, M, N},
};
use operand::TraceOperand;
use runner::SinkRunner;
use serde::{Deserialize, Serialize};

/// Why a fused product did not run fused; the fallback runs it instead.
#[derive(Debug)]
pub enum TileFusedMatmulError {
    /// No routine is elected for the product.
    NoRoutineElected,
    /// An operand the routines do not read as it is stored.
    Operand(Decline),
    /// The elected routine declined the product, or a sink.
    Routine(Decline),
    /// The launcher ran the trace twice, and the routine's launch is taken by the first.
    RanTwice,
    /// The trace holds other than one block, which the routine stores into.
    NotOneBlock { blocks: usize },
    /// The block stores in lines of another width than the routine's.
    BlockWidth { block: usize, store: usize },
    /// The block covers another count of elements than the routine stores.
    BlockCoverage { block: usize, store: usize },
}

impl core::fmt::Display for TileFusedMatmulError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoRoutineElected => write!(f, "no routine is elected for the product"),
            Self::Operand(why) => write!(f, "an operand is not read as stored: {why:?}"),
            Self::Routine(why) => write!(f, "the routine declined: {why:?}"),
            Self::RanTwice => write!(f, "the launcher ran the trace twice"),
            Self::NotOneBlock { blocks } => write!(f, "the trace holds {blocks} blocks, not one"),
            Self::BlockWidth { block, store } => write!(
                f,
                "the block stores lines of {block}, the routine lines of {store}"
            ),
            Self::BlockCoverage { block, store } => write!(
                f,
                "the block covers {block} elements, the routine stores {store}"
            ),
        }
    }
}

#[derive(Hash, Eq, PartialEq, Debug, Clone, Serialize, Deserialize, AutotuneKey)]
pub struct TileFusedMatmulAutotuneKey {
    matmul: MatmulKey,
    #[autotune(anchor)]
    num_out_buffers: usize,
    #[autotune(anchor)]
    num_ops: usize,
    /// The routine the plain matmul's race elected for the product, by its name: `None` while
    /// that race has not settled. A fused race run before then measures the tile candidate on no
    /// routine, so its persisted decision must not answer a key whose routine is elected.
    routine: Option<String>,
}

/// Run the fused product: its elected routine storing into the block, or the fallback, whichever
/// the autotune measured faster for its key.
///
/// Before the unfused matmul autotune has settled a routine for this problem (or where no routine
/// serves the operands as stored), runs the fallback directly without entering the fused tuner so
/// the unfused race settles on the first call and no un-elected fallback entry is persisted.
pub(crate) fn execute(mut arg: MatmulOptimizationTuneArg, context: &mut Context<CubeFusionHandle>) {
    static TUNER: LocalTuner<TileFusedMatmulAutotuneKey, CubeTuneId> = local_tuner!();

    let Some((key, routine)) = elected(&arg.info, context) else {
        arg.execute_fallback(context);
        return;
    };
    arg.matmul_key = Some(key);
    arg.routine = Some(routine);

    let client = arg.info.client.clone();
    let tune_id = CubeTuneId::new(&client, &arg.info.device);
    let tunables = TUNER.init(&tune_id, || {
        // The fallback first: it always runs.
        let raced = raced_group("kernels");
        TunableSet::new(create_autotune_key, FusionInputGen)
            .with(
                Tunable::new("fused_matmul_fallback", tune_fallback)
                    .group(&raced, |_| RACED_PRIORITY),
            )
            .with(Tunable::new("fused_matmul_tile", tune_fused).group(&raced, |_| RACED_PRIORITY))
    });

    TUNER.execute(&tune_id, &client, tunables, TuneInput::new(context, arg));
}

/// Both matmul operands from `context` bound as [`StoredTensor`]s over `[M, K]` and `[K, N]`.
fn stored_operands(
    info: &MatmulOptimizationInfo,
    context: &Context<CubeFusionHandle>,
    hw: &Hardware,
) -> Result<(StoredTensor, StoredTensor), TileFusedMatmulError> {
    let op = &info.matmul.op;
    let lhs = TraceOperand::new(context, &op.lhs).stored(hw, [M, K])?;
    let rhs = TraceOperand::new(context, &op.rhs).stored(hw, [K, N])?;
    Ok((lhs, rhs))
}

/// The matmul autotune key of `lhs · rhs` written in `out`, matching the unfused matmul's
/// `MatmulTuneCall::key` so the fused product queries whichever routine the unfused race settled.
///
/// Deriving each operand's metadata and logical element from [`StoredTensor`] guarantees parity
/// for float, packed sub-byte (tiled and untiled), and 8-bit scaled operands alike.
fn unfused_key(
    out: cubecl::ir::ElemType,
    lhs: &StoredTensor,
    rhs: &StoredTensor,
    hw: &Hardware,
) -> MatmulKey {
    let lhs_meta = lhs.logical_meta([M, K]);
    let rhs_meta = rhs.logical_meta([K, N]);
    MatmulKey::from_metadata(
        out,
        OperandMetadata {
            meta: &lhs_meta,
            kind: lhs.kind(),
            elem: lhs.logical_elem(),
            start_bytes: lhs.values().start_bytes(),
        },
        OperandMetadata {
            meta: &rhs_meta,
            kind: rhs.kind(),
            elem: rhs.logical_elem(),
            start_bytes: rhs.values().start_bytes(),
        },
        OperandLayout::Along(N),
        None,
        0,
        MatmulDestination::Buffer,
        MatmulReading::AsStored,
        Matmul::supports_workspace(hw),
        None,
    )
}

/// The unfused matmul key and the routine the backend's matmul autotune elected for `info` in
/// `context`; `None` where an operand is not read as stored, the product has no single race, or
/// the race has not measured the product's key yet
/// ([`RoutineElector::elect_matmul`](crate::RoutineElector::elect_matmul)).
///
/// The race is the one cubek's classification sends the unfused product to, under the same device
/// identity, so the fused product launches whichever routine the unfused one settled.
fn elected(
    info: &MatmulOptimizationInfo,
    context: &Context<CubeFusionHandle>,
) -> Option<(MatmulKey, MatmulRoutineSettings)> {
    let hw = Hardware::from_client(&info.client);
    let (lhs, rhs) = stored_operands(info, context, &hw).ok()?;
    let out = dtype_to_storage_type(context.tensors[&info.matmul.op.out.id].dtype);
    let key = unfused_key(out, &lhs, &rhs, &hw);
    let race = MatmulRace::from_key(&hw, &key)?;
    let routine = elected_matmul(race, &info.client, &info.device, &key)?;
    Some((key, routine))
}

/// The product's routine storing into the trace's block.
fn execute_fused(
    arg: &MatmulOptimizationTuneArg,
    context: &mut Context<CubeFusionHandle>,
) -> Result<TuneOutput, TraceError<TileFusedMatmulError>> {
    let Some(settings) = arg.routine else {
        return Err(TraceError::RunnerError(
            TileFusedMatmulError::NoRoutineElected,
        ));
    };
    let info = &arg.info;
    let out = dtype_to_storage_type(context.tensors[&info.matmul.op.out.id].dtype);
    let hw = Hardware::from_client(&info.client);
    let (lhs, rhs) = stored_operands(info, context, &hw).map_err(TraceError::RunnerError)?;
    let mut tensors =
        MatmulTensors::sink_written_in(&info.client, lhs, rhs, out, MatmulRowsKind::Tiled)
            .map_err(|why| TraceError::RunnerError(TileFusedMatmulError::Routine(why)))?;
    if let Some(workspace) =
        MatmulWorkspace::allocate_for_setting(&info.client, &hw, &tensors.problem(), settings)
    {
        tensors = tensors.with_workspace(workspace);
    }
    let candidate = MatmulCandidate::from_settings(hw, settings, CandidateGroup::Either);
    let launch = candidate
        .prepare_sink(tensors)
        .map_err(|why| TraceError::RunnerError(TileFusedMatmulError::Routine(why)))?;
    let runner = SinkRunner::new(launch, info.matmul.out.clone());
    FuseTraceLauncher::new(&info.trace, &runner).launch(&info.client, &info.device, context)
}

fn create_autotune_key(input: &TuneInput<MatmulOptimizationTuneArg>) -> TileFusedMatmulAutotuneKey {
    let opt = input.optimization();
    let key = opt
        .matmul_key
        .clone()
        .expect("tile fused matmul tunes only once its key and routine are settled");
    let routine = opt.routine.map(|settings| settings.to_string());
    TileFusedMatmulAutotuneKey::new(
        key,
        opt.info.num_output_buffers(),
        opt.info.num_ops_fused(),
        routine,
    )
}

fn tune_fused(input: TuneInput<MatmulOptimizationTuneArg>) -> Result<TuneOutput, String> {
    let is_original = input.is_original();
    input.execute(|context, opt| match execute_fused(opt, context) {
        Ok(output) => Ok(output),
        Err(_) if is_original => Ok(opt.execute_fallback(context)),
        Err(TraceError::RunnerError(error)) => Err(error.to_string()),
        Err(error) => Err(format!("{error:?}")),
    })
}

fn tune_fallback(input: TuneInput<MatmulOptimizationTuneArg>) -> Result<TuneOutput, String> {
    Ok(input.execute(|context, opt| opt.execute_fallback(context)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_std::quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::std::tensor::TensorHandle;
    use cubek::matmul::kernels::{MatmulRoutineProblem, OperandKind, tensor::PlainTensor};

    fn test_client() -> cubecl::client::Client {
        cubecl::test_device().client()
    }

    #[test]
    fn unfused_key_uses_packed_logical_element_for_bf16_mxfp4() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let u8_elem = ElemType::UInt(UIntKind::U8);

        // MXFP4 (`E2M1` packed 8-per-u32 along K, 32-element `UE8M0` block scales along K).
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)]);

        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![64, 128],
            bf16,
        )));

        // Logical `[K=128, N=64]`, packed along K (`16` u32 words per column, col-major in words).
        let words_handle = TensorHandle::zeros(&client, vec![64, 16], u32_elem);
        let mut words_binding = words_handle.binding();
        words_binding.shape = [128, 64].into();
        words_binding.strides = [1, 16].into();

        // Block scales: `[K/32 = 4, N=64]`, contiguous along K (`strides = [1, 4]`).
        let scales_handle = TensorHandle::zeros(&client, vec![64, 4], u8_elem);
        let mut scales_binding = scales_handle.binding();
        scales_binding.shape = [4, 64].into();
        scales_binding.strides = [1, 4].into();
        let block_scales = PlainTensor::new(scales_binding, u8_elem);

        let rhs = StoredTensor::of_quantized(
            &client,
            &hw,
            words_binding,
            scheme,
            block_scales,
            None,
            [K, N],
        )
        .expect("MXFP4 weight binds as stored");

        let key = unfused_key(bf16, &lhs, &rhs, &hw);
        assert_eq!(key.elements.lhs, bf16);
        assert_eq!(key.elements.rhs, MatmulRoutineProblem::PACKED);
        assert_eq!(key.elements.out, bf16);
        assert_eq!(key.rhs.kind, OperandKind::Quantized(scheme));
    }

    #[test]
    fn unfused_key_uses_scaled_element_for_bf16_fp8() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let e4m3 = ElemType::Float(FloatKind::E4M3);
        let f32_elem = ElemType::Float(FloatKind::F32);

        let scheme = QuantScheme::new(QuantValue::E4M3, QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![32, 64],
            bf16,
        )));
        let rhs_values = TensorHandle::zeros(&client, vec![64, 32], e4m3).binding();
        let rhs_scales = PlainTensor::from_handle(TensorHandle::zeros(&client, vec![1], f32_elem));
        let rhs = StoredTensor::of_quantized(
            &client,
            &hw,
            rhs_values,
            scheme,
            rhs_scales,
            None,
            [K, N],
        )
        .expect("per-tensor FP8 weight binds as stored");

        let key = unfused_key(bf16, &lhs, &rhs, &hw);
        assert_eq!(key.elements.lhs, bf16);
        assert_eq!(key.elements.rhs, e4m3);
        assert_eq!(key.elements.out, bf16);
        assert_eq!(key.rhs.kind, OperandKind::Quantized(scheme));
    }

    #[test]
    fn unfused_key_preserves_float_elements() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let bf16 = ElemType::Float(FloatKind::BF16);

        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![32, 64],
            bf16,
        )));
        let rhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![64, 32],
            bf16,
        )));

        let key = unfused_key(bf16, &lhs, &rhs, &hw);
        assert_eq!(key.elements.lhs, bf16);
        assert_eq!(key.elements.rhs, bf16);
        assert_eq!(key.elements.out, bf16);
        assert_eq!(key.lhs.kind, OperandKind::Float);
        assert_eq!(key.rhs.kind, OperandKind::Float);
    }
}
