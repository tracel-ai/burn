//! Execution and autotuning of a fused tile matmul ([`TileMatmulExecutor`]).

use super::{
    super::optimization::{MatmulOptimizationInfo, MatmulOptimizationTuneArg},
    operand::TraceOperand,
    runner::SinkRunner,
};
use crate::{
    CubeFusionHandle,
    elector::InstalledElector,
    engine::{
        launch::FuseTraceLauncher,
        trace::{FuseTrace, TraceError, TuneOutput},
    },
    tune::{FusionInputGen, TuneInput, TunedTrace},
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
    config::MatmulConfig,
    matmul_dimensions::{K, M, N},
};
use serde::{Deserialize, Serialize};

/// Why a fused product did not run fused; the fallback runs it instead.
#[derive(Debug)]
pub enum TileFusedMatmulError {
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
    pub matmul: MatmulKey,
    #[autotune(anchor)]
    pub num_out_buffers: usize,
    #[autotune(anchor)]
    pub num_ops: usize,
    /// Name of the routine the unfused matmul race elected for this product.
    pub routine: String,
}

/// Races and runs a fused tile matmul once the unfused matmul autotune has elected its routine.
pub struct TileMatmulExecutor {
    arg: MatmulOptimizationTuneArg,
    matmul_key: MatmulKey,
    routine: MatmulRoutineSettings,
    out: cubecl::ir::ElemType,
    lhs: StoredTensor,
    rhs: StoredTensor,
}

impl TunedTrace for TileMatmulExecutor {
    fn trace(&self) -> &FuseTrace {
        &self.arg.info.trace
    }
}

impl TileMatmulExecutor {
    /// Binds the product's stored operands and looks up the routine the unfused matmul race
    /// elected for them; returns `Err(arg)` when an operand is not read as stored, the product
    /// has no single race, or the race has not settled yet.
    pub fn elect(
        arg: MatmulOptimizationTuneArg,
        context: &Context<CubeFusionHandle>,
    ) -> Result<Self, MatmulOptimizationTuneArg> {
        let hw = Hardware::from_client(&arg.info.client);
        let Ok((lhs, rhs)) = stored_operands(&arg.info, context, &hw) else {
            return Err(arg);
        };
        let out_tensor = context
            .tensors
            .get(&arg.info.matmul.op.out.id)
            .expect("a fused product's output tensor is registered in context");
        let out = dtype_to_storage_type(out_tensor.dtype);
        let matmul_key = unfused_key(out, &lhs, &rhs, &hw);
        let Some(race) = MatmulRace::from_key(&hw, &matmul_key) else {
            return Err(arg);
        };
        let Some(routine) = InstalledElector::global().elect_matmul(
            race,
            &arg.info.client,
            &arg.info.device,
            &matmul_key,
        ) else {
            return Err(arg);
        };
        Ok(Self {
            arg,
            matmul_key,
            routine,
            out,
            lhs,
            rhs,
        })
    }

    /// Races the elected tile routine storing into the trace block against the fallback and runs
    /// whichever autotune measured fastest for the settled key.
    pub fn execute(self, context: &mut Context<CubeFusionHandle>) {
        static TUNER: LocalTuner<TileFusedMatmulAutotuneKey, CubeTuneId> = local_tuner!();

        let client = self.arg.info.client.clone();
        let tune_id = CubeTuneId::new(&client, &self.arg.info.device);
        let tunables = TUNER.init(&tune_id, || {
            // The fallback first: it always runs.
            let raced = raced_group("kernels");
            TunableSet::new(create_autotune_key, FusionInputGen)
                .with(
                    Tunable::new("fused_matmul_fallback", tune_fallback)
                        .group(&raced, |_| RACED_PRIORITY),
                )
                .with(
                    Tunable::new("fused_matmul_tile", tune_fused).group(&raced, |_| RACED_PRIORITY),
                )
        });

        TUNER.execute(&tune_id, &client, tunables, TuneInput::new(context, self));
    }
}

impl TileMatmulExecutor {
    /// Reuses the operands bound during election on the original context, or rebinds from
    /// `context` on a benchmark fork whose index handles may have been replaced.
    fn operands(
        &self,
        context: &Context<CubeFusionHandle>,
        hw: &Hardware,
        is_original: bool,
    ) -> Result<(StoredTensor, StoredTensor), TileFusedMatmulError> {
        if is_original {
            return Ok((self.lhs.clone(), self.rhs.clone()));
        }
        stored_operands(&self.arg.info, context, hw)
    }

    /// Launches the elected routine storing directly into the trace block.
    fn execute_fused(
        &self,
        context: &mut Context<CubeFusionHandle>,
        is_original: bool,
    ) -> Result<TuneOutput, TraceError<TileFusedMatmulError>> {
        let info = &self.arg.info;
        let hw = Hardware::from_client(&info.client);
        let (lhs, rhs) = self
            .operands(context, &hw, is_original)
            .map_err(TraceError::RunnerError)?;
        let reading = reading_for(&lhs, &rhs);
        let tensors =
            MatmulTensors::sink_written_in(&info.client, lhs, rhs, self.out, MatmulRowsKind::Tiled)
                .map_err(|why| TraceError::RunnerError(TileFusedMatmulError::Routine(why)))?
                .with_reading(reading);
        let tensors = match MatmulWorkspace::allocate_for_setting(
            &info.client,
            &hw,
            &tensors.problem(),
            self.routine,
        ) {
            Some(workspace) => tensors.with_workspace(workspace),
            None => tensors,
        };
        let candidate = MatmulCandidate::from_settings(hw, self.routine, CandidateGroup::Either);
        let launch = candidate
            .prepare_sink(tensors)
            .map_err(|why| TraceError::RunnerError(TileFusedMatmulError::Routine(why)))?;
        let runner = SinkRunner::new(launch, info.matmul.out.clone());
        FuseTraceLauncher::new(&info.trace, &runner).launch(&info.client, &info.device, context)
    }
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

/// How the matmul reads its inputs under the active [`MatmulConfig`].
fn reading_for(lhs: &StoredTensor, rhs: &StoredTensor) -> MatmulReading {
    MatmulReading::from_config(
        MatmulConfig::get(),
        [lhs, rhs].map(|input| (input.kind(), input.logical_elem())),
    )
}

/// The matmul autotune key of `lhs · rhs` written in `out`, matching the unfused matmul's
/// `MatmulTuneCall::key` for unrewritten float, packed sub-byte (tiled and untiled), and 8-bit
/// scaled operands so the fused product queries whichever routine the unfused race settled.
///
/// Products rewritten by the unfused matmul (such as batch-merged, single-column transposed, or
/// column-first tiled float products) do not match this key and run via the fallback.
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
        reading_for(lhs, rhs),
        Matmul::supports_workspace(hw),
        None,
    )
}

fn create_autotune_key(input: &TuneInput<TileMatmulExecutor>) -> TileFusedMatmulAutotuneKey {
    let opt = input.optimization();
    TileFusedMatmulAutotuneKey::new(
        opt.matmul_key.clone(),
        opt.arg.info.num_output_buffers(),
        opt.arg.info.num_ops_fused(),
        opt.routine.to_string(),
    )
}

fn tune_fused(input: TuneInput<TileMatmulExecutor>) -> Result<TuneOutput, String> {
    let is_original = input.is_original();
    input.execute(
        |context, opt| match opt.execute_fused(context, is_original) {
            Ok(output) => Ok(output),
            Err(_) if is_original => Ok(opt.arg.execute_fallback(context)),
            Err(TraceError::RunnerError(error)) => Err(error.to_string()),
            Err(error) => Err(format!("{error:?}")),
        },
    )
}

fn tune_fallback(input: TuneInput<TileMatmulExecutor>) -> Result<TuneOutput, String> {
    Ok(input.execute(|context, opt| opt.arg.execute_fallback(context)))
}

#[cfg(test)]
mod tests {
    use super::super::super::optimization::{FusedMatmul, MatmulOptimization};
    use super::*;
    use crate::{
        QParams,
        engine::{
            codegen::ir::{FuseArg, FuseType, LayoutInfo},
            trace::FuseResources,
        },
    };
    use burn_ir::{BinaryOpIr, HandleContainer, TensorId, TensorIr, TensorStatus};
    use burn_std::{
        DType, Metadata, Shape, Strides,
        quantization::{BlockScale, QParamTensor, QuantScheme, QuantStore, QuantValue, ScaleDtype},
    };
    use cubecl::ir::{ElemType, FloatKind, UIntKind};
    use cubecl::std::tensor::TensorHandle;
    use cubek::matmul::kernels::{MatmulRoutineProblem, OperandKind, tensor::PlainTensor};
    use hashbrown::HashMap;

    fn test_device() -> cubecl::Device {
        cubecl::test_device()
    }

    fn test_client() -> cubecl::client::Client {
        test_device().client()
    }

    fn mxfp4_rhs(client: &cubecl::client::Client, hw: &Hardware) -> (QuantScheme, StoredTensor) {
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let u8_elem = ElemType::UInt(UIntKind::U8);

        // MXFP4 (`E2M1` packed 8-per-u32 along K, 32-element `UE8M0` block scales along K).
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(1))
            .with_levels([BlockScale::per_block([32, 1], ScaleDtype::UE8M0)]);

        // Logical `[K=128, N=64]`, packed along K (`16` u32 words per column, col-major in words).
        let words_handle = TensorHandle::zeros(client, vec![64, 16], u32_elem);
        let mut words_binding = words_handle.binding();
        words_binding.shape = [128, 64].into();
        words_binding.strides = [1, 16].into();

        // Block scales: `[K/32 = 4, N=64]`, contiguous along K (`strides = [1, 4]`).
        let scales_handle = TensorHandle::zeros(client, vec![64, 4], u8_elem);
        let mut scales_binding = scales_handle.binding();
        scales_binding.shape = [4, 64].into();
        scales_binding.strides = [1, 4].into();
        let block_scales = PlainTensor::new(scales_binding, u8_elem);

        let rhs = StoredTensor::of_quantized(
            client,
            hw,
            words_binding,
            scheme,
            block_scales,
            None,
            [K, N],
        )
        .expect("MXFP4 weight binds as stored");
        (scheme, rhs)
    }

    fn empty_context() -> Context<CubeFusionHandle> {
        Context {
            tensors: HashMap::new(),
            handles: HandleContainer::default(),
            scalars: HashMap::new(),
            shapes_relative2global: HashMap::new(),
            ranges: Vec::new(),
        }
    }

    fn register_float_tensor(
        context: &mut Context<CubeFusionHandle>,
        client: &cubecl::client::Client,
        device: &cubecl::Device,
        id: u64,
        shape: [usize; 2],
        dtype: DType,
    ) -> TensorIr {
        let tensor_id = TensorId::new(id);
        let ir = TensorIr {
            id: tensor_id,
            shape: Shape::from(shape),
            status: TensorStatus::ReadOnly,
            dtype,
        };
        let elem = dtype_to_storage_type(dtype);
        let handle = TensorHandle::zeros(client, shape.to_vec(), elem);
        let strides = handle.strides().clone();
        let fusion_handle = CubeFusionHandle {
            client: client.clone(),
            handle: handle.handle,
            device: device.clone(),
            dtype,
            strides,
            tiles: None,
            qparams: None,
        };
        context.tensors.insert(tensor_id, ir.clone());
        context.handles.register_handle(tensor_id, fusion_handle);
        ir
    }

    fn build_optimization_info(
        client: &cubecl::client::Client,
        device: &cubecl::Device,
        lhs: TensorIr,
        rhs: TensorIr,
        out: TensorIr,
        num_ops: usize,
        num_out_buffers: usize,
    ) -> std::sync::Arc<MatmulOptimizationInfo> {
        let trace = FuseTrace {
            blocks: Vec::new(),
            resources: FuseResources::default(),
        };
        let mut trace_fallback = FuseTrace {
            blocks: Vec::new(),
            resources: FuseResources::default(),
        };
        for idx in 0..num_out_buffers {
            trace_fallback.resources.outputs.insert(
                FuseType::BF16,
                TensorIr::uninit(
                    TensorId::new(100 + idx as u64),
                    out.shape.clone(),
                    out.dtype,
                ),
            );
        }
        let op = BinaryOpIr {
            lhs,
            rhs,
            out: out.clone(),
        };
        let matmul = FusedMatmul::new(
            FuseArg::Output(0, FuseType::BF16, LayoutInfo::IsRef),
            op,
            out,
            vec![0],
        );
        MatmulOptimization::new(
            trace,
            trace_fallback,
            client.clone(),
            device.clone(),
            num_ops,
            matmul,
        )
        .info
    }

    #[test]
    fn unfused_key_uses_packed_logical_element_for_bf16_mxfp4() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let bf16 = ElemType::Float(FloatKind::BF16);

        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![64, 128],
            bf16,
        )));
        let (scheme, rhs) = mxfp4_rhs(&client, &hw);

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
        let rhs =
            StoredTensor::of_quantized(&client, &hw, rhs_values, scheme, rhs_scales, None, [K, N])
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

    #[test]
    fn elect_returns_arg_when_no_routine_is_elected() {
        let device = test_device();
        let client = device.client();
        let mut context = empty_context();

        let lhs = register_float_tensor(&mut context, &client, &device, 1, [32, 64], DType::BF16);
        let rhs = register_float_tensor(&mut context, &client, &device, 2, [64, 32], DType::BF16);
        let out = TensorIr::uninit(TensorId::new(3), Shape::from([32, 32]), DType::BF16);
        context.tensors.insert(out.id, out.clone());

        let info = build_optimization_info(&client, &device, lhs, rhs, out, 2, 1);
        let arg = MatmulOptimizationTuneArg {
            info,
            fallbacks: Vec::new(),
        };

        let result = TileMatmulExecutor::elect(arg, &context);
        let returned = match result {
            Err(arg) => arg,
            Ok(_) => panic!("expected Err(arg) when no routine elector is installed"),
        };
        assert_eq!(returned.info.num_ops_fused(), 2);
    }

    #[test]
    fn stored_operands_rejects_unsupported_quantized_scheme() {
        let device = test_device();
        let client = device.client();
        let hw = Hardware::from_client(&client);
        let mut context = empty_context();

        let lhs = register_float_tensor(&mut context, &client, &device, 1, [32, 64], DType::BF16);

        // `E2M1` stored as `Native` is neither an 8-bit scaled float nor packed `u32` words.
        let scheme = QuantScheme::new(QuantValue::E2M1, QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        let rhs_id = TensorId::new(2);
        let rhs = TensorIr {
            id: rhs_id,
            shape: Shape::from([64, 32]),
            status: TensorStatus::ReadOnly,
            dtype: DType::QFloat(scheme),
        };
        let raw_handle = TensorHandle::zeros(&client, vec![64, 32], ElemType::UInt(UIntKind::U8));
        let rhs_handle = CubeFusionHandle {
            client: client.clone(),
            handle: raw_handle.handle,
            device: device.clone(),
            dtype: DType::QFloat(scheme),
            strides: Strides::from([32, 1]),
            tiles: None,
            qparams: Some(QParams {
                scales: QParamTensor {
                    offset_start: 0,
                    offset_end: 0,
                    metadata: Metadata::new(Shape::from([1]), Strides::from([1])),
                    dtype: DType::F32,
                },
                coarser: None,
            }),
        };
        context.tensors.insert(rhs_id, rhs.clone());
        context.handles.register_handle(rhs_id, rhs_handle);

        let out = TensorIr::uninit(TensorId::new(3), Shape::from([32, 32]), DType::BF16);
        context.tensors.insert(out.id, out.clone());
        let info = build_optimization_info(&client, &device, lhs, rhs, out, 1, 1);

        let err = stored_operands(&info, &context, &hw).unwrap_err();
        assert!(matches!(err, TileFusedMatmulError::Operand(_)));
    }

    #[test]
    fn create_autotune_key_uses_settled_key_and_routine() {
        let device = test_device();
        let client = device.client();
        let hw = Hardware::from_client(&client);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let mut context = empty_context();

        let lhs_ir =
            register_float_tensor(&mut context, &client, &device, 1, [32, 64], DType::BF16);
        let rhs_ir =
            register_float_tensor(&mut context, &client, &device, 2, [64, 32], DType::BF16);
        let out_ir = TensorIr::uninit(TensorId::new(3), Shape::from([32, 32]), DType::BF16);
        context.tensors.insert(out_ir.id, out_ir.clone());

        let info = build_optimization_info(&client, &device, lhs_ir, rhs_ir, out_ir, 4, 2);
        let (lhs, rhs) = stored_operands(&info, &context, &hw).expect("float operands bind");
        let matmul_key = unfused_key(bf16, &lhs, &rhs, &hw);
        let routine = MatmulRoutineSettings::FALLBACK[0];

        let executor = TileMatmulExecutor {
            arg: MatmulOptimizationTuneArg {
                info,
                fallbacks: Vec::new(),
            },
            matmul_key: matmul_key.clone(),
            routine,
            out: bf16,
            lhs,
            rhs,
        };
        let input = TuneInput::new(&mut context, executor);
        let key = create_autotune_key(&input);

        assert_eq!(key.matmul, matmul_key);
        assert_eq!(key.num_out_buffers, 2);
        assert_eq!(key.num_ops, 4);
        assert_eq!(key.routine, routine.to_string());
    }

    #[test]
    fn unfused_key_uses_packed_logical_element_for_quantized_lhs_and_explicit_out() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let bf16 = ElemType::Float(FloatKind::BF16);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let u32_elem = ElemType::UInt(UIntKind::U32);
        let u8_elem = ElemType::UInt(UIntKind::U8);

        // MXFP4 (`E2M1` packed 8-per-u32 along K = axis 1 of `[M, K]`).
        let scheme = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([1, 32], ScaleDtype::UE8M0)]);

        let words_handle = TensorHandle::zeros(&client, vec![64, 16], u32_elem);
        let mut words_binding = words_handle.binding();
        words_binding.shape = [64, 128].into();
        words_binding.strides = [16, 1].into();

        let scales_handle = TensorHandle::zeros(&client, vec![64, 4], u8_elem);
        let mut scales_binding = scales_handle.binding();
        scales_binding.shape = [64, 4].into();
        scales_binding.strides = [4, 1].into();
        let block_scales = PlainTensor::new(scales_binding, u8_elem);

        let lhs = StoredTensor::of_quantized(
            &client,
            &hw,
            words_binding,
            scheme,
            block_scales,
            None,
            [M, K],
        )
        .expect("MXFP4 lhs binds as stored");
        let rhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![128, 64],
            bf16,
        )));

        let key = unfused_key(f32_elem, &lhs, &rhs, &hw);
        assert_eq!(key.elements.lhs, MatmulRoutineProblem::PACKED);
        assert_eq!(key.elements.rhs, bf16);
        assert_eq!(key.elements.out, f32_elem);
        assert_eq!(key.lhs.kind, OperandKind::Quantized(scheme));
        assert_eq!(key.rhs.kind, OperandKind::Float);
    }

    #[test]
    fn sink_written_in_sets_explicit_output_element_for_quantized_product() {
        let client = test_client();
        let hw = Hardware::from_client(&client);
        let f32_elem = ElemType::Float(FloatKind::F32);
        let out = [
            ElemType::Float(FloatKind::BF16),
            ElemType::Float(FloatKind::F16),
            f32_elem,
        ]
        .into_iter()
        .find(|&elem| PlainTensor::elem_runs_on(&client, elem))
        .expect("test device runs at least f32");

        let lhs = StoredTensor::plain(PlainTensor::from_handle(TensorHandle::zeros(
            &client,
            vec![64, 128],
            f32_elem,
        )));
        let (_, rhs) = mxfp4_rhs(&client, &hw);

        let tensors = MatmulTensors::sink_written_in(&client, lhs, rhs, out, MatmulRowsKind::Tiled)
            .expect("quantized product binds a tiled sink");
        assert_eq!(tensors.problem().elements.out, out);
    }
}
