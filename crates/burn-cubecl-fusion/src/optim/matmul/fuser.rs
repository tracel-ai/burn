use super::optimization::{FusedMatmul, MatmulOptimization};
use crate::{
    engine::{fuser::TraceOperationFuser, settings::FuseSettings},
    optim::CubeOptimization,
};
use burn_fusion::{FuserStatus, OperationFuser};
use burn_ir::{BaseOperationIr, BinaryOpIr, FloatOperationIr, OperationIr, TensorIr, TensorStatus};
use burn_std::DType;

/// Fused element wise operations that are normally memory bound.
#[derive(Clone)]
pub struct MatmulFuser {
    fuser: TraceOperationFuser,
    fuser_fallback: TraceOperationFuser,
    device: cubecl::Device,
    max_bindings: u32,
    matmul: Option<Product>,
    /// Drops seen between the matmul and the tail's first operation, held until the tail has an
    /// operation to hang them on (`TraceOperationFuser` closes on a drop when it has no ops yet)
    /// (Arrival and Scratch Usages).
    waiting_drops: Vec<TensorIr>,
}

/// The matmul the fuser anchored on, before and after its output takes its slot in the trace.
#[derive(Clone)]
enum Product {
    /// Its output not yet registered: a reshape of it may still change the tensor the routine
    /// writes.
    Open {
        op: BinaryOpIr,
        output: TensorIr,
        /// Positions in the segment of the matmul and the reshapes of its product absorbed so far
        /// (Arrival Usage).
        replayed: Vec<usize>,
    },
    /// Its output registered, as the tensor the routine writes.
    Slotted(FusedMatmul),
}

impl Product {
    /// The operations the fuser claimed for the product: the matmul, then the reshapes of its
    /// output it absorbed.
    fn len(&self) -> usize {
        match self {
            Self::Open { replayed, .. } => replayed.len(),
            Self::Slotted(matmul) => matmul.replayed.len(),
        }
    }
}

impl MatmulFuser {
    pub fn new(device: cubecl::Device) -> Self {
        let client = device.client();
        let props = client.properties();
        let max_bindings = props.hardware.max_bindings;
        let settings_matmul = FuseSettings {
            output_shape_updates: false,
            // An output aliasing an input reuses that input's buffer argument in the compiled
            // kernel, found by its position among the kernel's arguments. The routine's kernel
            // declares its own operands before the trace's, so the alias would name another
            // argument and the output would never be written.
            inplace: false,
            ..Default::default()
        };
        let settings_fallback = FuseSettings::default();

        Self {
            fuser: TraceOperationFuser::new(max_bindings, settings_matmul),
            fuser_fallback: TraceOperationFuser::new(max_bindings, settings_fallback),
            device,
            max_bindings,
            matmul: None,
            waiting_drops: Vec::new(),
        }
    }
}

impl MatmulFuser {
    /// The bindings the matmul routine takes for `tensor` directly from the context: one for a
    /// plain operand, plus one per scale level for a quantized operand.
    fn operand_bindings(tensor: &TensorIr) -> u32 {
        match tensor.dtype {
            DType::QFloat(scheme) => 1 + scheme.levels().count() as u32,
            _ => 1,
        }
    }

    /// Close both the fused trace and its fallback trace.
    fn close(&mut self) {
        self.fuser.close();
        self.fuser_fallback.close();
    }

    /// Anchor the fuser on a supported leading matmul, reserving its operand bindings on the
    /// fused trace fuser so the tail stays within `self.max_bindings`.
    fn open_matmul(&mut self, operation: &OperationIr) {
        let OperationIr::Float(_, FloatOperationIr::Matmul(op)) = operation else {
            self.close();
            return;
        };
        let dtypes_supported = !matches!(op.out.dtype, DType::QFloat(_))
            && [&op.lhs, &op.rhs]
                .iter()
                .all(|input| !input.dtype.is_float() || input.dtype == op.out.dtype);
        if !dtypes_supported {
            self.close();
            return;
        }
        // The fused kernel reads float inputs in their stored dtype and binds both operands
        // directly from the context, so the trace holds only the tail's operands; reserve their
        // binding slots here so the tail stays within limit.
        let operand_bindings = Self::operand_bindings(&op.lhs) + Self::operand_bindings(&op.rhs);
        if operand_bindings >= self.max_bindings {
            self.close();
            return;
        }
        self.fuser
            .set_max_bindings(self.max_bindings - operand_bindings);
        self.matmul = Some(Product::Open {
            op: op.clone().into(),
            output: op.out.clone(),
            replayed: vec![0],
        });
    }

    /// Fuse one tail operation and flush any drops that were waiting on it.
    fn register_tail(&mut self, operation: &OperationIr) {
        self.fuser.fuse(operation);
        self.fuser_fallback.fuse(operation);
        for tensor in self.waiting_drops.drain(..) {
            let drop = OperationIr::Drop(tensor);
            self.fuser.fuse(&drop);
            self.fuser_fallback.fuse(&drop);
        }
    }

    /// Absorb `operation` where it reshapes the product's output before the output takes its
    /// slot: the routine then writes the reshaped tensor. That is exact, since the routine writes
    /// its product at linear positions and a reshape moves no element's.
    ///
    /// Only where the reshape is the output's last use: an output something else still reads
    /// has to be written as it is. The fallback runs the reshape on its own, after the matmul.
    fn reshapes_the_output(&mut self, operation: &OperationIr) -> bool {
        let position = self.len();
        let (
            Some(Product::Open {
                output, replayed, ..
            }),
            OperationIr::BaseFloat(BaseOperationIr::Reshape(reshape)),
        ) = (self.matmul.as_mut(), operation)
        else {
            return false;
        };
        if reshape.input.id != output.id || reshape.input.status != TensorStatus::ReadWrite {
            return false;
        }
        *output = reshape.out.clone();
        replayed.push(position);
        true
    }

    /// Register the product's output, as its last reshape left it, before the first operation
    /// of its tail. Idempotent.
    fn slot_output(&mut self) {
        self.matmul = match self.matmul.take() {
            Some(Product::Open {
                op,
                output,
                replayed,
            }) => {
                let out = self.fuser.output_unhandled(&output);
                Some(Product::Slotted(FusedMatmul::new(
                    out, op, output, replayed,
                )))
            }
            slotted => slotted,
        };
    }

    /// The fused matmul, once its output has its slot.
    fn fused_matmul(&self) -> &FusedMatmul {
        match &self.matmul {
            Some(Product::Slotted(matmul)) => matmul,
            _ => panic!("MatmulFuser::finish called before the tail claimed the product's output"),
        }
    }
}

impl OperationFuser<CubeOptimization> for MatmulFuser {
    fn fuse(&mut self, operation: &OperationIr) {
        if let FuserStatus::Closed = self.fuser.status() {
            return;
        }
        if self.matmul.is_none() {
            self.open_matmul(operation);
            return;
        }
        if self.reshapes_the_output(operation) {
            return;
        }
        if let OperationIr::Drop(tensor) = operation
            && self.fuser.len() == 0
        {
            self.waiting_drops.push(tensor.clone());
            return;
        }
        self.slot_output();
        let can_register =
            self.fuser.can_fuse(operation) && self.fuser_fallback.can_fuse(operation);

        match can_register {
            true => self.register_tail(operation),
            false => self.close(),
        };
    }

    fn finish(&mut self) -> CubeOptimization {
        let client = self.device.client();
        let trace = self.fuser.finish();
        let trace_fallback = self.fuser_fallback.finish();

        let matmul = MatmulOptimization::new(
            trace,
            trace_fallback,
            client,
            self.device.clone(),
            self.len(),
            self.fused_matmul().clone(),
        );

        CubeOptimization::new(matmul)
    }

    fn reset(&mut self) {
        self.fuser.set_max_bindings(self.max_bindings);
        self.fuser.reset();
        self.fuser_fallback.reset();
        self.matmul = None;
        self.waiting_drops.clear();
    }

    fn status(&self) -> burn_fusion::FuserStatus {
        self.fuser.status()
    }

    fn properties(&self) -> burn_fusion::FuserProperties {
        self.fuser.properties()
    }

    fn len(&self) -> usize {
        // The matmul, the reshapes of its output, and any drops waiting for the tail aren't
        // registered in the fused trace yet.
        self.fuser.len() + self.waiting_drops.len() + self.matmul.as_ref().map_or(1, Product::len)
    }

    fn clone_dyn(&self) -> Box<dyn OperationFuser<CubeOptimization>> {
        Box::new(self.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ir::{MatmulOpIr, TensorId};

    #[test]
    fn i32_matmul_keeps_the_fuser_open_for_its_tail() {
        let input = |id| TensorIr {
            id: TensorId::new(id),
            shape: [2, 2].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::I32,
        };
        let op = MatmulOpIr::create(input(0), input(1), || TensorId::new(2));
        let mut fuser = MatmulFuser::new(cubecl::test_device());
        fuser.fuse(&OperationIr::Float(
            DType::I32,
            FloatOperationIr::Matmul(op),
        ));

        assert_eq!(fuser.status(), FuserStatus::Open);
    }

    #[cfg(test)]
    fn nvfp4_matmul_ir() -> (MatmulOpIr, TensorIr, TensorIr, TensorIr) {
        use burn_std::quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype};

        let nvfp4 = QuantScheme::default()
            .with_value(QuantValue::E2M1)
            .with_store(QuantStore::PackedU32(0))
            .with_levels([
                BlockScale::per_block([16], ScaleDtype::UE4M3),
                BlockScale::per_tensor(ScaleDtype::F32),
            ]);
        let lhs = TensorIr {
            id: TensorId::new(0),
            shape: [1, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let rhs = TensorIr {
            id: TensorId::new(1),
            shape: [64, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::QFloat(nvfp4),
        };
        let out = TensorIr {
            id: TensorId::new(2),
            shape: [1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        let reshaped = TensorIr {
            id: TensorId::new(3),
            shape: [1, 1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        let residual = TensorIr {
            id: TensorId::new(4),
            shape: [1, 1, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let sum = TensorIr {
            id: TensorId::new(5),
            shape: [1, 1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        (MatmulOpIr { lhs, rhs, out }, reshaped, residual, sum)
    }

    #[test]
    fn nvfp4_matmul_fuses_reshape_and_residual_add_across_intervening_drop() {
        use burn_ir::{NumericOperationIr, ShapeOpIr};

        let (matmul, reshaped, residual, sum) = nvfp4_matmul_ir();
        let out = matmul.out.clone();
        let mut fuser = MatmulFuser::new(cubecl::test_device());

        fuser.fuse(&OperationIr::Float(
            DType::BF16,
            FloatOperationIr::Matmul(matmul),
        ));
        // A drop of a dead operand between the matmul and its reshape must not close the fuser.
        fuser.fuse(&OperationIr::Drop(TensorIr {
            id: TensorId::new(0),
            shape: [1, 64].into(),
            status: TensorStatus::ReadWrite,
            dtype: DType::BF16,
        }));
        fuser.fuse(&OperationIr::BaseFloat(BaseOperationIr::Reshape(
            ShapeOpIr {
                input: TensorIr {
                    status: TensorStatus::ReadWrite,
                    ..out
                },
                out: reshaped.clone(),
            },
        )));
        fuser.fuse(&OperationIr::NumericFloat(
            DType::BF16,
            NumericOperationIr::Add(BinaryOpIr {
                lhs: TensorIr {
                    status: TensorStatus::ReadWrite,
                    ..reshaped
                },
                rhs: residual,
                out: sum,
            }),
        ));

        assert_eq!(fuser.status(), FuserStatus::Open);
        assert_eq!(fuser.len(), 4);
        let opt = fuser.finish();
        assert_eq!(opt.num_ops_fused(), 4);
        assert_eq!(fuser.fused_matmul().replayed, vec![0, 2]);
    }

    #[test]
    fn operand_bindings_reservation_enforces_limit_inside_trace_fuser() {
        use burn_ir::NumericOperationIr;

        let (matmul, _reshaped, _residual, _sum) = nvfp4_matmul_ir();
        let out = matmul.out.clone();
        let mut fuser = MatmulFuser::new(cubecl::test_device());
        // NVFP4 matmul reserves 4 bindings; with max_bindings = 6 only 2 bindings remain for the
        // tail, so an Add introducing an output + residual input + matmul output (3 bindings) must
        // be rejected by TryTraceFuser on the very first matmul.
        fuser.max_bindings = 6;
        fuser.fuser.set_max_bindings(6);

        fuser.fuse(&OperationIr::Float(
            DType::BF16,
            FloatOperationIr::Matmul(matmul),
        ));
        assert_eq!(fuser.status(), FuserStatus::Open);

        let extra = TensorIr {
            id: TensorId::new(4),
            shape: [1, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let sum = TensorIr {
            id: TensorId::new(5),
            shape: [1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        fuser.fuse(&OperationIr::NumericFloat(
            DType::BF16,
            NumericOperationIr::Add(BinaryOpIr {
                lhs: TensorIr {
                    status: TensorStatus::ReadWrite,
                    ..out
                },
                rhs: extra,
                out: sum,
            }),
        ));

        assert_eq!(fuser.status(), FuserStatus::Closed);
    }

    #[test]
    fn reset_restores_full_binding_budget_for_next_matmul() {
        use burn_ir::NumericOperationIr;

        let (nvfp4_matmul, _reshaped, _residual, _sum) = nvfp4_matmul_ir();
        let mut fuser = MatmulFuser::new(cubecl::test_device());
        // With max_bindings = 5: NVFP4 reserves 4 (leaving 1), plain reserves 2 (leaving 3).
        fuser.max_bindings = 5;
        fuser.fuser.set_max_bindings(5);

        fuser.fuse(&OperationIr::Float(
            DType::BF16,
            FloatOperationIr::Matmul(nvfp4_matmul),
        ));
        fuser.reset();

        let plain_lhs = TensorIr {
            id: TensorId::new(10),
            shape: [1, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let plain_rhs = TensorIr {
            id: TensorId::new(11),
            shape: [64, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let plain_out = TensorIr {
            id: TensorId::new(12),
            shape: [1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        fuser.fuse(&OperationIr::Float(
            DType::BF16,
            FloatOperationIr::Matmul(MatmulOpIr {
                lhs: plain_lhs,
                rhs: plain_rhs,
                out: plain_out.clone(),
            }),
        ));
        let extra = TensorIr {
            id: TensorId::new(13),
            shape: [1, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let sum = TensorIr {
            id: TensorId::new(14),
            shape: [1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        fuser.fuse(&OperationIr::NumericFloat(
            DType::BF16,
            NumericOperationIr::Add(BinaryOpIr {
                lhs: TensorIr {
                    status: TensorStatus::ReadWrite,
                    ..plain_out
                },
                rhs: extra,
                out: sum,
            }),
        ));

        assert_eq!(fuser.status(), FuserStatus::Open);
    }

    #[test]
    fn matmul_closes_when_operands_exhaust_binding_budget() {
        let (matmul, _reshaped, _residual, _sum) = nvfp4_matmul_ir();
        let mut fuser = MatmulFuser::new(cubecl::test_device());
        fuser.max_bindings = 4;
        fuser.fuser.set_max_bindings(4);

        fuser.fuse(&OperationIr::Float(
            DType::BF16,
            FloatOperationIr::Matmul(matmul),
        ));

        assert_eq!(fuser.status(), FuserStatus::Closed);
    }

    #[test]
    fn drop_after_tail_operation_fuses_directly() {
        use burn_ir::NumericOperationIr;

        let (matmul, _reshaped, _residual, _sum) = nvfp4_matmul_ir();
        let out = matmul.out.clone();
        let mut fuser = MatmulFuser::new(cubecl::test_device());
        fuser.fuse(&OperationIr::Float(
            DType::BF16,
            FloatOperationIr::Matmul(matmul),
        ));
        let extra = TensorIr {
            id: TensorId::new(4),
            shape: [1, 64].into(),
            status: TensorStatus::ReadOnly,
            dtype: DType::BF16,
        };
        let sum = TensorIr {
            id: TensorId::new(5),
            shape: [1, 64].into(),
            status: TensorStatus::NotInit,
            dtype: DType::BF16,
        };
        fuser.fuse(&OperationIr::NumericFloat(
            DType::BF16,
            NumericOperationIr::Add(BinaryOpIr {
                lhs: TensorIr {
                    status: TensorStatus::ReadWrite,
                    ..out
                },
                rhs: extra.clone(),
                out: sum,
            }),
        ));
        fuser.fuse(&OperationIr::Drop(TensorIr {
            status: TensorStatus::ReadWrite,
            ..extra
        }));

        assert_eq!(fuser.status(), FuserStatus::Open);
        assert_eq!(fuser.len(), 3);
    }
}
