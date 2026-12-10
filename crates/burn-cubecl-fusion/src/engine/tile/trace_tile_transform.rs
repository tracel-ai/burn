//! Composable [`TileTransform`] executing a trace epilogue ahead of a downstream
//! [`Destination`](cubecl::tile::launch::Destination): [`TraceTileTransform`].

use cubecl::prelude::*;
use cubecl::tile::launch::{TileTransform, TileTransformLaunch};
use cubecl::tile::procedural::{Constant, Procedural};
use cubecl::tile::{Partitioning, Region, Tile};

/// Affine elementwise tile transform (`x -> x * scale + bias`) composed ahead of any
/// [`Destination`](cubecl::tile::launch::Destination) via `MappedDestination` or
/// `ChainedTransform`, running in registers, local memory, or shared scratch with zero global
/// round-trips.
pub struct TraceTileTransform;

/// Device launch argument for [`TraceTileTransform`].
#[derive(CubeType, CubeLaunch)]
pub struct TraceTileTransformArg {
    /// Multiplicative scale factor (`1.0` when identity).
    pub scale: f32,
    /// Additive bias offset (`0.0` when identity).
    pub bias: f32,
    #[cube(comptime)]
    pub apply_scale: bool,
    #[cube(comptime)]
    pub apply_bias: bool,
}

/// Served state for [`TraceTileTransform`].
#[derive(CubeType, Clone)]
pub struct ServedTraceTileTransform {
    scale_tile: Tile,
    bias_tile: Tile,
    #[cube(comptime)]
    apply_scale: bool,
    #[cube(comptime)]
    apply_bias: bool,
}

impl Clone for ServedTraceTileTransformExpand {
    fn clone(&self) -> Self {
        Self {
            scale_tile: self.scale_tile.clone(),
            bias_tile: self.bias_tile.clone(),
            apply_scale: self.apply_scale,
            apply_bias: self.apply_bias,
        }
    }
}

/// Host operand preparing a [`TraceTileTransform`] launch argument.
#[derive(Debug, Clone, Copy)]
pub struct TraceTileTransformOperand {
    pub scale: f32,
    pub bias: f32,
    pub apply_scale: bool,
    pub apply_bias: bool,
}

#[cube]
impl TileTransform for TraceTileTransform {
    type Arg<E: Numeric> = TraceTileTransformArg;
    type Served<E: Numeric> = ServedTraceTileTransform;

    fn serve<E: Numeric, V: Size>(
        arg: &mut Self::Arg<E>,
        partitioning: &Partitioning,
    ) -> Self::Served<E> {
        let space = comptime!(partitioning.space().clone());
        let scale_tile = Procedural::new::<E, Constant<E>>(
            space.clone(),
            Constant::<E> {
                value: E::cast_from(arg.scale),
            },
        )
        .tile_in::<E>(partitioning);
        let bias_tile = Procedural::new::<E, Constant<E>>(
            space,
            Constant::<E> {
                value: E::cast_from(arg.bias),
            },
        )
        .tile_in::<E>(partitioning);
        ServedTraceTileTransform {
            scale_tile,
            bias_tile,
            apply_scale: comptime!(arg.apply_scale),
            apply_bias: comptime!(arg.apply_bias),
        }
    }

    fn apply<E: Numeric>(served: &mut Self::Served<E>, at: &Region, sum: &Tile) -> Tile {
        let scaled = if comptime!(served.apply_scale) {
            sum.mul_procedural(&served.scale_tile.at(at))
        } else {
            sum.clone()
        };
        if comptime!(served.apply_bias) {
            scaled.add_procedural(&served.bias_tile.at(at))
        } else {
            scaled
        }
    }
}

impl TileTransformLaunch for TraceTileTransform {
    type Operand = TraceTileTransformOperand;

    fn arg<E: Numeric>(operand: Self::Operand) -> TraceTileTransformArgLaunch {
        TraceTileTransformArgLaunch::new(
            operand.scale,
            operand.bias,
            operand.apply_scale,
            operand.apply_bias,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::CubeTuneId;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::std::tensor::TensorHandle;
    use cubecl::tile::launch::{Decline, MappedDestination, TileLaunchReceiver, TileLauncher};
    use cubek::matmul::kernels::plan::{MatmulCall, MatmulCallInput};
    use cubek::matmul::kernels::tensor::PlainTensor;
    use cubek::matmul::kernels::{Matmul, MatmulStrategy};
    use cubek::microkernel::reduce::{
        ReduceDestination, ReduceDestinationOperand, ReduceOperation, ValuesReduceCarrierFamily,
    };
    use cubek::std::Hardware;

    struct MatmulElemReduceReceiver {
        out_binding: TensorBinding,
        transform: TraceTileTransformOperand,
        operation: ReduceOperation,
    }

    impl TileLaunchReceiver for MatmulElemReduceReceiver {
        type Output = Result<(), Decline>;

        fn receive<L: TileLauncher>(self, launcher: Result<L, Decline>) -> Self::Output {
            let launcher = launcher?;
            let spec = launcher.spec();
            let reduce_dim = *spec
                .output
                .as_ref()
                .expect("matmul launcher should have an output port")
                .unbound
                .spec
                .projection()
                .dimensions()
                .last()
                .expect("matmul output should have a column dimension");
            let reduce_op =
                ReduceDestinationOperand::bind(spec, reduce_dim, self.operation, self.out_binding)?;
            launcher.launch_into::<MappedDestination<
                TraceTileTransform,
                ReduceDestination<ValuesReduceCarrierFamily>,
            >>(|_| (self.transform, reduce_op))
        }
    }

    #[test]
    fn matmul_trace_transform_and_reduce_destination_in_one_launch() {
        let device = cubecl::test_device();
        let client = device.client();
        let hw = Hardware::from_client(&client);
        let elem = ElemType::Float(FloatKind::F32);

        let (m, k, n) = (5usize, 7usize, 2usize);
        let lhs_vals: Vec<f32> = (0..(m * k))
            .map(|i| ((i % 9) as f32) * 0.25 - 1.0)
            .collect();
        let rhs_vals: Vec<f32> = (0..(k * n)).map(|i| ((i % 7) as f32) * 0.3 - 0.8).collect();
        let scale = 1.5f32;
        let bias = -0.25f32;

        let lhs_handle = TensorHandle::new_contiguous(
            vec![m, k],
            client.create_from_slice(f32::as_bytes(&lhs_vals)),
            elem,
        );
        let rhs_handle = TensorHandle::new_contiguous(
            vec![k, n],
            client.create_from_slice(f32::as_bytes(&rhs_vals)),
            elem,
        );
        let out_handle = TensorHandle::zeros(&client, vec![m, 1], elem);

        let call = MatmulCall {
            hw,
            client: client.clone(),
            tune_id: CubeTuneId::new(&client, &device),
            lhs: MatmulCallInput::plain(PlainTensor::new(lhs_handle.binding(), elem)),
            rhs: MatmulCallInput::plain(PlainTensor::new(rhs_handle.binding(), elem)),
            out: elem,
            destination: None,
        };

        Matmul::new(MatmulStrategy::Auto)
            .launch_tile(
                &call,
                MatmulElemReduceReceiver {
                    out_binding: out_handle.clone().binding(),
                    transform: TraceTileTransformOperand {
                        scale,
                        bias,
                        apply_scale: true,
                        apply_bias: true,
                    },
                    operation: ReduceOperation::Sum,
                },
            )
            .expect(
                "Matmul -> TraceTileTransform -> ReduceDestination should launch in one kernel",
            );

        let raw = client
            .read_one(out_handle.handle)
            .expect("output readback should succeed");
        let got = f32::from_bytes(&raw);
        assert_eq!(got.len(), m);

        for row in 0..m {
            let mut expected = 0.0f32;
            for col in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += lhs_vals[row * k + kk] * rhs_vals[kk * n + col];
                }
                expected += acc * scale + bias;
            }
            assert!(
                (got[row] - expected).abs() < 1e-4,
                "row {row}: got {}, expected {expected}",
                got[row]
            );
        }
    }
}
