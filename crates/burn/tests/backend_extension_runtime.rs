//! Runtime (executing) tests for enum/struct backend extension inputs, using the CPU `Flex`
//! backend through `Dispatch`.
//!
//! The `backend_extension_remote` tests are compile-only (stubbed impls, function-pointer coercions).
//! These actually run the generated dispatch glue end to end: the runtime backend-selection walk,
//! the tensor-less enum variant panic, and enum-variant-dependent unwrapping.
#![cfg(feature = "flex")]
// Enable `cpu` as well to exercise dispatch across Flex and CubeCL in `multi_backend_autodiff`.

use burn::backend::{
    Dispatch, ExtensionType, Flex, FloatDType, backend_extension,
    ops::IntTensorOps,
    tensor::{FloatTensor, IntTensor},
};
use burn::tensor::{Device, Int, Tensor};

#[derive(ExtensionType)]
pub enum Operand<B: burn::backend::Backend> {
    Dense(FloatTensor<B>),
    Empty,
}

#[backend_extension(Flex)]
pub trait RtBackend: burn::backend::Backend {
    /// Returns the active variant's tensor. Exercises enum-variant-dependent unwrapping.
    fn pick(#[extension_type] op: Operand<Self>) -> FloatTensor<Self>;
    /// Returns the bare tensor. When `op` is `Empty` the backend must be selected from `x`.
    fn mix_pick(x: FloatTensor<Self>, #[extension_type] op: Operand<Self>) -> FloatTensor<Self>;
}

impl RtBackend for Flex {
    fn pick(op: Operand<Self>) -> FloatTensor<Self> {
        match op {
            Operand::Dense(x) => x,
            Operand::Empty => {
                unreachable!("Empty carries no tensor; the dispatch walk panics before calling")
            }
        }
    }

    fn mix_pick(x: FloatTensor<Self>, _op: Operand<Self>) -> FloatTensor<Self> {
        x
    }
}

fn device() -> Device {
    Device::flex()
}

#[test]
fn enum_input_runs_on_selected_backend() {
    let d = device();
    let t = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &d);
    let expected = t.clone().into_data();

    let out = <Dispatch as RtBackend>::pick(Operand::Dense(t.into_dispatch()));
    let out = Tensor::<1>::from_dispatch(out);

    out.into_data().assert_eq(&expected, true);
}

#[test]
fn mixed_input_selects_backend_from_bare_tensor_when_enum_is_tensorless() {
    let d = device();
    let x = Tensor::<1>::from_floats([4.0, 5.0], &d);
    let expected = x.clone().into_data();

    // The enum is `Empty` (no tensor), so the walk must select the backend from `x`.
    let out = <Dispatch as RtBackend>::mix_pick(x.into_dispatch(), Operand::Empty);
    let out = Tensor::<1>::from_dispatch(out);

    out.into_data().assert_eq(&expected, true);
}

#[test]
#[should_panic(expected = "no tensor input to select a backend from")]
fn all_tensorless_input_panics() {
    // The only input is a tensor-less enum variant, so the backend is unresolvable: the walk's
    // `.expect(...)` fires. `pick`'s `Flex` impl is never reached.
    let _ = <Dispatch as RtBackend>::pick(Operand::Empty);
}

#[cfg(feature = "autodiff")]
mod async_autodiff {
    use super::*;
    use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
    use burn::backend::{Autodiff, AutodiffBackend};

    #[backend_extension(Autodiff, Flex)]
    trait CountLevels: burn::backend::Backend {
        async fn levels(x: FloatTensor<Self>) -> usize;
    }

    impl CountLevels for Flex {
        async fn levels(_x: FloatTensor<Self>) -> usize {
            0
        }
    }

    impl<B: CountLevels, C: CheckpointStrategy> CountLevels for Autodiff<B, C> {
        async fn levels(x: FloatTensor<Self>) -> usize {
            1 + B::levels(Self::inner(x)).await
        }
    }

    #[test]
    fn async_extension_forwards_through_each_autodiff_level() {
        let x = Tensor::<1>::from_floats([1.0], &Device::flex()).into_dispatch();
        let x = Dispatch::from_inner(Dispatch::from_inner(x));
        assert_eq!(burn_std::future::block_on(Dispatch::levels(x)), 2);
    }
}

#[cfg(feature = "autodiff")]
mod associated_integer_output {
    use super::*;
    use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
    use burn::backend::{Autodiff, Backend};

    #[backend_extension(Autodiff, Flex)]
    trait AssociatedBackend: burn::backend::Backend {
        fn int_to_float(x: IntTensor<Self>) -> FloatTensor<Self>;
    }

    impl AssociatedBackend for Flex {
        fn int_to_float(x: IntTensor<Self>) -> FloatTensor<Self> {
            Self::int_into_float(x, FloatDType::F32)
        }
    }

    // Required for the statically generated float-input route, even though this operation has no
    // float input and therefore executes the concrete implementation at runtime.
    impl<B: Backend, C: CheckpointStrategy> AssociatedBackend for Autodiff<B, C> {
        fn int_to_float(x: IntTensor<Self>) -> FloatTensor<Self> {
            Self::int_into_float(x, FloatDType::F32)
        }
    }

    #[test]
    fn associated_integer_to_float_lifts_the_concrete_result() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1, Int>::from_data([1, 2, 3], &device);
        let output = <Dispatch as AssociatedBackend>::int_to_float(input.into_dispatch());
        let output = Tensor::<1>::from_dispatch(output);

        // Calling device used to panic because the extension attached enabled metadata to a
        // concrete float primitive instead of lifting it into the selected autodiff backend.
        assert_eq!(output.device(), device);
    }
}

// Regression test for autodiff dispatch with more than one concrete backend. Float dispatch tensors
// store the concrete backend inside `DispatchTensorKind::Autodiff`, so routing must inspect that
// inner kind instead of allowing the first generated autodiff arm to capture every backend.
#[cfg(all(feature = "autodiff", feature = "cpu"))]
mod multi_backend_autodiff {
    use super::*;
    use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
    use burn::backend::{Autodiff, Backend, Cube};

    #[backend_extension(Flex, Cube, Autodiff)]
    pub trait DoubleBackend: Backend {
        fn double(x: FloatTensor<Self>) -> FloatTensor<Self> {
            Self::float_add(x.clone(), x)
        }
    }

    impl DoubleBackend for Flex {}
    impl DoubleBackend for Cube {}
    impl<B: Backend + DoubleBackend, C: CheckpointStrategy> DoubleBackend for Autodiff<B, C> {}

    fn assert_double(device: Device) {
        let x = Tensor::<1>::from_floats([1.0, 2.0, 3.0], &device);
        let out = <Dispatch as DoubleBackend>::double(x.into_dispatch());
        Tensor::<1>::from_dispatch(out)
            .into_data()
            .assert_eq(&burn::tensor::TensorData::from([2.0f32, 4.0, 6.0]), true);
    }

    #[test]
    fn autodiff_float_input_dispatches_to_each_concrete_backend() {
        assert_double(Device::flex().autodiff());
        assert_double(Device::cpu().autodiff());
    }
}

#[cfg(feature = "autodiff")]
mod checkpoint_strategy_routing {
    use super::*;
    use burn::backend::autodiff::checkpoint::strategy::{
        BalancedCheckpointing, CheckpointStrategy,
    };
    use burn::backend::ops::FloatTensorOps;
    use burn::backend::{Autodiff, Backend, GradientCheckpointingStrategy};
    use core::any::TypeId;
    use core::sync::atomic::{AtomicU8, Ordering};

    static EXECUTED_STRATEGY: AtomicU8 = AtomicU8::new(0);

    #[backend_extension(Autodiff, Flex)]
    trait StrategyBackend: Backend {
        fn identity(x: FloatTensor<Self>) -> FloatTensor<Self>;
        fn add(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self>;
    }

    impl StrategyBackend for Flex {
        fn identity(x: FloatTensor<Self>) -> FloatTensor<Self> {
            x
        }

        fn add(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
            Self::float_add(lhs, rhs)
        }
    }

    impl<B: Backend, C: CheckpointStrategy> StrategyBackend for Autodiff<B, C> {
        fn identity(x: FloatTensor<Self>) -> FloatTensor<Self> {
            let selected = if TypeId::of::<C>() == TypeId::of::<BalancedCheckpointing>() {
                2
            } else {
                1
            };
            EXECUTED_STRATEGY.store(selected, Ordering::SeqCst);
            x
        }

        fn add(lhs: FloatTensor<Self>, rhs: FloatTensor<Self>) -> FloatTensor<Self> {
            Self::float_add(lhs, rhs)
        }
    }

    #[cfg(feature = "cpu")]
    #[test]
    #[should_panic(expected = "Backend not supported for custom op")]
    fn rejects_unlisted_backend_for_tracked_input() {
        let x = Tensor::<1>::from_floats([1.0], &Device::cpu().autodiff());
        let _ = <Dispatch as StrategyBackend>::identity(x.into_dispatch());
    }

    #[cfg(feature = "cpu")]
    #[test]
    #[should_panic(expected = "Backend not supported for custom op")]
    fn rejects_unlisted_backend_for_second_tracked_input() {
        let lhs = Tensor::<1>::from_floats([1.0], &Device::flex().autodiff());
        let rhs = Tensor::<1>::from_floats([1.0], &Device::cpu().autodiff());
        let _ = <Dispatch as StrategyBackend>::add(lhs.into_dispatch(), rhs.into_dispatch());
    }

    #[test]
    fn executes_the_strategy_carried_by_dispatch_metadata() {
        for (strategy, expected) in [
            (GradientCheckpointingStrategy::Disabled, 1),
            (GradientCheckpointingStrategy::Balanced, 2),
        ] {
            let device = Device::flex().autodiff();
            let input = Tensor::<1>::from_floats([1.0], &device)
                .with_gradient_checkpointing_strategy(strategy);
            let output = <Dispatch as StrategyBackend>::identity(input.into_dispatch());
            let output = Tensor::<1>::from_dispatch(output);

            assert_eq!(EXECUTED_STRATEGY.load(Ordering::SeqCst), expected);
            assert_eq!(
                output.device().gradient_checkpointing_strategy(),
                Some(strategy)
            );
        }
    }

    #[test]
    fn higher_order_through_extension_add_preserves_parameter_graph() {
        let device = Device::flex().autodiff();
        let weight = Tensor::<1>::from_floats([2.0f32, 3.0], &device).require_grad();
        let input = Tensor::<1>::from_floats([1.0f32, 1.0], &device);
        let transform = {
            let weight = weight.clone();
            burn::tensor::grad(move |x: Tensor<1>| {
                let sum = Tensor::<1>::from_dispatch(<Dispatch as StrategyBackend>::add(
                    x.into_dispatch(),
                    weight.clone().into_dispatch(),
                ));
                (sum.clone() * sum).sum()
            })
        };

        let derivative = transform(input);
        let derivative_data = derivative.clone().try_into_vec_as::<f32>().unwrap();
        let loss = (derivative.clone() * derivative).sum();
        let grads = loss.backward();
        let weight_grad = weight.grad(&grads).expect("weight gradient");

        assert_eq!(derivative_data, [6.0, 8.0]);
        assert_eq!(weight_grad.try_into_vec_as::<f32>().unwrap(), [24.0, 32.0]);
    }

    #[test]
    fn uniform_autodiff_floats_preserve_their_strategy() {
        let strategy = GradientCheckpointingStrategy::Balanced;
        let lhs = Tensor::<1>::from_floats([1.0], &Device::flex().autodiff())
            .with_gradient_checkpointing_strategy(strategy);
        let rhs = Tensor::<1>::from_floats([2.0], &Device::flex().autodiff())
            .with_gradient_checkpointing_strategy(strategy);

        let output = <Dispatch as StrategyBackend>::add(lhs.into_dispatch(), rhs.into_dispatch());
        let output = Tensor::<1>::from_dispatch(output);
        assert_eq!(
            output.device().gradient_checkpointing_strategy(),
            Some(strategy)
        );
        output
            .into_data()
            .assert_eq(&burn::tensor::TensorData::from([3.0f32]), true);
    }
}

#[cfg(feature = "autodiff")]
mod extension_context_contract {
    use super::*;
    use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
    use burn::backend::{
        Autodiff, AutodiffBackend, Backend, BackendTensor, DispatchAutodiffContext, DispatchTensor,
        DispatchTensorKind, GradientCheckpointingStrategy,
    };
    use core::sync::atomic::{AtomicBool, Ordering};

    static IMPLEMENTATION_CALLED: AtomicBool = AtomicBool::new(false);
    static ROUTED_THROUGH_AUTODIFF: AtomicBool = AtomicBool::new(false);

    #[derive(ExtensionType)]
    struct IntPair<B: burn::backend::Backend> {
        left: IntTensor<B>,
        right: IntTensor<B>,
    }

    #[derive(ExtensionType)]
    enum IntChoice<B: burn::backend::Backend> {
        Dense(IntTensor<B>),
        Empty,
    }

    #[derive(ExtensionType)]
    struct NestedInputs<B: burn::backend::Backend> {
        #[extension_type]
        pair: IntPair<B>,
        #[extension_type]
        choice: IntChoice<B>,
    }

    #[derive(ExtensionType)]
    struct MixedRouteInputs<B: burn::backend::Backend> {
        first: FloatTensor<B>,
        second: FloatTensor<B>,
        indices: IntTensor<B>,
    }

    // A handwritten implementation that inherits the default autodiff routing hook.
    struct ManualRouteInputs<B: Backend>(MixedRouteInputs<B>);

    impl<B: Backend> ExtensionType<B> for ManualRouteInputs<B> {
        type Target = ManualRouteInputs<Dispatch>;

        fn map_to_dispatch<F>(self, map_kind: F, autodiff: DispatchAutodiffContext) -> Self::Target
        where
            F: Fn(BackendTensor<B>) -> DispatchTensorKind,
        {
            ManualRouteInputs(self.0.map_to_dispatch(map_kind, autodiff))
        }

        fn map_from_dispatch<F>(target: Self::Target, unwrap_kind: F) -> Self
        where
            F: Fn(DispatchTensor) -> BackendTensor<B>,
        {
            ManualRouteInputs(MixedRouteInputs::<B>::map_from_dispatch(
                target.0,
                unwrap_kind,
            ))
        }

        fn routing_tensor(target: &Self::Target) -> Option<&DispatchTensor> {
            MixedRouteInputs::<B>::routing_tensor(&target.0)
        }

        fn routing_float_tensor(target: &Self::Target) -> Option<&DispatchTensor> {
            MixedRouteInputs::<B>::routing_float_tensor(&target.0)
        }

        fn autodiff_context(target: &Self::Target) -> DispatchAutodiffContext {
            MixedRouteInputs::<B>::autodiff_context(&target.0)
        }

        fn visit_float_tensors_mut<'a, F>(target: &'a mut Self::Target, visitor: &mut F)
        where
            F: FnMut(&'a mut DispatchTensor),
        {
            MixedRouteInputs::<Dispatch>::visit_float_tensors_mut(&mut target.0, visitor);
        }
    }

    #[backend_extension(Autodiff, Flex)]
    trait ContextBackend: burn::backend::Backend {
        fn select(#[extension_type] inputs: NestedInputs<Self>) -> IntTensor<Self>;
        fn select_conflict(#[extension_type] inputs: NestedInputs<Self>) -> IntTensor<Self>;
        fn mixed_route(#[extension_type] inputs: MixedRouteInputs<Self>) -> FloatTensor<Self>;
        fn manual_route(#[extension_type] inputs: ManualRouteInputs<Self>) -> FloatTensor<Self>;
    }

    impl ContextBackend for Flex {
        fn select(inputs: NestedInputs<Self>) -> IntTensor<Self> {
            inputs.pair.left
        }

        fn select_conflict(inputs: NestedInputs<Self>) -> IntTensor<Self> {
            IMPLEMENTATION_CALLED.store(true, Ordering::SeqCst);
            inputs.pair.left
        }

        fn mixed_route(inputs: MixedRouteInputs<Self>) -> FloatTensor<Self> {
            ROUTED_THROUGH_AUTODIFF.store(false, Ordering::SeqCst);
            inputs.first
        }

        fn manual_route(inputs: ManualRouteInputs<Self>) -> FloatTensor<Self> {
            inputs.0.second
        }
    }

    impl<B: Backend, C: CheckpointStrategy> ContextBackend for Autodiff<B, C> {
        fn select(inputs: NestedInputs<Self>) -> IntTensor<Self> {
            inputs.pair.left
        }

        fn select_conflict(inputs: NestedInputs<Self>) -> IntTensor<Self> {
            IMPLEMENTATION_CALLED.store(true, Ordering::SeqCst);
            inputs.pair.left
        }

        fn mixed_route(inputs: MixedRouteInputs<Self>) -> FloatTensor<Self> {
            ROUTED_THROUGH_AUTODIFF.store(true, Ordering::SeqCst);
            inputs.first
        }

        fn manual_route(inputs: ManualRouteInputs<Self>) -> FloatTensor<Self> {
            inputs.0.second
        }
    }

    fn int(strategy: GradientCheckpointingStrategy) -> Tensor<1, Int> {
        Tensor::from_data([1], &Device::flex().autodiff())
            .with_gradient_checkpointing_strategy(strategy)
    }

    fn inner_int() -> Tensor<1, Int> {
        Tensor::from_data([1], &Device::flex())
    }

    #[test]
    fn routing_context_propagates_through_nested_fields() {
        let balanced = int(GradientCheckpointingStrategy::Balanced);
        let output = <Dispatch as ContextBackend>::select(NestedInputs {
            pair: IntPair {
                left: balanced.clone().into_dispatch(),
                right: balanced.clone().into_dispatch(),
            },
            choice: IntChoice::Dense(balanced.into_dispatch()),
        });
        let output = Tensor::<1, Int>::from_dispatch(output);

        assert_eq!(
            output.device().gradient_checkpointing_strategy(),
            Some(GradientCheckpointingStrategy::Balanced)
        );
    }

    #[test]
    fn nested_disabled_and_enabled_contexts_merge() {
        let output = <Dispatch as ContextBackend>::select(NestedInputs {
            pair: IntPair {
                left: inner_int().into_dispatch(),
                right: int(GradientCheckpointingStrategy::Balanced).into_dispatch(),
            },
            choice: IntChoice::Empty,
        });
        let output = Tensor::<1, Int>::from_dispatch(output);

        assert_eq!(
            output.device().gradient_checkpointing_strategy(),
            Some(GradientCheckpointingStrategy::Balanced)
        );
    }

    #[cfg(feature = "cpu")]
    #[test]
    #[should_panic(expected = "Backend not supported for custom op")]
    fn rejects_unlisted_backend_in_an_extension_field() {
        let device = Device::flex().autodiff();
        let _ = <Dispatch as ContextBackend>::mixed_route(MixedRouteInputs {
            first: Tensor::<1>::from_floats([1.0], &device).into_dispatch(),
            second: Tensor::<1>::from_floats([2.0], &device).into_dispatch(),
            indices: Tensor::<1, Int>::from_ints([0], &Device::cpu()).into_dispatch(),
        });
    }

    #[test]
    fn only_an_autodiff_float_selects_the_extension_autodiff_route() {
        let autodiff_device = Device::flex().autodiff().gradient_checkpointing();
        let plain_device = Device::flex();

        let output = <Dispatch as ContextBackend>::mixed_route(MixedRouteInputs {
            first: Tensor::<1>::from_floats([1.0], &plain_device).into_dispatch(),
            second: Tensor::<1>::from_floats([2.0], &plain_device).into_dispatch(),
            indices: Tensor::<1, Int>::from_ints([0], &autodiff_device).into_dispatch(),
        });
        let output = Tensor::<1>::from_dispatch(output);

        assert!(!ROUTED_THROUGH_AUTODIFF.load(Ordering::SeqCst));
        assert_eq!(
            output.device().gradient_checkpointing_strategy(),
            autodiff_device.gradient_checkpointing_strategy()
        );

        let output = <Dispatch as ContextBackend>::mixed_route(MixedRouteInputs {
            // The first float is deliberately plain so the derived predicate must inspect every
            // float field rather than only the preferred routing tensor.
            first: Tensor::<1>::from_floats([1.0], &plain_device).into_dispatch(),
            second: Tensor::<1>::from_floats([2.0], &autodiff_device).into_dispatch(),
            indices: Tensor::<1, Int>::from_ints([0], &autodiff_device).into_dispatch(),
        });
        let output = Tensor::<1>::from_dispatch(output);

        assert!(ROUTED_THROUGH_AUTODIFF.load(Ordering::SeqCst));
        assert_eq!(
            output.device().gradient_checkpointing_strategy(),
            autodiff_device.gradient_checkpointing_strategy()
        );
    }

    #[test]
    #[should_panic(expected = "an autodiff float primitive must have an active autodiff context")]
    fn tracked_field_with_disabled_context_panics() {
        let tracked = Tensor::<1>::from_floats([1.0], &Device::flex().autodiff())
            .require_grad()
            .into_dispatch();
        // An autodiff primitive whose context says it is not autodiff-associated.
        let malformed = DispatchTensor {
            kind: DispatchTensorKind::Autodiff(Box::new(
                <Autodiff<Dispatch> as AutodiffBackend>::from_inner(
                    Tensor::<1>::from_floats([2.0], &Device::flex()).into_dispatch(),
                ),
            )),
            autodiff: DispatchAutodiffContext::Disabled,
        };

        let _ = <Dispatch as ContextBackend>::mixed_route(MixedRouteInputs {
            first: tracked,
            second: malformed,
            indices: Tensor::<1, Int>::from_ints([0], &Device::flex()).into_dispatch(),
        });
    }

    #[test]
    fn default_autodiff_routing_preserves_a_later_tracked_float() {
        let plain_device = Device::flex();
        let autodiff_device = plain_device.clone().autodiff();
        let output =
            <Dispatch as ContextBackend>::manual_route(ManualRouteInputs(MixedRouteInputs {
                first: Tensor::<1>::from_floats([1.0], &plain_device).into_dispatch(),
                second: Tensor::<1>::from_floats([2.0], &autodiff_device)
                    .require_grad()
                    .into_dispatch(),
                indices: Tensor::<1, Int>::from_ints([0], &plain_device).into_dispatch(),
            }));
        let output = Tensor::<1>::from_dispatch(output);

        assert!(output.is_require_grad());
        output
            .into_data()
            .assert_eq(&burn::tensor::TensorData::from([2.0f32]), true);
    }

    #[test]
    fn invalid_nested_tensor_representation_panics_before_the_implementation() {
        IMPLEMENTATION_CALLED.store(false, Ordering::SeqCst);
        // `IntPair` declares an integer field, but dispatch primitives share one runtime type, so a
        // malformed downstream value can place an autodiff float representation in that field.
        let malformed = Tensor::<1>::from_data([1.0], &Device::flex().autodiff())
            .with_gradient_checkpointing_strategy(GradientCheckpointingStrategy::Balanced)
            .into_dispatch();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            <Dispatch as ContextBackend>::select_conflict(NestedInputs {
                pair: IntPair {
                    left: malformed,
                    right: int(GradientCheckpointingStrategy::Balanced).into_dispatch(),
                },
                choice: IntChoice::Empty,
            })
        }));

        assert!(result.is_err());
        assert!(!IMPLEMENTATION_CALLED.load(Ordering::SeqCst));
    }

    #[test]
    fn nested_strategy_mismatch_panics_before_the_implementation() {
        IMPLEMENTATION_CALLED.store(false, Ordering::SeqCst);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            <Dispatch as ContextBackend>::select_conflict(NestedInputs {
                pair: IntPair {
                    left: int(GradientCheckpointingStrategy::Balanced).into_dispatch(),
                    right: int(GradientCheckpointingStrategy::Disabled).into_dispatch(),
                },
                choice: IntChoice::Empty,
            })
        }));

        assert!(result.is_err());
        assert!(!IMPLEMENTATION_CALLED.load(Ordering::SeqCst));
    }
}

// End-to-end autodiff: a differentiable op over a struct input, with a hand-written `Backward`, run
// on `Flex` through `Dispatch`. Verifies gradients actually flow back into the struct's fields
// (not just that the dispatch glue type-checks).
#[cfg(feature = "autodiff")]
mod autodiff_gradients {
    use super::*;
    use burn::backend::Backend;
    use burn::backend::autodiff::{
        Autodiff,
        checkpoint::{base::Checkpointer, strategy::CheckpointStrategy},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind},
    };
    use burn::backend::ops::FloatTensorOps;
    use burn::tensor::TensorData;

    #[derive(ExtensionType)]
    pub struct FloatPair<B: burn::backend::Backend> {
        pub x: FloatTensor<B>,
        pub y: FloatTensor<B>,
    }

    #[backend_extension(Autodiff, Flex)]
    pub trait GradBackend: burn::backend::Backend {
        /// Elementwise `x * y`, differentiable in both fields.
        fn mul_pair(#[extension_type] p: FloatPair<Self>) -> FloatTensor<Self>;
    }

    // Concrete forward.
    impl GradBackend for Flex {
        fn mul_pair(p: FloatPair<Self>) -> FloatTensor<Self> {
            Flex::float_mul(p.x, p.y)
        }
    }

    // Autodiff: register the backward step over the struct's two tracked float fields.
    impl<B: Backend, C: CheckpointStrategy> GradBackend for Autodiff<B, C> {
        fn mul_pair(p: FloatPair<Self>) -> FloatTensor<Self> {
            #[derive(Debug)]
            struct MulPairBackward;

            impl<B: Backend> Backward<B, 2> for MulPairBackward {
                // d(x*y): grad_x = grad * y, grad_y = grad * x. Save the forward inputs.
                type State = (FloatTensor<B>, FloatTensor<B>);

                fn backward(
                    self,
                    ops: Ops<Self::State, 2>,
                    grads: &mut Gradients,
                    _checkpointer: &mut Checkpointer,
                ) {
                    let [node_x, node_y] = ops.parents;
                    let grad = grads.consume::<B>(&ops.node);
                    let (x, y) = ops.state;

                    if let Some(node) = node_x {
                        grads.register::<B>(node.id, B::float_mul(grad.clone(), y));
                    }
                    if let Some(node) = node_y {
                        grads.register::<B>(node.id, B::float_mul(grad, x));
                    }
                }
            }

            match MulPairBackward
                .prepare::<C>([p.x.node(), p.y.node()])
                .compute_bound()
                .stateful()
            {
                OpsKind::Tracked(prep) => {
                    let x = p.x.primitive().clone();
                    let y = p.y.primitive().clone();
                    let output = B::float_mul(x.clone(), y.clone());
                    prep.finish((x, y), output)
                }
                OpsKind::UnTracked(prep) => {
                    prep.finish(B::float_mul(p.x.into_primitive(), p.y.into_primitive()))
                }
            }
        }
    }

    #[test]
    fn autodiff_struct_input_propagates_gradients() {
        let device = Device::flex().autodiff();
        let x = Tensor::<1>::from_floats([2.0, 3.0], &device).require_grad();
        let y = Tensor::<1>::from_floats([4.0, 5.0], &device).require_grad();

        let out = Tensor::<1>::from_dispatch(<Dispatch as GradBackend>::mul_pair(FloatPair {
            x: x.clone().into_dispatch(),
            y: y.clone().into_dispatch(),
        }));

        // Forward: x * y.
        out.clone()
            .into_data()
            .assert_eq(&TensorData::from([8.0f32, 15.0]), true);

        let grads = out.backward();
        // grad_x = y, grad_y = x.
        x.grad(&grads)
            .unwrap()
            .into_data()
            .assert_eq(&TensorData::from([4.0f32, 5.0]), true);
        y.grad(&grads)
            .unwrap()
            .into_data()
            .assert_eq(&TensorData::from([2.0f32, 3.0]), true);
    }

    #[test]
    fn higher_order_through_extension_struct_preserves_parameter_graph() {
        let device = Device::flex().autodiff();
        let weight = Tensor::<1>::from_floats([2.0f32, 3.0], &device).require_grad();
        let input = Tensor::<1>::from_floats([1.0f32, 1.0], &device);
        let transform = {
            let weight = weight.clone();
            burn::tensor::grad(move |x: Tensor<1>| {
                let product =
                    Tensor::<1>::from_dispatch(<Dispatch as GradBackend>::mul_pair(FloatPair {
                        x: x.into_dispatch(),
                        y: weight.clone().into_dispatch(),
                    }));
                (product.clone() * product).sum()
            })
        };

        let derivative = transform(input);
        let derivative_data = derivative.clone().try_into_vec_as::<f32>().unwrap();
        let loss = (derivative.clone() * derivative).sum();
        let grads = loss.backward();
        let weight_grad = weight.grad(&grads).expect("weight gradient");

        assert_eq!(derivative_data, [8.0, 18.0]);
        assert_eq!(
            weight_grad.try_into_vec_as::<f32>().unwrap(),
            [128.0, 432.0]
        );
    }
}

#[cfg(feature = "autodiff")]
mod alignment_inputs {
    use super::*;
    use burn::backend::autodiff::checkpoint::strategy::CheckpointStrategy;
    use burn::backend::ops::FloatTensorOps;
    use burn::backend::{Autodiff, Backend};

    #[backend_extension(Autodiff, Flex)]
    trait BorrowedBackend: Backend {
        fn add_ref(value: &FloatTensor<Self>, bias: FloatTensor<Self>) -> FloatTensor<Self>;
    }

    impl BorrowedBackend for Flex {
        fn add_ref(value: &FloatTensor<Self>, bias: FloatTensor<Self>) -> FloatTensor<Self> {
            Self::float_add(value.clone(), bias)
        }
    }

    impl<B: Backend, C: CheckpointStrategy> BorrowedBackend for Autodiff<B, C> {
        fn add_ref(value: &FloatTensor<Self>, bias: FloatTensor<Self>) -> FloatTensor<Self> {
            Self::float_add(value.clone(), bias)
        }
    }

    #[test]
    fn borrowed_extension_argument_preserves_parameter_graph() {
        let device = Device::flex().autodiff();
        let weight = Tensor::<1>::from_floats([2.0f32, 3.0], &device).require_grad();
        let input = Tensor::<1>::from_floats([1.0f32, 1.0], &device);
        let transform = {
            let weight = weight.clone();
            burn::tensor::grad(move |x: Tensor<1>| {
                let value = x.into_dispatch();
                let sum = Tensor::<1>::from_dispatch(<Dispatch as BorrowedBackend>::add_ref(
                    &value,
                    weight.clone().into_dispatch(),
                ));
                (sum.clone() * sum).sum()
            })
        };

        let derivative = transform(input);
        let derivative_data = derivative.clone().try_into_vec_as::<f32>().unwrap();
        let loss = (derivative.clone() * derivative).sum();
        let grads = loss.backward();
        let weight_grad = weight.grad(&grads).expect("weight gradient");

        assert_eq!(derivative_data, [6.0, 8.0]);
        assert_eq!(weight_grad.try_into_vec_as::<f32>().unwrap(), [24.0, 32.0]);
    }

    #[test]
    fn borrowed_extension_argument_promotes_outer_scoped_capture() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1>::from_floats([2.0f32], &device);
        let outer = |x: Tensor<1>| {
            let scale = x.clone() * 2.0;
            let inner = {
                let scale = scale.clone();
                burn::tensor::grad(move |y: Tensor<1>| {
                    let sum = Tensor::<1>::from_dispatch(<Dispatch as BorrowedBackend>::add_ref(
                        &scale.clone().into_dispatch(),
                        y.into_dispatch(),
                    ));
                    (sum.clone() * sum).sum()
                })
            };
            inner(x.clone()).sum()
        };

        let second = burn::tensor::grad(outer)(input);

        assert_eq!(second.try_into_vec_as::<f32>().unwrap(), [6.0]);
    }

    #[backend_extension(Autodiff, Flex)]
    trait OptionalBackend: Backend {
        fn add_optional(
            value: FloatTensor<Self>,
            bias: Option<FloatTensor<Self>>,
        ) -> FloatTensor<Self>;
        fn option_only(bias: Option<FloatTensor<Self>>) -> FloatTensor<Self>;
    }

    impl OptionalBackend for Flex {
        fn add_optional(
            value: FloatTensor<Self>,
            bias: Option<FloatTensor<Self>>,
        ) -> FloatTensor<Self> {
            match bias {
                Some(bias) => Self::float_add(value, bias),
                None => value,
            }
        }

        fn option_only(bias: Option<FloatTensor<Self>>) -> FloatTensor<Self> {
            bias.expect("option_only requires a tensor")
        }
    }

    impl<B: Backend, C: CheckpointStrategy> OptionalBackend for Autodiff<B, C> {
        fn add_optional(
            value: FloatTensor<Self>,
            bias: Option<FloatTensor<Self>>,
        ) -> FloatTensor<Self> {
            match bias {
                Some(bias) => Self::float_add(value, bias),
                None => value,
            }
        }

        fn option_only(bias: Option<FloatTensor<Self>>) -> FloatTensor<Self> {
            bias.expect("option_only requires a tensor")
        }
    }

    #[test]
    fn optional_extension_argument_preserves_parameter_graph() {
        let device = Device::flex().autodiff();
        let weight = Tensor::<1>::from_floats([2.0f32, 3.0], &device).require_grad();
        let input = Tensor::<1>::from_floats([1.0f32, 1.0], &device);
        let transform = {
            let weight = weight.clone();
            burn::tensor::grad(move |x: Tensor<1>| {
                let sum = Tensor::<1>::from_dispatch(<Dispatch as OptionalBackend>::add_optional(
                    x.into_dispatch(),
                    Some(weight.clone().into_dispatch()),
                ));
                (sum.clone() * sum).sum()
            })
        };

        let derivative = transform(input);
        let derivative_data = derivative.clone().try_into_vec_as::<f32>().unwrap();
        let loss = (derivative.clone() * derivative).sum();
        let grads = loss.backward();
        let weight_grad = weight.grad(&grads).expect("weight gradient");

        assert_eq!(derivative_data, [6.0, 8.0]);
        assert_eq!(weight_grad.try_into_vec_as::<f32>().unwrap(), [24.0, 32.0]);
    }

    #[test]
    fn optional_extension_argument_promotes_outer_scoped_capture() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1>::from_floats([2.0f32], &device);
        let outer = |x: Tensor<1>| {
            let scale = x.clone() * 2.0;
            let inner = {
                let scale = scale.clone();
                burn::tensor::grad(move |y: Tensor<1>| {
                    let sum =
                        Tensor::<1>::from_dispatch(<Dispatch as OptionalBackend>::add_optional(
                            y.into_dispatch(),
                            Some(scale.clone().into_dispatch()),
                        ));
                    (sum.clone() * sum).sum()
                })
            };
            inner(x.clone()).sum()
        };

        let second = burn::tensor::grad(outer)(input);

        assert_eq!(second.try_into_vec_as::<f32>().unwrap(), [6.0]);
    }

    #[test]
    fn optional_extension_argument_accepts_none() {
        let input = Tensor::<2>::from_floats([[1.0f32, 2.0]], &Device::flex());
        let output = Tensor::<2>::from_dispatch(<Dispatch as OptionalBackend>::add_optional(
            input.into_dispatch(),
            None,
        ));

        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [1.0, 2.0]);
    }

    #[test]
    fn optional_extension_can_select_backend_from_container() {
        let value = Tensor::<1>::from_floats([1.0f32, 2.0], &Device::flex());
        let output = Tensor::<1>::from_dispatch(<Dispatch as OptionalBackend>::option_only(Some(
            value.into_dispatch(),
        )));

        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [1.0, 2.0]);
    }

    #[backend_extension(Autodiff, Flex)]
    trait VectorBackend: Backend {
        fn add_all(value: FloatTensor<Self>, extras: Vec<FloatTensor<Self>>) -> FloatTensor<Self>;
        fn vector_only(extras: Vec<FloatTensor<Self>>) -> FloatTensor<Self>;
    }

    impl VectorBackend for Flex {
        fn add_all(value: FloatTensor<Self>, extras: Vec<FloatTensor<Self>>) -> FloatTensor<Self> {
            extras.into_iter().fold(value, Self::float_add)
        }

        fn vector_only(extras: Vec<FloatTensor<Self>>) -> FloatTensor<Self> {
            extras
                .into_iter()
                .reduce(Self::float_add)
                .expect("vector_only requires a tensor")
        }
    }

    impl<B: Backend, C: CheckpointStrategy> VectorBackend for Autodiff<B, C> {
        fn add_all(value: FloatTensor<Self>, extras: Vec<FloatTensor<Self>>) -> FloatTensor<Self> {
            extras.into_iter().fold(value, Self::float_add)
        }

        fn vector_only(extras: Vec<FloatTensor<Self>>) -> FloatTensor<Self> {
            extras
                .into_iter()
                .reduce(Self::float_add)
                .expect("vector_only requires a tensor")
        }
    }

    #[test]
    fn vector_extension_argument_preserves_parameter_graph() {
        let device = Device::flex().autodiff();
        let first = Tensor::<1>::from_floats([2.0f32, 3.0], &device).require_grad();
        let second = Tensor::<1>::from_floats([4.0f32, 5.0], &device).require_grad();
        let input = Tensor::<1>::from_floats([1.0f32, 1.0], &device);
        let transform = {
            let first = first.clone();
            let second = second.clone();
            burn::tensor::grad(move |x: Tensor<1>| {
                let sum = Tensor::<1>::from_dispatch(<Dispatch as VectorBackend>::add_all(
                    x.into_dispatch(),
                    vec![
                        first.clone().into_dispatch(),
                        second.clone().into_dispatch(),
                    ],
                ));
                (sum.clone() * sum).sum()
            })
        };

        let derivative = transform(input);
        let derivative_data = derivative.clone().try_into_vec_as::<f32>().unwrap();
        let loss = (derivative.clone() * derivative).sum();
        let grads = loss.backward();
        let first_grad = first.grad(&grads).expect("first weight gradient");
        let second_grad = second.grad(&grads).expect("second weight gradient");

        assert_eq!(derivative_data, [14.0, 18.0]);
        assert_eq!(first_grad.try_into_vec_as::<f32>().unwrap(), [56.0, 72.0]);
        assert_eq!(second_grad.try_into_vec_as::<f32>().unwrap(), [56.0, 72.0]);
    }

    #[test]
    fn vector_extension_argument_promotes_outer_scoped_capture() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1>::from_floats([2.0f32], &device);
        let outer = |x: Tensor<1>| {
            let scale = x.clone() * 2.0;
            let inner = {
                let scale = scale.clone();
                burn::tensor::grad(move |y: Tensor<1>| {
                    let sum = Tensor::<1>::from_dispatch(<Dispatch as VectorBackend>::add_all(
                        y.into_dispatch(),
                        vec![scale.clone().into_dispatch()],
                    ));
                    (sum.clone() * sum).sum()
                })
            };
            inner(x.clone()).sum()
        };

        let second = burn::tensor::grad(outer)(input);

        assert_eq!(second.try_into_vec_as::<f32>().unwrap(), [6.0]);
    }

    #[test]
    fn vector_extension_argument_accepts_empty_extras() {
        let input = Tensor::<2>::from_floats([[1.0f32, 2.0]], &Device::flex());
        let output = Tensor::<2>::from_dispatch(<Dispatch as VectorBackend>::add_all(
            input.into_dispatch(),
            Vec::new(),
        ));

        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [1.0, 2.0]);
    }

    #[test]
    fn vector_extension_can_select_backend_from_container() {
        let first = Tensor::<1>::from_floats([1.0f32, 2.0], &Device::flex());
        let second = Tensor::<1>::from_floats([3.0f32, 4.0], &Device::flex());
        let output = Tensor::<1>::from_dispatch(<Dispatch as VectorBackend>::vector_only(vec![
            first.into_dispatch(),
            second.into_dispatch(),
        ]));

        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [4.0, 6.0]);
    }

    #[backend_extension(Autodiff, Flex)]
    trait IntContainerBackend: Backend {
        fn int_vec_only(values: Vec<IntTensor<Self>>) -> IntTensor<Self>;
        fn int_option_only(value: Option<IntTensor<Self>>) -> IntTensor<Self>;
    }

    impl IntContainerBackend for Flex {
        fn int_vec_only(values: Vec<IntTensor<Self>>) -> IntTensor<Self> {
            values
                .into_iter()
                .reduce(Self::int_add)
                .expect("int_vec_only requires a tensor")
        }

        fn int_option_only(value: Option<IntTensor<Self>>) -> IntTensor<Self> {
            value.expect("int_option_only requires a tensor")
        }
    }

    impl<B: Backend, C: CheckpointStrategy> IntContainerBackend for Autodiff<B, C> {
        fn int_vec_only(values: Vec<IntTensor<Self>>) -> IntTensor<Self> {
            values
                .into_iter()
                .reduce(Self::int_add)
                .expect("int_vec_only requires a tensor")
        }

        fn int_option_only(value: Option<IntTensor<Self>>) -> IntTensor<Self> {
            value.expect("int_option_only requires a tensor")
        }
    }

    #[test]
    fn int_container_extension_arguments_map() {
        let first = Tensor::<1, Int>::from_ints([1, 2], &Device::flex());
        let second = Tensor::<1, Int>::from_ints([3, 4], &Device::flex());
        let sum =
            Tensor::<1, Int>::from_dispatch(<Dispatch as IntContainerBackend>::int_vec_only(vec![
                first.into_dispatch(),
                second.into_dispatch(),
            ]));
        sum.into_data()
            .assert_eq(&burn::tensor::TensorData::from([4i32, 6]), true);

        let value = Tensor::<1, Int>::from_ints([7, 8], &Device::flex());
        let selected = Tensor::<1, Int>::from_dispatch(
            <Dispatch as IntContainerBackend>::int_option_only(Some(value.into_dispatch())),
        );
        selected
            .into_data()
            .assert_eq(&burn::tensor::TensorData::from([7i32, 8]), true);
    }

    #[derive(ExtensionType)]
    enum Factor<B: Backend> {
        Value(FloatTensor<B>),
        One,
    }

    #[derive(ExtensionType)]
    struct NestedFactor<B: Backend> {
        #[extension_type]
        factor: Factor<B>,
    }

    #[backend_extension(Autodiff, Flex)]
    trait EnumBackend: Backend {
        fn add_factor(
            value: FloatTensor<Self>,
            #[extension_type] factor: Factor<Self>,
        ) -> FloatTensor<Self>;
    }

    impl EnumBackend for Flex {
        fn add_factor(value: FloatTensor<Self>, factor: Factor<Self>) -> FloatTensor<Self> {
            match factor {
                Factor::Value(factor) => Self::float_add(value, factor),
                Factor::One => value,
            }
        }
    }

    impl<B: Backend, C: CheckpointStrategy> EnumBackend for Autodiff<B, C> {
        fn add_factor(value: FloatTensor<Self>, factor: Factor<Self>) -> FloatTensor<Self> {
            match factor {
                Factor::Value(factor) => Self::float_add(value, factor),
                Factor::One => value,
            }
        }
    }

    #[backend_extension(Autodiff, Flex)]
    trait NestedEnumBackend: Backend {
        fn add_nested_factor(
            value: FloatTensor<Self>,
            #[extension_type] factor: NestedFactor<Self>,
        ) -> FloatTensor<Self>;
    }

    impl NestedEnumBackend for Flex {
        fn add_nested_factor(
            value: FloatTensor<Self>,
            factor: NestedFactor<Self>,
        ) -> FloatTensor<Self> {
            match factor.factor {
                Factor::Value(factor) => Self::float_add(value, factor),
                Factor::One => value,
            }
        }
    }

    impl<B: Backend, C: CheckpointStrategy> NestedEnumBackend for Autodiff<B, C> {
        fn add_nested_factor(
            value: FloatTensor<Self>,
            factor: NestedFactor<Self>,
        ) -> FloatTensor<Self> {
            match factor.factor {
                Factor::Value(factor) => Self::float_add(value, factor),
                Factor::One => value,
            }
        }
    }

    #[test]
    fn enum_parameter_graph_survives_derivative_loss() {
        let device = Device::flex().autodiff();
        let weight = Tensor::<1>::from_floats([2.0f32, 3.0], &device).require_grad();
        let input = Tensor::<1>::from_floats([1.0f32, 1.0], &device);
        let transform = {
            let weight = weight.clone();
            burn::tensor::grad(move |x: Tensor<1>| {
                let sum = Tensor::<1>::from_dispatch(<Dispatch as EnumBackend>::add_factor(
                    x.into_dispatch(),
                    Factor::Value(weight.clone().into_dispatch()),
                ));
                (sum.clone() * sum).sum()
            })
        };

        let derivative = transform(input);
        let derivative_data = derivative.clone().try_into_vec_as::<f32>().unwrap();
        let loss = (derivative.clone() * derivative).sum();
        let grads = loss.backward();
        let weight_grad = weight.grad(&grads).expect("weight gradient");

        assert_eq!(derivative_data, [6.0, 8.0]);
        assert_eq!(weight_grad.try_into_vec_as::<f32>().unwrap(), [24.0, 32.0]);
    }

    #[test]
    fn enum_extension_argument_promotes_outer_scoped_capture() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1>::from_floats([2.0f32], &device);
        let outer = |x: Tensor<1>| {
            let scale = x.clone() * 2.0;
            let inner = {
                let scale = scale.clone();
                burn::tensor::grad(move |y: Tensor<1>| {
                    let sum = Tensor::<1>::from_dispatch(<Dispatch as EnumBackend>::add_factor(
                        y.into_dispatch(),
                        Factor::Value(scale.clone().into_dispatch()),
                    ));
                    (sum.clone() * sum).sum()
                })
            };
            inner(x.clone()).sum()
        };

        let second = burn::tensor::grad(outer)(input);

        assert_eq!(second.try_into_vec_as::<f32>().unwrap(), [6.0]);
    }

    #[test]
    fn nested_enum_extension_argument_promotes_outer_scoped_capture() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1>::from_floats([2.0f32], &device);
        let outer = |x: Tensor<1>| {
            let scale = x.clone() * 2.0;
            let inner = {
                let scale = scale.clone();
                burn::tensor::grad(move |y: Tensor<1>| {
                    let sum = Tensor::<1>::from_dispatch(
                        <Dispatch as NestedEnumBackend>::add_nested_factor(
                            y.into_dispatch(),
                            NestedFactor {
                                factor: Factor::Value(scale.clone().into_dispatch()),
                            },
                        ),
                    );
                    (sum.clone() * sum).sum()
                })
            };
            inner(x.clone()).sum()
        };

        let second = burn::tensor::grad(outer)(input);

        assert_eq!(second.try_into_vec_as::<f32>().unwrap(), [6.0]);
    }

    #[test]
    fn enum_tensorless_variant_passes_the_value_through() {
        let device = Device::flex().autodiff();
        let input = Tensor::<1>::from_floats([1.0f32, 2.0], &device);
        let output = Tensor::<1>::from_dispatch(<Dispatch as EnumBackend>::add_factor(
            input.into_dispatch(),
            Factor::One,
        ));

        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [1.0, 2.0]);
    }
}

#[cfg(feature = "external")]
mod external {
    use burn::backend::{Flex, FlexDevice};
    use burn::tensor::{DType, Device, FloatDType, Tensor};

    #[cfg(feature = "autodiff")]
    #[test]
    fn backward_runs_on_the_external_device() {
        let device = Device::external::<Flex>(FlexDevice).unwrap().autodiff();
        let x = Tensor::<1>::from_floats([-2.0, 3.0], &device).require_grad();
        let y = x.clone() * x.clone();
        let grad = x.grad(&y.sum().backward()).unwrap();
        assert_eq!(grad.device(), device);
        assert_eq!(grad.try_into_vec_as::<f32>().unwrap(), [-4.0, 6.0]);
    }

    #[test]
    fn separate_clients_can_transfer_tensors() {
        let first = Device::external::<Flex>(FlexDevice).unwrap();
        let second = Device::external::<Flex>(FlexDevice).unwrap();
        assert_ne!(first, second);
        let x = Tensor::<1>::from_floats([2.0, 7.0], &first);
        let y = Tensor::<1>::from_floats([3.0, -1.0], &second);
        let output = x.clone().to_device(&second) + y;
        assert_eq!(output.device(), second);
        assert_eq!(output.try_into_vec_as::<f32>().unwrap(), [5.0, 6.0]);
        assert_eq!(x.try_into_vec_as::<f32>().unwrap(), [2.0, 7.0]);
    }

    #[cfg(all(feature = "optim", feature = "std", not(target_family = "wasm")))]
    mod optimizer_checkpoints {
        use super::*;
        use burn::module::{Param, ParamId};
        use burn::optim::{AdamConfig, GradientsParams, MultiGradientsParams};

        #[test]
        fn adam_resumes_on_an_external_update_device_without_a_default() {
            // A subprocess keeps the deliberately unusable default local to this test.
            const CHILD: &str = "BURN_TEST_EXTERNAL_ADAM_RESUME_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "external::optimizer_checkpoints::adam_resumes_on_an_external_update_device_without_a_default",
                    ])
                    .env(CHILD, "1")
                    .env("BURN_DEVICE", "invalid")
                    .status()
                    .unwrap();
                assert!(status.success());
                return;
            }

            let first = Device::external::<Flex>(FlexDevice).unwrap();
            let second = Device::external::<Flex>(FlexDevice).unwrap();
            let id = ParamId::new();
            let param = Param::initialized(
                id,
                Tensor::<1>::from_floats([1.], &first.clone().autodiff()),
            );
            let mut uninterrupted = AdamConfig::new().init();
            let param = uninterrupted.step(0.01, param, gradient(id, 2., &first));
            let mut resumed = AdamConfig::new()
                .init()
                .from_bytes(uninterrupted.into_bytes().unwrap())
                .unwrap();

            let multi_grads = || MultiGradientsParams {
                grads: vec![(gradient(id, -1., &first), second.clone())],
            };
            let expected = uninterrupted.step_multi(0.01, param.clone(), multi_grads());
            let actual = resumed.step_multi(0.01, param, multi_grads());
            assert_eq!(actual.val().device(), second);
            actual
                .val()
                .into_data()
                .assert_eq(&expected.val().into_data(), true);
        }

        fn gradient(id: ParamId, value: f32, device: &Device) -> GradientsParams {
            let mut grads = GradientsParams::new();
            grads.register(id, Tensor::<1>::from_floats([value], device));
            grads
        }
    }

    #[test]
    fn threads_can_consume_shared_inputs_on_one_registration() {
        let device = Device::external::<Flex>(FlexDevice).unwrap();
        let input = Tensor::<1>::from_floats([2.0, 3.0], &device);
        let other = input.clone();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let square = scope.spawn(|| {
                start.wait();
                (other.clone() * other).try_into_vec_as::<f32>().unwrap()
            });
            start.wait();
            let doubled = (input.clone() + input).try_into_vec_as::<f32>().unwrap();
            assert_eq!(square.join().unwrap(), [4.0, 9.0]);
            assert_eq!(doubled, [4.0, 6.0]);
        });
    }

    #[test]
    fn quantized_matmul_uses_the_configured_float_dtype() {
        let mut device = Device::external::<Flex>(FlexDevice).unwrap();
        device.configure(FloatDType::F64).unwrap();
        let scheme = device.settings().quantization.scheme;
        // Its square is not exactly representable in the provider's default f32.
        let x = Tensor::<2>::from_floats([[4097.]], &device).quantize_dynamic(&scheme);
        let value = x.clone().dequantize().into_scalar::<f64>();
        let output = x.clone().matmul(x);
        assert_eq!(output.dtype(), DType::F64);
        assert_eq!(output.into_scalar::<f64>(), value * value);
    }
}
