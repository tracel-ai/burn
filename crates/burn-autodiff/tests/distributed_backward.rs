#![cfg(feature = "std")]

use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_backend::{
    TensorData,
    distributed::{DistributedConfig, DistributedOps, ReduceOperation},
    ops::FloatTensorOps,
};
use burn_flex::{Flex, FlexDevice};

#[derive(Debug)]
struct CloseAfterSubmit;

impl Backward<Flex, 1> for CloseAfterSubmit {
    type State = ();

    fn backward(self, ops: Ops<(), 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        let grad = grads.consume::<Flex>(&ops.node);
        grads.register::<Flex>(ops.parents[0].as_ref().unwrap().id, grad);
        Flex::close_communication_server(&FlexDevice);
    }
}

#[test]
#[should_panic(
    expected = "Distributed backward ended before all submitted gradients were returned"
)]
fn closing_the_group_with_a_pending_gradient_fails_backward() {
    // Only one rank runs backward, so the server cannot reduce its gradient before closing.
    Flex::start_communication_server(
        &[FlexDevice, FlexDevice],
        DistributedConfig {
            all_reduce_op: ReduceOperation::Sum,
        },
    );
    let param = Autodiff::<Flex>::float_from_data(TensorData::from([2.0f32]), &FlexDevice)
        .require_grad()
        .grad_distributed(Default::default());
    let OpsKind::Tracked(prep) = CloseAfterSubmit
        .prepare::<NoCheckpointing>([param.node()])
        .compute_bound()
        .stateful()
    else {
        unreachable!();
    };
    let loss = prep.finish((), param.primitive().clone());
    loss.backward();
}
