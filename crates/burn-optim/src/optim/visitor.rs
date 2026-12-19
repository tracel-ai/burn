use burn_core as burn;

use super::GradientsParams;
use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::tensor::{Device, Gradients, Tensor};
use core::marker::PhantomData;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

#[derive(new)]
pub struct GradientsParamsConverter<'a, M: Module> {
    grads: &'a mut Gradients,
    grads_params: &'a mut GradientsParams,
    phatom: PhantomData<M>,
    filter: Option<Vec<ParamId>>,
}

#[derive(new)]
pub struct GradientsParamsChangeDevice<'a, M: Module> {
    device: &'a Device,
    grads: &'a mut GradientsParams,
    phatom: PhantomData<M>,
}

impl<M> ModuleVisitor for GradientsParamsConverter<'_, M>
where
    M: Module,
{
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(filter) = self.filter.as_ref()
            && !filter.contains(&param.id)
        {
            return;
        }

        // Prevents `grad_remove` from panicking if one of the tensor is not autodiff.
        if !param.is_require_grad() {
            return;
        }

        let Some(grad) = param.val().grad_remove(self.grads) else {
            return;
        };

        // Occurrences of a shared parameter can hold separate graph leaves, e.g. after the module
        // is moved to a device, so each holds part of the gradient.
        let grad = match self.grads_params.remove::<D>(param.id) {
            Some(previous) => previous.add(grad),
            None => grad,
        };
        self.grads_params.register(param.id, grad);
    }
}

impl<M> ModuleVisitor for GradientsParamsChangeDevice<'_, M>
where
    M: Module,
{
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(grad) = self.grads.remove::<D>(param.id) else {
            return;
        };

        self.grads
            .register::<D>(param.id, grad.to_device(self.device));
    }
}
