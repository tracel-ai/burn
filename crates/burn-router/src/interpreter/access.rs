use super::InterpreterContext;
use burn_backend::{TensorPrimitive, quantization::QuantizationParametersPrimitive};
use burn_ir::{BackendIr, Handle, HandleContainer, QuantizationParametersIr, TensorId, TensorIr};

macro_rules! tensor_access {
    ($get:ident, $register:ident, $primitive:ty) => {
        #[inline]
        fn $get<T: BackendIr<Handle = B::Handle>>(&mut self, tensor: &TensorIr) -> $primitive {
            self.access(|handles| handles.$get::<T>(tensor))
        }

        #[inline]
        fn $register<T: BackendIr<Handle = B::Handle>>(
            &mut self,
            id: &TensorId,
            value: $primitive,
        ) {
            self.access(|handles| handles.$register::<T>(id, value))
        }
    };
}

/// Resolves native inputs and publishes outputs for one interpreter.
///
/// # Assumptions
/// The caller orders dependent operations so that each producer publishes its outputs before a
/// consumer checks its inputs. Built-in operations may take several accesses to read and write.
///
/// # Guarantees
/// Every access borrows the same handle table exclusively for the duration of its closure.
/// Built-in operations execute between accesses. Custom handlers borrow the table for their call.
pub(crate) trait InterpreterAccess<B: BackendIr> {
    fn access<T>(&mut self, f: impl FnOnce(&mut HandleContainer<B::Handle>) -> T) -> T;

    tensor_access!(
        get_bool_tensor,
        register_bool_tensor,
        T::BoolTensorPrimitive
    );
    tensor_access!(get_int_tensor, register_int_tensor, T::IntTensorPrimitive);
    tensor_access!(
        get_float_tensor,
        register_float_tensor,
        T::FloatTensorPrimitive
    );
    tensor_access!(
        get_quantized_tensor,
        register_quantized_tensor,
        T::QuantizedTensorPrimitive
    );
    tensor_access!(
        get_float_primitive,
        register_float_primitive,
        TensorPrimitive<T>
    );

    fn get_quantization_parameters<T: BackendIr<Handle = B::Handle>>(
        &mut self,
        params: &QuantizationParametersIr,
    ) -> QuantizationParametersPrimitive<T> {
        self.access(|handles| handles.get_quantization_parameters::<T>(params))
    }

    fn remove_handle(&mut self, id: TensorId) -> Option<Handle<B::Handle>> {
        self.access(|handles| handles.remove_handle(id))
    }
}

impl<B: BackendIr> InterpreterAccess<B> for InterpreterContext<B> {
    #[inline]
    fn access<T>(&mut self, f: impl FnOnce(&mut HandleContainer<B::Handle>) -> T) -> T {
        f(&mut self.handles)
    }
}

#[cfg(feature = "external")]
impl<B: BackendIr> InterpreterAccess<B> for &burn_std::sync::Mutex<HandleContainer<B::Handle>> {
    #[inline]
    fn access<T>(&mut self, f: impl FnOnce(&mut HandleContainer<B::Handle>) -> T) -> T {
        f(&mut self.lock())
    }
}
