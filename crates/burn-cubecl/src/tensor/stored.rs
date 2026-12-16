//! A tensor as `cubek` compositional operations read it: bound as a [`PlainTensor`].

use super::CubeTensor;
use burn_backend::cubecl::dtype_to_storage_type;
use cubek::std::tensor::PlainTensor;

impl CubeTensor {
    /// This tensor bound as its values, at the element they are stored in.
    pub fn plain(self) -> PlainTensor {
        let elem = dtype_to_storage_type(self.dtype);
        PlainTensor::new(self.stored_binding(), elem)
    }
}
