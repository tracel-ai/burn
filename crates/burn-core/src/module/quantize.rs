use alloc::{
    string::{String, ToString},
    vec::Vec,
};

use burn_tensor::{
    DType, Tensor,
    quantization::{Calibration, QuantScheme, compute_q_params, compute_range},
};

use crate::module::{ModuleMapper, Param, ParamGroup};

/// Describes how to quantize a module.
pub struct Quantizer {
    path: Vec<String>,
    /// The calibration method used in quantization.
    pub calibration: Calibration,
    /// The quantization scheme.
    pub scheme: QuantScheme,
    /// The parameter group to quantize.
    pub group: ParamGroup,
}

impl Quantizer {
    /// Create a new [Quantizer].
    pub fn new(calibration: Calibration, scheme: QuantScheme) -> Self {
        Self {
            path: alloc::vec![],
            calibration,
            scheme,
            group: ParamGroup::all(),
        }
    }

    /// Set the parameter group to quantize.
    pub fn set_param_group(&mut self, group: ParamGroup) {
        self.group = group
    }

    pub(crate) fn map_float_at_path<const D: usize>(
        &self,
        param: Param<Tensor<D>>,
        path: &str,
    ) -> Param<Tensor<D>> {
        if self.group.matches(&param.id, Some(path)) {
            return param.map(|tensor| self.quantize(tensor));
        }

        param
    }
}

impl Quantizer {
    /// `tensor` under the scheme: calibrated where it is float; where it is quantized already, by
    /// [`Tensor::quantize_dynamic`], which keeps its codes wherever the two schemes allow, its
    /// scales being the calibration it was published with.
    fn quantize<const D: usize>(&self, tensor: Tensor<D>) -> Tensor<D> {
        match tensor.dtype() {
            DType::QFloat(_) => tensor.quantize_dynamic(&self.scheme),
            _ => {
                let range = compute_range(&self.scheme, &tensor, &self.calibration);
                let qparams = compute_q_params(&self.scheme, range);
                tensor.quantize(&self.scheme, qparams)
            }
        }
    }
}

impl ModuleMapper for Quantizer {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let path = self.path.join(".");
        self.map_float_at_path(param, &path)
    }
}

#[cfg(test)]
mod tests {
    use crate::module::{Module, ParamGroup, Quantizer};
    use crate::tensor::DType;
    use crate::test_device;
    use crate::test_utils::SimpleLinear;
    use alloc::{vec, vec::Vec};
    use burn_tensor::{
        Device, Tensor, TensorData, Tolerance,
        quantization::{
            BlockScale, Calibration, QuantScheme, QuantStore, QuantValue, QuantizedBytes,
            ScaleDtype,
        },
    };

    /// Per-tensor Q8 symmetric scheme used across these tests.
    fn test_scheme(device: &Device) -> QuantScheme {
        device
            .settings()
            .quantization
            .scheme
            .with_value(QuantValue::Q8S)
    }

    /// Whether a tensor currently holds quantized (`QFloat`) data.
    fn is_quantized<const D: usize>(tensor: &Tensor<D>) -> bool {
        matches!(tensor.dtype(), DType::QFloat(_))
    }

    #[test]
    fn should_quantize_module() {
        let device = test_device();
        let module = SimpleLinear::new(32, 32, &device);
        let scheme = test_scheme(&device);

        let result = module.weight.val();

        let calibration = Calibration::MinMax;
        let mut quantizer = Quantizer::new(calibration, scheme);
        let q_module = module.quantize_weights(&mut quantizer);
        let q_result = q_module.weight.val().dequantize();

        result
            .into_data()
            .assert_approx_eq::<f32>(&q_result.into_data(), Tolerance::permissive());
    }

    #[test]
    fn should_quantize_only_group() {
        let device = test_device();
        let module = SimpleLinear::new(32, 32, &device);
        let scheme = test_scheme(&device);

        let weight_ref = module.weight.val();

        let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
        let q_module =
            module.quantize_weights_group(&mut quantizer, ParamGroup::from_path("weight"));

        // Only the weight (the group) is quantized; the bias is left untouched.
        assert!(is_quantized(&q_module.weight.val()));
        let bias = q_module.bias.clone().expect("bias should be present");
        assert!(!is_quantized(&bias.val()));

        // The quantized weight still approximates the original values.
        weight_ref.into_data().assert_approx_eq::<f32>(
            &q_module.weight.val().dequantize().into_data(),
            Tolerance::permissive(),
        );
    }

    #[test]
    fn should_quantize_all_when_no_group() {
        let device = test_device();
        let module = SimpleLinear::new(32, 32, &device);
        let scheme = test_scheme(&device);

        let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
        let q_module = module.quantize_weights(&mut quantizer);

        // Without a group every float parameter is quantized.
        assert!(is_quantized(&q_module.weight.val()));
        assert!(is_quantized(&q_module.bias.clone().unwrap().val()));
    }

    /// MXFP4 as a release publishes it: `e2m1` under `ue8m0` blocks of 32.
    fn published_mxfp4() -> QuantScheme {
        QuantScheme::new(QuantValue::E2M1, QuantStore::PackedU32(0))
            .with_levels([BlockScale::per_block([32], ScaleDtype::UE8M0)])
    }

    /// A `[rows, 64]` weight under [`published_mxfp4`]: every code, a block scale `2^e` each,
    /// `e` running from `top` down by 3 a block.
    fn published_weight(rows: usize, top: i32, device: &Device) -> Tensor<2> {
        let codes: Vec<i8> = (0..rows * 64).map(|i| (i % 16) as i8).collect();
        let scales: Vec<f32> = (0..rows * 2)
            .map(|block| 2f32.powi(top - 3 * block as i32))
            .collect();
        let bytes = QuantizedBytes::new(codes, [rows, 64], published_mxfp4(), &scales, None);
        let data =
            TensorData::from_bytes(bytes.bytes, [rows, 64], DType::QFloat(published_mxfp4()));
        Tensor::from_data(data, device)
    }

    #[test]
    fn a_published_weight_moves_to_a_row_level_exactly() {
        let device = test_device();
        let weight = published_weight(3, 4, &device);
        let values = weight.clone().dequantize().into_data();

        let moved = weight.quantize_dynamic(&QuantScheme::mxfp4_row_factored());

        assert_eq!(
            moved.dtype(),
            DType::QFloat(QuantScheme::mxfp4_row_factored())
        );
        moved.dequantize().into_data().assert_eq(&values, true);
    }

    #[test]
    fn a_quantizer_keeps_a_published_weight_exact() {
        let device = test_device();
        let mut module = SimpleLinear::new(64, 3, &device);
        module.weight = module.weight.map(|_| published_weight(3, 4, &device));
        let values = module.weight.val().dequantize().into_data();

        let mut quantizer = Quantizer::new(Calibration::MinMax, QuantScheme::mxfp4_row_factored());
        let q_module =
            module.quantize_weights_group(&mut quantizer, ParamGroup::from_path("weight"));

        q_module
            .weight
            .val()
            .dequantize()
            .into_data()
            .assert_eq(&values, true);
    }

    #[test]
    fn published_weights_join_along_their_rows_exactly() {
        let device = test_device();
        let (top, bottom) = (
            published_weight(2, 6, &device),
            published_weight(3, -2, &device),
        );
        let values = Tensor::cat(
            vec![top.clone().dequantize(), bottom.clone().dequantize()],
            0,
        )
        .into_data();

        let joined = Tensor::cat(vec![top, bottom], 0);

        assert_eq!(joined.dtype(), DType::QFloat(published_mxfp4()));
        joined.dequantize().into_data().assert_eq(&values, true);
    }
}
