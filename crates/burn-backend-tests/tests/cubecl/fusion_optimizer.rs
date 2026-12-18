use burn_core::module::Param;
use burn_cubecl_fusion::inspect::{TraceWrites, inspect_trace_writes};
use burn_fusion::inspect::FusionInspector;
use burn_ir::{FloatOperationIr, OperationIr};
use burn_optim::{
    AdaGradConfig, AdamConfig, AdamWConfig, GradientsParams, LionConfig, ModuleOptimizer,
    OptimizerPrecision, SgdConfig, decay::WeightDecayConfig, momentum::MomentumConfig,
};
use burn_tensor::{
    DType, Device, FloatDType, StreamId, Tensor, TensorData,
    quantization::{BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype},
};

#[test]
fn independent_updates_keep_quantized_state_local() {
    let device = Device::default();
    let scheme = QuantScheme::new(QuantValue::Q8S, QuantStore::PackedU32(0))
        .with_levels([BlockScale::per_block([128], ScaleDtype::F32)]);
    // Two moments each bind old and new codes and scales. Allow room for
    // the gradient, master input, both weight outputs and metadata.
    if !device.supports_dtype(DType::QFloat(scheme))
        || !device.supports_dtype(DType::F16)
        || device.capabilities().is_some_and(|caps| {
            let hw = &caps.properties.hardware;
            hw.max_bindings < 13 || hw.max_units_per_cube.min(hw.max_cube_dim.0) < 32
        })
    {
        return;
    }
    let precision = OptimizerPrecision::new(FloatDType::F32)
        .with_state_storage(scheme)
        .with_master_weights();
    let check = |optimizer, parameters, moments| {
        let stream = StreamId::allocate();
        stream.executes(|| check_updates(&device, stream, optimizer, parameters, moments));
    };
    let adam = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(5e-5)))
        .build();
    let sgd = SgdConfig::new()
        .with_momentum(Some(MomentumConfig::new()))
        .build();
    let adamw = AdamWConfig::new().build();
    let adagrad = AdaGradConfig::new().build();
    let lion = LionConfig::new().build();

    check(ModuleOptimizer::with_precision(adam, precision), 2, 2);
    check(ModuleOptimizer::with_precision(adamw, precision), 8, 2);
    check(ModuleOptimizer::with_precision(sgd, precision), 8, 1);
    check(ModuleOptimizer::with_precision(adagrad, precision), 8, 1);
    check(ModuleOptimizer::with_precision(lion, precision), 8, 1);
}

fn check_updates(
    device: &Device,
    stream: StreamId,
    mut optimizer: ModuleOptimizer,
    parameters: usize,
    moments: usize,
) {
    let data = |value: f32| TensorData::new(vec![value; 128 * 128], [128, 128]);
    let autodiff = device.clone().autodiff();
    let mut model: Vec<_> = (0..parameters)
        .map(|_| Param::from_tensor(Tensor::<2>::from_data(data(0.), (&autodiff, DType::F16))))
        .collect();
    let sign = |index: usize| if index.is_multiple_of(2) { 1.0 } else { -1.0 };
    for step in 0..3 {
        let mut grads = GradientsParams::new();
        for (index, param) in model.iter().enumerate() {
            let grad = data(sign(index) * (step + 1) as f32);
            grads.register(param.id, Tensor::<2>::from_data(grad, (device, DType::F16)));
        }
        device.sync().unwrap();
        let inspector = FusionInspector::install(stream);
        let writes = inspect_trace_writes(stream);
        model = optimizer.step(0.001, model, grads);
        device.sync().unwrap();

        let reports = inspector.drain();
        for block in reports.iter().flat_map(|report| &report.blocks) {
            if block
                .operations
                .iter()
                .all(|op| matches!(op, OperationIr::Drop(_)))
            {
                continue;
            }
            assert_eq!(block.fuser_name(), Some("Quantize"), "{block:#?}");
            let mut reads = 0;
            let mut stores = 0;
            for op in &block.operations {
                match op {
                    OperationIr::Float(_, FloatOperationIr::Dequantize(_)) => reads += 1,
                    OperationIr::Float(_, FloatOperationIr::Quantize(_)) => stores += 1,
                    _ => (),
                }
            }
            assert_eq!(reads, if step == 0 { 0 } else { moments });
            assert_eq!(stores, moments);
        }
        // Only the master and model weight may leave each packed launch as floats.
        let launches = writes();
        assert_eq!(launches.len(), parameters);
        assert!(
            launches.iter().all(|w| *w == TraceWrites::External(2)),
            "{launches:?}"
        );
    }
    for (index, param) in model.iter().enumerate() {
        assert!(
            param
                .val()
                .into_data()
                .iter::<f32>()
                .all(|x| x.is_finite() && x * sign(index) < 0.)
        );
    }
}
