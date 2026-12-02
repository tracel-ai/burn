//! Execute routed operations on a backend provided by the application.

mod executor;

use alloc::{
    boxed::Box,
    collections::BTreeMap,
    string::String,
    sync::{Arc, Weak},
    vec::Vec,
};
use core::fmt;
use hashbrown::HashMap;

use burn_backend::{
    BoolDType, DType, Device, DeviceId, DeviceOps, DeviceSettings, ExecutionError,
    RouterDeviceType, Shape, TensorData,
};
use burn_ir::{GraphBindings, GraphId, IrBackend, OperationIr, TensorId, TensorIr, TensorStatus};
use burn_std::{future::DynFut, sync::Mutex};
use executor::{Executor, LocalExecutor};
use portable_atomic::{AtomicU32, AtomicU64, Ordering};

use crate::{
    CustomOpRegistry, Graph, MultiBackendBridge, RouterChannel, RouterClient, RouterTensor,
};

/// The identity space for external devices in this process is exhausted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExternalDeviceError;

impl fmt::Display for ExternalDeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("The process has allocated all 65,536 external device IDs")
    }
}

impl core::error::Error for ExternalDeviceError {}

static NEXT_DEVICE: AtomicU32 = AtomicU32::new(0);
static DEVICES: Mutex<BTreeMap<u16, Weak<Registration>>> = Mutex::new(BTreeMap::new());

struct Registration {
    index: u16,
    name: String,
    settings: DeviceSettings,
    executor: Box<dyn Executor>,
    next_tensor: AtomicU64,
    graphs: Mutex<HashMap<GraphId, Graph>>,
}

impl Drop for Registration {
    fn drop(&mut self) {
        DEVICES.lock().remove(&self.index);
    }
}

/// A registration of one native device with its own interpreter and extension handlers.
///
/// Clones and tensors created on this device keep its registration alive. Two registrations
/// have independent tensor handles, including when they use the same underlying hardware.
#[derive(Clone)]
pub struct ExternalDevice(Arc<Registration>);

impl ExternalDevice {
    /// Run `B` on `device` with the given custom operation handlers.
    ///
    /// # Errors
    ///
    /// Returns [`ExternalDeviceError`] when the process has used every external device ID.
    pub fn new<B: IrBackend>(
        device: B::Device,
        custom_ops: CustomOpRegistry<B>,
    ) -> Result<Self, ExternalDeviceError> {
        let index = NEXT_DEVICE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                u16::try_from(next).ok().map(|_| next + 1)
            })
            .map_err(|_| ExternalDeviceError)? as u16;
        let inner = Arc::new(Registration {
            index,
            name: B::name(&device),
            settings: burn_backend::get_device_settings::<B>(&device),
            executor: Box::new(LocalExecutor::<B>::new(device, custom_ops)),
            next_tensor: AtomicU64::new(0),
            graphs: Mutex::default(),
        });
        DEVICES.lock().insert(index, Arc::downgrade(&inner));
        Ok(Self(inner))
    }

    fn lookup(index: u16) -> Option<Self> {
        DEVICES.lock().get(&index).and_then(Weak::upgrade).map(Self)
    }
}

impl fmt::Debug for ExternalDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExternalDevice")
            .field("backend", &self.0.name)
            .field("index", &self.0.index)
            .finish()
    }
}

impl PartialEq for ExternalDevice {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ExternalDevice {}

impl Default for ExternalDevice {
    fn default() -> Self {
        panic!("An external device must be constructed with its backend and native device")
    }
}

impl Device for ExternalDevice {
    fn from_id(id: DeviceId) -> Self {
        assert_eq!(
            id.type_id,
            u16::from(RouterDeviceType::External),
            "Expected an external device ID"
        );
        Self::lookup(id.index_id)
            .unwrap_or_else(|| panic!("External device {id:?} is no longer registered"))
    }

    fn to_id(&self) -> DeviceId {
        DeviceId::new(RouterDeviceType::External.into(), self.0.index)
    }
}

impl DeviceOps for ExternalDevice {
    fn defaults(&self) -> DeviceSettings {
        self.0.settings
    }
}

/// Routes tensor operations to the external device that owns their native handles.
#[derive(Clone)]
pub struct ExternalChannel;

impl RouterChannel for ExternalChannel {
    type Device = ExternalDevice;
    type Client = ExternalClient;
    type Bridge = ExternalBridge;

    fn name(device: &ExternalDevice) -> String {
        device.0.name.clone()
    }

    fn client(device: &ExternalDevice) -> ExternalClient {
        Self::init_client(device)
    }

    fn init_client(device: &ExternalDevice) -> ExternalClient {
        ExternalClient {
            device: device.clone(),
        }
    }

    fn get_tensor_handle(tensor: &TensorIr, client: &ExternalClient) -> TensorData {
        burn_backend::read_sync(client.read_tensor_async(tensor.clone()))
            .expect("Failed to read tensor during external device transfer")
    }

    fn register_tensor(
        client: &ExternalClient,
        handle: TensorData,
        _shape: Shape,
        _dtype: DType,
    ) -> RouterTensor<ExternalClient> {
        client.register_tensor_data(handle)
    }
}

/// Transfers tensors between external registrations using host data.
pub struct ExternalBridge;

impl MultiBackendBridge for ExternalBridge {
    type TensorHandle = TensorData;
    type Device = ExternalDevice;

    fn change_backend_float(tensor: TensorData, _: Shape, _: &ExternalDevice) -> TensorData {
        tensor
    }

    fn change_backend_int(tensor: TensorData, _: Shape, _: &ExternalDevice) -> TensorData {
        tensor
    }

    fn change_backend_bool(
        tensor: TensorData,
        _: Shape,
        _: &ExternalDevice,
        dtype: BoolDType,
    ) -> TensorData {
        tensor.convert_dtype(dtype.into())
    }

    fn change_backend_quantized(tensor: TensorData, _: Shape, _: &ExternalDevice) -> TensorData {
        tensor
    }
}

/// The local interpreter serving one external registration.
#[derive(Clone)]
pub struct ExternalClient {
    device: ExternalDevice,
}

impl ExternalClient {
    fn registration(&self) -> &Registration {
        &self.device.0
    }

    fn executor(&self) -> &dyn Executor {
        self.registration().executor.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_backend::{ops::FloatTensorOps, read_sync};
    use burn_flex::Flex;

    type External = crate::BackendRouter<ExternalChannel>;

    fn device() -> ExternalDevice {
        ExternalDevice::new::<Flex>(Default::default(), CustomOpRegistry::new()).unwrap()
    }

    #[test]
    fn live_tensors_own_the_registration() {
        let device = device();
        let id = device.to_id();
        let tensor = External::float_from_data(TensorData::from([3.0f32]), &device);
        drop(device);
        assert_eq!(ExternalDevice::from_id(id), tensor.client.device());
        drop(tensor);
        assert!(ExternalDevice::lookup(id.index_id).is_none());
    }

    #[test]
    fn shared_input_survives_a_competing_final_use_before_submission() {
        let device = device();
        let client = ExternalChannel::client(&device);
        let tensor = client.register_tensor_data(TensorData::from([2.0f32]));
        let pending = tensor.clone().into_ir();
        let final_use = tensor.into_ir();
        let data = TensorData::from([2.0f32]);
        read_sync(client.read_tensor_async(final_use))
            .unwrap()
            .assert_eq(&data, true);
        read_sync(client.read_tensor_async(pending))
            .unwrap()
            .assert_eq(&data, true);
    }

    #[test]
    fn graph_replay_rebinds_inputs_scalars_and_outputs() {
        use burn_ir::{NumericOperationIr, ScalarIr, ScalarOpIr};

        let device = device();
        let client = ExternalChannel::client(&device);
        let mut lhs = TensorIr::uninit(TensorId::new(0), Shape::from([0]), DType::F32);
        lhs.status = TensorStatus::ReadWrite;
        let out = TensorIr::uninit(TensorId::new(1), Shape::from([0]), DType::F32);
        let op = OperationIr::NumericFloat(
            DType::F32,
            NumericOperationIr::MulScalar(ScalarOpIr {
                lhs: lhs.clone(),
                rhs: ScalarIr::UInt(0),
                out: out.clone(),
            }),
        );
        let run = |input: [f32; 2], scalar: f64, graph: Option<OperationIr>| {
            let input = client
                .register_tensor_data(TensorData::from(input))
                .into_ir();
            let output = client.create_empty_handle();
            let bindings = GraphBindings {
                tensors: alloc::vec![(lhs.id, input.id), (out.id, output)],
                shapes: alloc::vec![2],
                scalars: alloc::vec![ScalarIr::Float(scalar)],
                ranges: Vec::new(),
            };
            match graph {
                Some(op) => {
                    client.register_and_execute_graph(GraphId(7), alloc::vec![op], bindings)
                }
                None => client.execute_graph(GraphId(7), bindings),
            }
            RouterTensor::new(output, Shape::from([2]), DType::F32, client.clone())
        };

        let first = run([2., 4.], 3., Some(op));
        let second = run([5., 3.], -2., None);
        for (tensor, expected) in [(first, [6.0f32, 12.]), (second, [-10., -6.])] {
            read_sync(External::float_into_data(tensor))
                .unwrap()
                .assert_eq(&TensorData::from(expected), true);
        }
    }

    #[test]
    #[should_panic(expected = "different device registrations")]
    fn mixed_external_inputs_are_rejected_before_backend_execution() {
        let a = device();
        let b = device();
        let lhs = External::float_from_data(TensorData::from([2.0f32]), &a);
        let rhs = External::float_from_data(TensorData::from([8.0f32]), &b);
        External::float_add(lhs, rhs);
    }
}
