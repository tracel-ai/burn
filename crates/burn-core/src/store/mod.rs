//! Minimal, non-generic record system for saving and loading module parameters.
//!
//! A [`ModuleRecord`](crate::store::ModuleRecord) holds a module's parameters (path +
//! [`ParamId`](crate::module::ParamId) + [`TensorData`](crate::tensor::TensorData)) and
//! serializes them with the [burnpack](burn_pack) format. It is produced and applied through the
//! [`Module`](crate::module::Module) trait itself ([`Module::into_record`](crate::module::Module::into_record) /
//! [`Module::load_record`](crate::module::Module::load_record)).
//!
//! Traversal uses a
//! [`ModuleVisitor`](crate::module::ModuleVisitor) / [`ModuleMapper`](crate::module::ModuleMapper)
//! keyed by parameter path. [`Module::into_record_group`](crate::module::Module::into_record_group)
//! selects parameters using a [`ParamGroup`](crate::module::ParamGroup).
//! The richer snapshot/import tooling (key remapping, PyTorch/SafeTensors adapters,
//! cross-framework stores) lives in the `burn-store` crate.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use hashbrown::{HashMap, HashSet};

use crate::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamGroup, ParamId};
use crate::tensor::{Bool, DType, Device, Float, Int, Shape, Tensor, TensorData, kind::Basic};

use burn_pack::{Reader, Writer};

/// Controls how a parameter's dtype is resolved when loading a [`ModuleRecord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DTypePolicy {
    /// The module parameter adopts the record's dtype (data is loaded verbatim). Default.
    #[default]
    FromRecord,
    /// The record's data is cast to the module parameter's current dtype on load.
    ///
    /// Note this materializes each target parameter to read its dtype.
    CastToModule,
}

/// Error returned by [`ModuleRecord`] operations and [`Module`] apply operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    /// An I/O or format error occurred while reading or writing the record.
    Io(String),
    /// Validation failed while changing tensor paths or applying the record.
    Validation(String),
}

impl core::fmt::Display for RecordError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RecordError::Io(msg) => write!(f, "Record I/O error: {msg}"),
            RecordError::Validation(msg) => write!(f, "Record validation error: {msg}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for RecordError {}

impl From<burn_pack::Error> for RecordError {
    fn from(err: burn_pack::Error) -> Self {
        RecordError::Io(err.to_string())
    }
}

/// A single recorded tensor: its module path, parameter id, and data.
#[derive(Clone)]
struct RecordTensor {
    path: String,
    id: ParamId,
    data: TensorData,
}

/// A non-generic record holding a module's parameters.
///
/// Obtain one from a module with [`Module::into_record`], then either save it
/// (`save` with `std` enabled / [`into_bytes`](ModuleRecord::into_bytes)) or apply it back with
/// [`Module::load_record`]. Load-time behavior is
/// configured with the builder methods; they are ignored when saving.
///
/// The record preserves the dtypes of the collected tensors.
/// [`with_dtype_policy`](Self::with_dtype_policy) only affects loading; it does not cast saved data.
#[derive(Clone)]
pub struct ModuleRecord {
    tensors: Vec<RecordTensor>,
    dtype_policy: DTypePolicy,
    allow_partial: bool,
    allow_unused: bool,
    validate: bool,
}

impl core::fmt::Debug for ModuleRecord {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ModuleRecord")
            .field("num_tensors", &self.tensors.len())
            .field("dtype_policy", &self.dtype_policy)
            .field("allow_partial", &self.allow_partial)
            .field("allow_unused", &self.allow_unused)
            .field("validate", &self.validate)
            .finish()
    }
}

impl ModuleRecord {
    fn from_tensors(tensors: Vec<RecordTensor>) -> Self {
        Self {
            tensors,
            dtype_policy: DTypePolicy::default(),
            allow_partial: false,
            allow_unused: false,
            validate: true,
        }
    }

    /// The number of tensors in the record.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the record holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Iterate over the parameter paths stored in the record.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|tensor| tensor.path.as_str())
    }

    /// Remove a dot-separated path prefix from each matching parameter path.
    ///
    /// For example, removing `"Small"` changes `"Small.weight"` to `"weight"`, while
    /// `"SmallExtra.weight"` is unchanged. A path equal to the prefix becomes the root path
    /// (the empty string). An empty prefix leaves the record unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError::Validation`] if two parameters would have the same path.
    pub fn strip_path_prefix(mut self, prefix: &str) -> Result<Self, RecordError> {
        if prefix.is_empty() {
            return Ok(self);
        }

        for tensor in &mut self.tensors {
            if tensor.path == prefix {
                tensor.path.clear();
            } else if let Some(suffix) = tensor.path.strip_prefix(prefix)
                && suffix.starts_with('.')
            {
                tensor.path.replace_range(..prefix.len() + 1, "");
            }
        }

        let mut names = HashSet::with_capacity(self.len());
        for name in self.names() {
            if !names.insert(name) {
                return Err(RecordError::Validation(format!(
                    "Duplicate tensor path {name:?} after removing prefix {prefix:?}"
                )));
            }
        }
        drop(names);

        Ok(self)
    }

    /// Set the dtype policy used when loading into a module.
    pub fn with_dtype_policy(mut self, policy: DTypePolicy) -> Self {
        self.dtype_policy = policy;
        self
    }

    /// Cast the record's data to the module parameter dtypes on load.
    ///
    /// Sugar for [`with_dtype_policy(DTypePolicy::CastToModule)`](ModuleRecord::with_dtype_policy).
    pub fn cast_to_module_dtype(self) -> Self {
        self.with_dtype_policy(DTypePolicy::CastToModule)
    }

    /// Allow loading even when some module parameters are absent from the record.
    ///
    /// Disabled by default. Missing parameters are left unchanged when enabled. This setting is
    /// independent of [`validate`](Self::validate) and [`allow_unused`](Self::allow_unused).
    /// Use it for a record taken with [`Module::into_record_group`], which holds nothing for
    /// parameters outside the selected group.
    pub fn allow_partial(mut self, allow: bool) -> Self {
        self.allow_partial = allow;
        self
    }

    /// Allow record tensors that do not match any module parameter.
    ///
    /// Disabled by default. Unmatched record tensors are ignored when enabled. This setting is
    /// independent of [`validate`](Self::validate) and [`allow_partial`](Self::allow_partial).
    pub fn allow_unused(mut self, allow: bool) -> Self {
        self.allow_unused = allow;
        self
    }

    /// Check for shape mismatches while loading. Enabled by default.
    ///
    /// When disabled, shape-mismatched parameters are left unchanged. Missing and unused tensors
    /// are still checked independently, according to [`allow_partial`](Self::allow_partial) and
    /// [`allow_unused`](Self::allow_unused).
    pub fn validate(mut self, validate: bool) -> Self {
        self.validate = validate;
        self
    }

    /// Serialize the record to an in-memory burnpack byte buffer.
    pub fn into_bytes(self) -> Result<crate::tensor::Bytes, RecordError> {
        Ok(Writer::new(self.pack_tensors()).into_bytes()?)
    }

    /// Reconstruct a record from an in-memory burnpack byte buffer.
    pub fn from_bytes(bytes: crate::tensor::Bytes) -> Result<Self, RecordError> {
        Self::from_reader(Reader::from_bytes(bytes)?)
    }

    /// Save the record to a burnpack file on disk.
    #[cfg(feature = "std")]
    pub fn save<P: AsRef<std::path::Path>>(self, path: P) -> Result<(), RecordError> {
        Writer::new(self.pack_tensors()).write_to_file(path)?;
        Ok(())
    }

    /// Load a record from a burnpack file on disk.
    #[cfg(feature = "std")]
    pub fn load<P: AsRef<std::path::Path>>(path: P) -> Result<Self, RecordError> {
        Self::from_reader(Reader::from_file(path)?)
    }

    fn pack_tensors(self) -> Vec<burn_pack::Tensor> {
        self.tensors
            .into_iter()
            .map(|t| {
                let (bytes, shape, dtype) = t.data.into_parts();
                burn_pack::Tensor::new(t.path, dtype, shape, Some(t.id.val()), bytes)
            })
            .collect()
    }

    fn from_reader(reader: Reader) -> Result<Self, RecordError> {
        let tensors = reader
            .into_tensors()?
            .into_iter()
            .map(|t| {
                // Infallible for reader-produced tensors, which are always resident.
                let (path, dtype, shape, param_id, bytes) = t.into_parts()?;
                Ok(RecordTensor {
                    path,
                    id: param_id.map(ParamId::from).unwrap_or_else(ParamId::new),
                    data: TensorData::from_bytes(bytes, shape, dtype),
                })
            })
            .collect::<Result<Vec<_>, RecordError>>()?;
        Ok(Self::from_tensors(tensors))
    }

    /// Collect a module's parameters into a [`ModuleRecord`].
    ///
    /// Backs [`Module::into_record`](crate::module::Module::into_record).
    pub(crate) fn from_module<M: Module>(module: M, group: Option<ParamGroup>) -> Self {
        let mut collector = Collector {
            group,
            ..Default::default()
        };
        module.visit(&mut collector);
        ModuleRecord::from_tensors(collector.tensors)
    }

    /// Apply this record to a module, returning the loaded module.
    ///
    /// Honors the record's [`DTypePolicy`], [`validate`](Self::validate),
    /// [`allow_partial`](Self::allow_partial), and [`allow_unused`](Self::allow_unused) settings. Backs
    /// [`Module::try_load_record`](crate::module::Module::try_load_record).
    pub(crate) fn apply<M: Module>(self, module: M) -> Result<M, RecordError> {
        let validate = self.validate;
        let allow_partial = self.allow_partial;
        let allow_unused = self.allow_unused;

        let mut mapper = ModuleRecordMapper::new(self);
        let module = module.map(&mut mapper);

        if validate && !mapper.errors.is_empty() {
            return Err(RecordError::Validation(format!(
                "Apply errors: {:?}",
                mapper.errors
            )));
        }
        if !allow_partial && !mapper.missing.is_empty() {
            return Err(RecordError::Validation(format!(
                "Missing tensors: {:?}",
                mapper.missing
            )));
        }
        if !allow_unused && !mapper.unused().is_empty() {
            return Err(RecordError::Validation(format!(
                "Unused tensors: {:?}",
                mapper.unused()
            )));
        }

        Ok(module)
    }
}

/// Visitor that collects a module's parameters as [`RecordTensor`]s, keyed by module path.
///
/// A [`ParamGroup`] narrows what is collected: a parameter the group does not
/// match is skipped before its data is read, so a record of one group never
/// materializes the rest of the module.
#[derive(Default)]
struct Collector {
    path: Vec<String>,
    group: Option<ParamGroup>,
    tensors: Vec<RecordTensor>,
}

impl Collector {
    fn record(&mut self, id: ParamId, data: impl FnOnce() -> TensorData) {
        let path = self.path.join(".");
        if let Some(group) = &self.group
            && !group.matches(&id, Some(&path))
        {
            return;
        }

        self.tensors.push(RecordTensor {
            path,
            id,
            data: data(),
        });
    }
}

impl ModuleVisitor for Collector {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    // Record the `on_save` form: it is what the load side validates against and
    // un-maps with `on_load`. Recording `val()` breaks any param whose mapper
    // changes the shape (a `Col`-layout `Linear` weight).
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.record(param.id, || param.transform_for_save().val().into_data());
    }

    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<D, Int>>) {
        self.record(param.id, || param.transform_for_save().val().into_data());
    }

    fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<D, Bool>>) {
        self.record(param.id, || param.transform_for_save().val().into_data());
    }
}

/// Mapper that loads recorded tensors back onto matching parameters by module path,
/// restoring the persisted [`ParamId`] so optimizer state (keyed by id) survives
/// save/load cycles.
struct ModuleRecordMapper {
    path: Vec<String>,
    /// Map from module path to (persisted ParamId, tensor data).
    tensors: HashMap<String, (ParamId, TensorData)>,
    dtype_policy: DTypePolicy,
    missing: Vec<String>,
    errors: Vec<String>,
}

impl ModuleRecordMapper {
    fn new(record: ModuleRecord) -> Self {
        let tensors = record
            .tensors
            .into_iter()
            .map(|t| (t.path, (t.id, t.data)))
            .collect();
        Self {
            path: Vec::new(),
            tensors,
            dtype_policy: record.dtype_policy,
            missing: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// The recorded tensors no parameter matched — what is left once the traversal has taken
    /// every hit out. Sorted, so a message naming them reads the same twice.
    fn unused(&self) -> Vec<&str> {
        let mut unused: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        unused.sort_unstable();
        unused
    }

    /// Look up the recorded tensor for the current path and build the tensor to load,
    /// or `None` (recording it as missing / errored) to leave the parameter unchanged.
    ///
    /// Returns the tensor and the persisted [`ParamId`] on a hit.
    ///
    /// `module_dtype` is only evaluated on a hit under [`DTypePolicy::CastToModule`], so a
    /// missing parameter never materializes its current value just to read a dtype.
    fn take<const D: usize, K: Basic>(
        &mut self,
        device: &Device,
        target_shape: Shape,
        module_dtype: impl FnOnce() -> DType,
    ) -> Option<(Tensor<D, K>, ParamId)> {
        let path = self.path.join(".");
        let (id, data) = match self.tensors.remove_entry(&path) {
            Some(entry) => entry.1,
            None => {
                self.missing.push(path);
                return None;
            }
        };

        // Resolve the dtype to load with (CastToModule casts to the module's dtype).
        let dtype = match self.dtype_policy {
            DTypePolicy::FromRecord => data.dtype(),
            DTypePolicy::CastToModule => module_dtype(),
        };

        if *data.shape() != target_shape {
            self.errors.push(format!(
                "{path}: shape mismatch, expected {:?} but record has {:?}",
                target_shape,
                data.shape()
            ));
            return None;
        }

        Some((Tensor::from_data(data, (device, dtype)), id))
    }
}

/// Generate a `ModuleMapper::map_*` method for one tensor kind. The three kinds differ only
/// in the tensor type, so the body — collect identity, look the tensor up, load on a hit — is
/// shared here.
macro_rules! map_kind {
    ($method:ident, $kind:ty) => {
        fn $method<const D: usize>(
            &mut self,
            param: Param<Tensor<D, $kind>>,
        ) -> Param<Tensor<D, $kind>> {
            let device = param.lazy_device();
            let shape = param.lazy_shape();
            match self.take(&device, shape, || param.val().dtype()) {
                Some((tensor, record_id)) => param.transform_for_load(tensor, record_id),
                None => param,
            }
        }
    };
}

impl ModuleMapper for ModuleRecordMapper {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    map_kind!(map_float, Float);
    map_kind!(map_int, Int);
    map_kind!(map_bool, Bool);
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate as burn;
    use crate::module::{Flag, Module, Param, ParamGroup};
    use crate::tensor::Tensor;
    use burn_tensor::Device;

    #[derive(Module, Debug)]
    struct Tiny {
        weight: Param<Tensor<2>>,
        bias: Param<Tensor<1>>,
    }

    impl Tiny {
        fn new(weight: [[f32; 2]; 2], bias: [f32; 2], device: &Device) -> Self {
            Self {
                weight: Param::from_data(weight, device),
                bias: Param::from_data(bias, device),
            }
        }
    }

    #[derive(Module, Debug)]
    enum Head {
        Small(Tiny),
    }

    #[test]
    fn load_a_wrapped_checkpoint_into_its_inner_module() {
        let device = Device::flex();
        let expected = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device);
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("model.bpk");
        Head::Small(expected.clone()).save_file(&path).unwrap();

        let record = ModuleRecord::load(&path).unwrap();
        assert_eq!(
            record.names().collect::<HashSet<_>>(),
            HashSet::from(["Small.weight", "Small.bias"])
        );
        let fresh = || Tiny::new([[0.0; 2]; 2], [0.0; 2], &device);
        assert!(matches!(
            fresh().try_load_record(record.clone()),
            Err(RecordError::Validation(message)) if message.contains("Missing tensors")
        ));
        let Head::Small(wrapped) = Head::Small(fresh())
            .try_load_record(record.clone())
            .unwrap();
        assert_eq!(weights(&wrapped), weights(&expected));

        let record = record.strip_path_prefix("Small").unwrap();
        let inner = fresh().try_load_record(record).unwrap();
        assert_eq!(weights(&inner), weights(&expected));
        assert_eq!(inner.weight.id, expected.weight.id);
        assert_eq!(inner.bias.id, expected.bias.id);
    }

    #[test]
    fn removes_only_the_requested_path_segments() {
        let device = Device::flex();
        let mut record = Tiny::new([[0.0; 2]; 2], [0.0; 2], &device).into_record();
        record.tensors[0].path = "head.Small".into();
        record.tensors[1].path = "head.SmallExtra.bias".into();
        let mut nested = record.tensors[0].clone();
        nested.path = "head.Small.inner.weight".into();
        record.tensors.push(nested);

        let record = record.strip_path_prefix("").unwrap();
        assert_eq!(
            record.names().collect::<Vec<_>>(),
            [
                "head.Small",
                "head.SmallExtra.bias",
                "head.Small.inner.weight"
            ]
        );
        let record = record.strip_path_prefix("head.Small").unwrap();
        assert_eq!(
            record.names().collect::<Vec<_>>(),
            ["", "head.SmallExtra.bias", "inner.weight"]
        );
    }

    #[test]
    fn rejects_duplicate_paths_after_stripping_a_prefix() {
        let device = Device::flex();
        let mut record = Tiny::new([[0.0; 2]; 2], [0.0; 2], &device)
            .into_record()
            .allow_unused(true);
        let mut other_weight = record
            .tensors
            .iter()
            .find(|tensor| tensor.path == "weight")
            .unwrap()
            .clone();
        other_weight.path = "Small.weight".into();
        record.tensors.push(other_weight);

        assert!(matches!(
            record.strip_path_prefix("Small"),
            Err(RecordError::Validation(message)) if message.contains("\"weight\"")
        ));
    }

    #[derive(Module, Debug)]
    struct Flagged {
        weight: Param<Tensor<1>>,
        enabled: Param<Flag>,
    }

    impl Flagged {
        fn new(weight: f32, enabled: bool, device: &Device) -> Self {
            Self {
                weight: Param::from_data([weight], device),
                enabled: Param::from_bool(enabled),
            }
        }
    }

    #[derive(Module, Debug)]
    struct TinyWide {
        weight: Param<Tensor<2>>,
        bias: Param<Tensor<1>>,
        gamma: Param<Tensor<1>>,
    }

    impl TinyWide {
        fn zeros(device: &Device) -> Self {
            Self {
                weight: Param::from_data([[0.0, 0.0], [0.0, 0.0]], device),
                bias: Param::from_data([0.0, 0.0], device),
                gamma: Param::from_data([0.0, 0.0], device),
            }
        }
    }

    fn weights(model: &Tiny) -> (Vec<f32>, Vec<f32>) {
        (
            model.weight.val().try_into_vec_as().unwrap(),
            model.bias.val().try_into_vec_as().unwrap(),
        )
    }

    #[test]
    fn records_exclude_flags_and_loading_preserves_the_target_flag() {
        let device = Default::default();
        let bytes = Flagged::new(7.0, false, &device)
            .into_record()
            .into_bytes()
            .unwrap();
        let record = ModuleRecord::from_bytes(bytes).unwrap();

        assert_eq!(record.len(), 1, "only the tensor should be recorded");

        let target = Flagged::new(0.0, true, &device);
        let target_flag_id = target.enabled.id;
        let loaded = target.load_record(record.clone());
        assert_eq!(loaded.weight.val().try_into_vec_as::<f32>().unwrap(), [7.0]);
        assert!(loaded.enabled.is_enabled());
        assert_eq!(loaded.enabled.id, target_flag_id);

        let target = Flagged::new(0.0, false, &device);
        let target_flag_id = target.enabled.id;
        let loaded = target.load_record(record);
        assert!(!loaded.enabled.is_enabled());
        assert_eq!(loaded.enabled.id, target_flag_id);
    }

    #[test]
    fn a_group_records_its_own_parameters_only() {
        let device = Default::default();
        let model = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device);

        let record = model
            .clone()
            .into_record_group(ParamGroup::from_path("weight"));
        assert_eq!(record.len(), 1);

        // Applied back over a module the record says nothing about the rest of:
        // the group's parameter lands, everything else keeps what it had.
        let loaded = Tiny::new([[0.0; 2]; 2], [0.0; 2], &device)
            .try_load_record(record.allow_partial(true))
            .unwrap();
        let (weight, bias) = weights(&loaded);
        assert_eq!(weight, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(bias, vec![0.0, 0.0], "the bias is outside the group");
    }

    #[test]
    fn a_record_entry_matching_no_parameter_is_refused() {
        let device = Default::default();
        // A record of the wider module, applied to one that has no `gamma`: the entry lands
        // nowhere, and a load that quietly did less than it was asked is what this refuses.
        let record = TinyWide::zeros(&device).into_record();

        let refusal = Tiny::new([[0.0; 2]; 2], [0.0; 2], &device).try_load_record(record.clone());
        let Err(RecordError::Validation(message)) = refusal else {
            panic!("a record entry that matches no parameter must be refused");
        };
        assert!(
            message.contains("gamma"),
            "the refusal must name it: {message}"
        );

        // Allowed for the deliberate case — loading a checkpoint into a part of the module it
        // came from — and then the parameters that do match still land.
        let loaded = Tiny::new([[0.0; 2]; 2], [0.0; 2], &device)
            .try_load_record(record.allow_unused(true))
            .unwrap();
        assert_eq!(weights(&loaded), (vec![0.0; 4], vec![0.0; 2]));
    }

    #[test]
    fn missing_tensor_requires_allow_partial() {
        let device = Default::default();
        // Tiny has weight+bias; TinyWide also expects `gamma`, which the record lacks.
        let record = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device).into_record();

        let strict = TinyWide::zeros(&device).try_load_record(record.clone());
        assert!(matches!(strict, Err(RecordError::Validation(_))));

        let partial = TinyWide::zeros(&device).try_load_record(record.allow_partial(true));
        assert!(partial.is_ok());
        let loaded = partial.unwrap();
        // weight/bias were loaded; gamma kept its (zero) initialization.
        assert_eq!(
            loaded.weight.val().try_into_vec_as::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            loaded.gamma.val().try_into_vec_as::<f32>().unwrap(),
            vec![0.0, 0.0]
        );
    }

    /// Build a `Tiny` whose parameters are zero-valued and carry the given dtype.
    fn tiny_with_dtype(device: &Device, dtype: DType) -> Tiny {
        Tiny {
            weight: Param::from_tensor(
                Tensor::<2>::from_data([[0.0, 0.0], [0.0, 0.0]], device).cast(dtype),
            ),
            bias: Param::from_tensor(Tensor::<1>::from_data([0.0, 0.0], device).cast(dtype)),
        }
    }

    #[test]
    fn dtype_policy_from_record_keeps_record_dtype() {
        let device = Default::default();
        // Record holds f32 data.
        let record = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device).into_record();

        // Target params are f64, but the default policy (FromRecord) loads the data verbatim (f32).
        let loaded = tiny_with_dtype(&device, DType::F64).load_record(record);
        assert_eq!(loaded.weight.val().dtype(), DType::F32);
        assert_eq!(loaded.bias.val().dtype(), DType::F32);
    }

    #[test]
    fn dtype_policy_cast_to_module_uses_module_dtype() {
        let device = Default::default();
        let record = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device).into_record();

        // CastToModule casts the record's f32 data to the module's f64 params on load.
        let loaded =
            tiny_with_dtype(&device, DType::F64).load_record(record.cast_to_module_dtype());
        assert_eq!(loaded.weight.val().dtype(), DType::F64);
        assert_eq!(loaded.bias.val().dtype(), DType::F64);
        // Values survive the cast.
        assert_eq!(
            loaded.weight.val().try_into_vec_as::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    /// Build a `Tiny` whose `bias` shape (len 3) does not match the record's (len 2).
    fn tiny_wrong_bias_shape(device: &Device) -> Tiny {
        Tiny {
            weight: Param::from_data([[0.0, 0.0], [0.0, 0.0]], device),
            bias: Param::from_data([0.0, 0.0, 0.0], device),
        }
    }

    #[test]
    fn shape_mismatch_fails_validation() {
        let device = Default::default();
        let record = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device).into_record();

        // `bias` shape mismatch is reported as a validation error by default.
        let result = tiny_wrong_bias_shape(&device).try_load_record(record);
        assert!(matches!(result, Err(RecordError::Validation(_))));
    }

    #[test]
    fn load_record_preserves_param_id() {
        let device = Default::default();
        let model = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device);

        // Capture original ParamIds before saving.
        let weight_id = model.weight.id;
        let bias_id = model.bias.id;

        let bytes = model.into_record().into_bytes().unwrap();
        let record = ModuleRecord::from_bytes(bytes).unwrap();

        // Load into a fresh model (new init() = different ParamIds).
        let loaded = Tiny::new([[0.0; 2]; 2], [0.0; 2], &device).load_record(record);

        // The loaded model should have the ORIGINAL ParamIds from the record,
        // not the fresh ones from init().
        assert_eq!(
            loaded.weight.id, weight_id,
            "weight ParamId should be restored from record"
        );
        assert_eq!(
            loaded.bias.id, bias_id,
            "bias ParamId should be restored from record"
        );
    }

    #[test]
    fn validate_false_ignores_shape_mismatch() {
        let device = Default::default();
        let record = Tiny::new([[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0], &device).into_record();

        // With validation disabled, the shape-mismatched `bias` is skipped (keeps its value)
        // while the matching `weight` still loads.
        let loaded = tiny_wrong_bias_shape(&device)
            .try_load_record(record.validate(false))
            .unwrap();
        assert_eq!(
            loaded.weight.val().try_into_vec_as::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            loaded.bias.val().try_into_vec_as::<f32>().unwrap(),
            vec![0.0, 0.0, 0.0]
        );
    }

    /// Mirrors a `Col`-layout `Linear` weight: persisted as `[3, 2]`, live as
    /// the transposed `[2, 3]` through the init/save/load mappers.
    #[derive(Module, Debug)]
    struct ColLike {
        weight: Param<Tensor<2>>,
    }

    impl ColLike {
        fn new(seed: f32, device: &Device) -> Self {
            let init_device = device.clone();
            let weight = Param::uninitialized(
                crate::module::ParamId::new(),
                move |device, _| Tensor::<2>::full([3, 2], seed, device),
                init_device,
                true,
                [3, 2].into(),
            )
            .init_mapper(|t: Tensor<2>| t.transpose())
            .save_mapper(|t: Tensor<2>| t.transpose())
            .load_mapper(|t: Tensor<2>| t.transpose());
            Self { weight }
        }
    }

    /// A param whose mapper changes the shape must round-trip through the
    /// record in its save form.
    #[test]
    fn round_trip_a_shape_mapped_param() {
        let device = Default::default();

        let saved = ColLike::new(1.0, &device);
        assert_eq!(saved.weight.val().dims(), [2, 3]);
        let record = saved.into_record();
        assert_eq!(
            *record.tensors[0].data.shape(),
            Shape::from([3, 2]),
            "the record must hold the save form, not the live form"
        );

        let record = ModuleRecord::from_bytes(record.into_bytes().unwrap()).unwrap();
        let loaded = ColLike::new(0.0, &device).load_record(record);
        assert_eq!(loaded.weight.val().dims(), [2, 3]);
        assert_eq!(
            loaded.weight.val().try_into_vec_as::<f32>().unwrap(),
            vec![1.0; 6],
            "the recorded values must land, mapped back to the live form"
        );
    }
}
