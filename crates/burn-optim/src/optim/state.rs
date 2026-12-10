//! Decomposition of a state struct into named tensors and scalars for the burnpack format.
//!
//! Used for both optimizer state — keyed per-[`ParamId`](burn_core::module::ParamId) rather than
//! per module path — and learning-rate scheduler state. Each state is usually a small struct
//! holding a few tensors plus scalar bookkeeping (e.g. a step counter). [`RecordState`] flattens
//! such a struct into a flat list of named tensors plus a few typed [scalars](burn_pack::Scalar),
//! and reconstructs it on load.
//!
//! Implementations are generated with `#[derive(RecordState)]`; the derive supports the field
//! shapes `Tensor<D>`, `Option<Tensor<D>>`, `Vec<Tensor<D>>`, scalars, optional scalars, nested
//! states and optional nested states. Scalar fields rely on `burn_pack`'s [`From`]/[`TryFrom`]
//! conversions to [`Scalar`](burn_pack::Scalar).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use burn_core::tensor::{
    DType, Device, Tensor, TensorData,
    kind::{Basic, Kind},
};
use burn_pack::Scalar;
use core::ops::Bound::{Included, Unbounded};

// A hyphen distinguishes this metadata from fields emitted by legacy RecordState derives.
pub(super) const STORED_STATISTICS_KEY: &str = "__precision.stored-statistics";
const LEGACY_QUANTIZED_KEY: &str = "__precision.quantized-storage";

#[derive(Clone, Copy, Debug, Default)]
enum LoadPrecision {
    #[default]
    Compatible,
    ImportStatistics,
    Recorded,
}

/// Join a `prefix` and a `leaf` into a dot-separated path (`"prefix.leaf"`).
///
/// An empty prefix yields the leaf unchanged, so a top-level call can pass `""`.
pub fn join_path(prefix: &str, leaf: &str) -> String {
    if prefix.is_empty() {
        return String::from(leaf);
    }
    let mut path = String::with_capacity(prefix.len() + 1 + leaf.len());
    path.push_str(prefix);
    path.push('.');
    path.push_str(leaf);
    path
}

/// Join a `prefix` and a numeric `index` into a dot-separated path (`"prefix.3"`).
///
/// Used by the derive to name the elements of a `Vec<Tensor>` field.
pub fn join_index(prefix: &str, index: usize) -> String {
    format!("{prefix}.{index}")
}

/// Accumulates the named tensors and scalars produced while flattening a [`RecordState`].
#[derive(Default, Debug)]
pub struct StateSink {
    /// The collected `(name, data)` tensor leaves.
    pub tensors: Vec<(String, TensorData)>,
    /// The collected `(name, value)` scalar leaves.
    pub scalars: Vec<(String, Scalar)>,
}

impl StateSink {
    /// Record a present optional component. Its scalar at `path`, or a presence marker
    /// there, distinguishes a missing payload from an intentionally absent component.
    pub fn push_present<T: RecordState>(&mut self, path: &str, value: &T) {
        let first_scalar = self.scalars.len();
        value.state_flatten(path, self);
        if !self.scalars[first_scalar..]
            .iter()
            .any(|(name, _)| name == path)
        {
            self.push_scalar("", path, true.into());
        }
    }

    /// Record a tensor leaf named `{prefix}.{leaf}`.
    pub fn push_tensor(&mut self, prefix: &str, leaf: &str, data: TensorData) {
        self.tensors.push((join_path(prefix, leaf), data));
    }

    /// Record a scalar leaf named `{prefix}.{leaf}`.
    pub fn push_scalar(&mut self, prefix: &str, leaf: &str, value: Scalar) {
        self.scalars.push((join_path(prefix, leaf), value));
    }
}

/// Provides the named tensors and scalars consumed while reconstructing an [`RecordState`].
///
/// Tensors are taken (removed) by name so the same source can feed several parameters in turn;
/// scalars are looked up by name and left in place.
#[derive(Clone, Default, Debug)]
pub struct StateSource {
    precision: LoadPrecision,
    checked: bool,
    invalid_field: Option<String>,
    tensors: BTreeMap<String, RecordedTensor>,
    scalars: BTreeMap<String, RecordedScalar>,
}

#[derive(Clone, Debug)]
enum RecordedTensor {
    Data(TensorData),
    Metadata { rank: usize, dtype: DType },
}

impl RecordedTensor {
    fn metadata(&self) -> (usize, DType) {
        match self {
            Self::Data(data) => (data.rank(), data.dtype()),
            Self::Metadata { rank, dtype } => (*rank, *dtype),
        }
    }

    fn into_data(self) -> Option<TensorData> {
        match self {
            Self::Data(data) => Some(data),
            Self::Metadata { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
struct RecordedScalar {
    value: Scalar,
    read: bool,
}

impl StateSource {
    /// Create a source from an existing scalar map (e.g. the burnpack scalars).
    pub fn new(scalars: BTreeMap<String, Scalar>) -> Self {
        Self {
            tensors: BTreeMap::new(),
            scalars: scalars
                .into_iter()
                .map(|(name, value)| (name, RecordedScalar { value, read: false }))
                .collect(),
            precision: LoadPrecision::Compatible,
            checked: false,
            invalid_field: None,
        }
    }

    /// Register a tensor under its full `name`.
    pub fn insert_tensor(&mut self, name: String, data: TensorData) {
        self.tensors.insert(name, RecordedTensor::Data(data));
    }

    pub(crate) fn insert_scalar(&mut self, name: String, value: Scalar) {
        self.scalars
            .insert(name, RecordedScalar { value, read: false });
    }

    pub(crate) fn to_sink(&self) -> StateSink {
        StateSink {
            tensors: self
                .tensors
                .iter()
                .filter_map(|(name, tensor)| match tensor {
                    RecordedTensor::Data(data) => Some((name.clone(), data.clone())),
                    RecordedTensor::Metadata { .. } => None,
                })
                .collect(),
            scalars: self
                .scalars
                .iter()
                .map(|(name, scalar)| (name.clone(), scalar.value))
                .collect(),
        }
    }

    /// Whether a component has a leaf or a presence marker at or below its path.
    pub fn has_record(&self, path: &str) -> bool {
        self.tensors.contains_key(path) || self.scalars.contains_key(path) || self.has_under(path)
    }

    /// Take the tensor named `{prefix}.{leaf}`, if present.
    pub fn take_tensor(&mut self, prefix: &str, leaf: &str) -> Option<TensorData> {
        self.tensors
            .remove(&join_path(prefix, leaf))
            .and_then(RecordedTensor::into_data)
    }

    pub(super) fn metadata_only(&self) -> Self {
        let tensors = self
            .tensors
            .iter()
            .map(|(name, tensor)| {
                let (rank, dtype) = tensor.metadata();
                (name.clone(), RecordedTensor::Metadata { rank, dtype })
            })
            .collect();
        Self {
            tensors,
            scalars: self.scalars.clone(),
            checked: true,
            ..Self::default()
        }
    }

    pub(super) fn check_fields(&mut self) {
        self.checked = true;
    }

    /// Read a required field and retain its path when a checked resume fails.
    #[doc(hidden)]
    pub fn restore_required<T>(
        &mut self,
        prefix: &str,
        leaf: &str,
        load: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<T> {
        let value = load(self);
        if value.is_none() && self.invalid_field.is_none() {
            self.invalid_field = Some(join_path(prefix, leaf));
        }
        value
    }

    /// Restore a present optional field. Checked optimizer loads report fields whose
    /// representation exists but cannot be reconstructed by the selected policy.
    #[doc(hidden)]
    pub fn restore_optional<T>(
        &mut self,
        path: &str,
        load: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<T> {
        if !self.has_record(path) {
            return None;
        }
        let value = self.restore_required("", path, load);
        if self.checked
            && value.is_some()
            && let Some(scalar) = self.scalars.get_mut(path)
            && scalar.value == Scalar::Bool(true)
        {
            // A present component may carry a marker alongside its tensor leaves.
            scalar.read = true;
        }
        value
    }

    pub(super) fn invalid_field(&self) -> Option<&str> {
        self.invalid_field.as_deref()
    }

    pub(super) fn unused_field(&self) -> Option<&str> {
        if !self.checked {
            return None;
        }
        self.tensors
            .keys()
            .next()
            .or_else(|| {
                self.scalars
                    .iter()
                    .find(|(_, scalar)| !scalar.read)
                    .map(|(name, _)| name)
            })
            .map(String::as_str)
    }

    fn take_storage_marker(&mut self, prefix: &str) -> Option<Scalar> {
        self.take_scalar(prefix, STORED_STATISTICS_KEY)
            .or_else(|| self.take_scalar(prefix, LEGACY_QUANTIZED_KEY))
    }

    pub(super) fn begin_partial_load(&mut self, prefix: &str) {
        self.invalid_field = None;
        self.precision = match self.take_storage_marker(prefix) {
            Some(Scalar::Bool(true)) => LoadPrecision::ImportStatistics,
            _ => LoadPrecision::Compatible,
        };
    }

    pub(crate) fn with_recorded_dtypes<T>(
        &mut self,
        prefix: &str,
        preserves_native_state: bool,
        load: impl FnOnce(&mut Self) -> Option<T>,
    ) -> Option<T> {
        if self.take_storage_marker(prefix).is_some() && preserves_native_state {
            // The optimizer owns its decoder and cannot interpret another storage policy's record.
            self.invalid_field = Some(join_path(prefix, STORED_STATISTICS_KEY));
            return None;
        }
        let previous = core::mem::replace(&mut self.precision, LoadPrecision::Recorded);
        let result = load(self);
        self.precision = previous;
        result
    }

    /// Reconstruct a tensor leaf in its recorded representation for a storage policy,
    /// or in its compatible saved numeric dtype. Ordinary quantized leaves retain their
    /// scheme unless the checkpoint identifies them as encoded optimizer statistics.
    pub fn restore_tensor<const D: usize, K: Basic>(
        &mut self,
        prefix: &str,
        leaf: &str,
        device: &Device,
    ) -> Option<Tensor<D, K>> {
        let data = self.read_tensor::<D, K>(prefix, leaf)?.into_data()?;
        let dtype = data.dtype();
        let compatible = match K::KIND {
            Kind::Float => dtype.is_float(),
            Kind::Int => dtype.is_int() || dtype.is_uint(),
            Kind::Bool => false, // Bool storage is device-specific.
        };
        Some(match self.precision {
            LoadPrecision::ImportStatistics
                if K::KIND == Kind::Float && matches!(dtype, DType::QFloat(_)) =>
            {
                let decoded = Tensor::<D>::from_data(data, device).dequantize();
                Tensor::from_bridge(decoded.into_bridge())
            }
            LoadPrecision::ImportStatistics if K::KIND == Kind::Float && dtype.is_float() => {
                Tensor::from_data(data, device)
            }
            LoadPrecision::Recorded => Tensor::from_data(data, (device, dtype)),
            _ if compatible => Tensor::from_data(data, (device, dtype)),
            _ => Tensor::from_data(data, device),
        })
    }

    fn read_tensor<const D: usize, K: Basic>(
        &mut self,
        prefix: &str,
        leaf: &str,
    ) -> Option<RecordedTensor> {
        let tensor = self.tensors.remove(&join_path(prefix, leaf))?;
        let (rank, dtype) = tensor.metadata();
        let kind_matches = match K::KIND {
            Kind::Float => dtype.is_float() || matches!(dtype, DType::QFloat(_)),
            Kind::Int => dtype.is_int() || dtype.is_uint(),
            Kind::Bool => dtype.is_bool(),
        };
        let check_kind = self.checked || !matches!(self.precision, LoadPrecision::Compatible);
        (rank == D && (!check_kind || kind_matches)).then_some(tensor)
    }

    pub(crate) fn defer_validation(&mut self, path: &str) {
        let descendant = join_path(path, "");
        self.tensors
            .retain(|name, _| name != path && !name.starts_with(&descendant));
        for (name, scalar) in &mut self.scalars {
            if name == path || name.starts_with(&descendant) {
                scalar.read = true;
            }
        }
    }

    /// Read the scalar named `{prefix}.{leaf}`, if present.
    pub fn take_scalar(&mut self, prefix: &str, leaf: &str) -> Option<Scalar> {
        let path = join_path(prefix, leaf);
        let scalar = self.scalars.get_mut(&path)?;
        scalar.read = true;
        Some(scalar.value)
    }

    /// Whether any tensor or scalar leaf was recorded under `prefix` (a key beginning with
    /// `"{prefix}."`).
    ///
    /// Used by the derive to tell an absent optional nested state (nothing recorded) apart from a
    /// present one whose leaves all happen to be optional.
    pub fn has_under(&self, prefix: &str) -> bool {
        fn contains_prefix<V>(map: &BTreeMap<String, V>, prefix: &str) -> bool {
            map.range::<str, _>((Included(prefix), Unbounded))
                .next()
                .is_some_and(|(key, _)| key.starts_with(prefix))
        }
        let prefix = join_path(prefix, "");
        contains_prefix(&self.tensors, &prefix) || contains_prefix(&self.scalars, &prefix)
    }
}

/// A type that can be flattened into named tensors and scalars and rebuilt from them.
///
/// Generated with `#[derive(RecordState)]`. The `prefix` threads the parameter identity (and any
/// nested field path) through the recursion; leaves are named `{prefix}.{field}`.
pub trait RecordState: Sized + Send + Sync + 'static {
    /// Flatten `self` into `out`, naming every leaf under `prefix`.
    fn state_flatten(&self, prefix: &str, out: &mut StateSink);

    /// Rebuild a value from `src`, reading leaves named under `prefix`.
    ///
    /// Consume each saved tensor using [`StateSource::restore_tensor`] or
    /// [`StateSource::take_tensor`] and read each saved scalar using [`StateSource::take_scalar`].
    /// Checked optimizer resume reports unexpected fields left by the configured record type.
    ///
    /// Returns `None` when a required leaf is absent. The derive uses [`StateSource::has_record`] to
    /// restore optional nested states in older records. An explicit presence marker preserves
    /// present nested states even when they have no leaves.
    ///
    /// A scalar leaf that is present but holds an incompatible [`Scalar`] variant (e.g. a
    /// hand-edited or forward-version file) is treated the same as absent.
    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self>;

    /// Check recorded leaves without creating tensors. The derive implements this check.
    /// A manual reader may defer its checks until the state is restored on the update device.
    #[doc(hidden)]
    fn state_validate(prefix: &str, src: &mut StateSource) -> Option<()> {
        src.defer_validation(prefix);
        Some(())
    }
}

/// A single tensor occupies the component's own record path.
impl<const D: usize, K: Basic + 'static> RecordState for Tensor<D, K> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        out.push_tensor("", prefix, self.to_data());
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        src.restore_tensor("", prefix, device)
    }

    fn state_validate(prefix: &str, src: &mut StateSource) -> Option<()> {
        src.read_tensor::<D, K>("", prefix).map(|_| ())
    }
}

/// The empty state — for stateless values (e.g. a constant learning rate scheduler).
impl RecordState for () {
    fn state_flatten(&self, _prefix: &str, _out: &mut StateSink) {}

    fn state_unflatten(_prefix: &str, _src: &mut StateSource, _device: &Device) -> Option<Self> {
        Some(())
    }

    fn state_validate(_prefix: &str, _src: &mut StateSource) -> Option<()> {
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_core::tensor::{FloatDType, Int};
    use burn_derive::RecordState;

    /// Flatten `state` then rebuild it from the produced tensors and scalars.
    fn round_trip<T: RecordState>(state: &T) -> Option<T> {
        let mut sink = StateSink::default();
        state.state_flatten("p", &mut sink);

        let scalars: BTreeMap<String, Scalar> = sink.scalars.into_iter().collect();
        let mut source = StateSource::new(scalars);
        for (name, data) in sink.tensors {
            source.insert_tensor(name, data);
        }

        T::state_unflatten("p", &mut source, &Device::default())
    }

    fn tensor(values: &[f32]) -> Tensor<1> {
        Tensor::from_data(TensorData::from(values), &Device::default())
    }

    fn data(t: &Tensor<1>) -> Vec<f32> {
        t.clone().try_into_vec_as().unwrap()
    }

    #[derive(RecordState, Clone, Debug)]
    struct Inner<const D: usize> {
        weight: Tensor<D>,
        step: i64,
    }

    #[derive(RecordState, Clone, Debug)]
    struct Full<const D: usize> {
        t: Tensor<D>,
        opt_tensor: Option<Tensor<D>>,
        history: Vec<Tensor<D>>,
        count: usize,
        opt_scalar: Option<f64>,
        nested: Inner<D>,
        opt_nested: Option<Inner<D>>,
    }

    #[test]
    fn all_field_kinds_round_trip() {
        let dtype = if Device::default().supports_dtype(FloatDType::F16) {
            FloatDType::F16
        } else {
            FloatDType::F32
        };
        let state = Full::<1> {
            t: tensor(&[1.0, 2.0]).cast(dtype),
            opt_tensor: Some(tensor(&[3.0]).cast(dtype)),
            history: vec![
                tensor(&[4.0]).cast(FloatDType::F32),
                tensor(&[5.0, 6.0]).cast(dtype),
            ],
            count: 7,
            opt_scalar: Some(8.5),
            nested: Inner {
                weight: tensor(&[9.0]),
                step: 10,
            },
            opt_nested: Some(Inner {
                weight: tensor(&[11.0]),
                step: 12,
            }),
        };

        let out = round_trip(&state).unwrap();

        assert_eq!(out.t.dtype(), DType::from(dtype));
        assert_eq!(data(&out.t), vec![1.0, 2.0]);
        let opt_tensor = out.opt_tensor.unwrap();
        assert_eq!(opt_tensor.dtype(), DType::from(dtype));
        assert_eq!(data(&opt_tensor), vec![3.0]);
        assert_eq!(out.history.len(), 2);
        assert_eq!(out.history[0].dtype(), DType::F32);
        assert_eq!(out.history[1].dtype(), DType::from(dtype));
        assert_eq!(data(&out.history[0]), vec![4.0]);
        assert_eq!(data(&out.history[1]), vec![5.0, 6.0]);
        assert_eq!(out.count, 7);
        assert_eq!(out.opt_scalar, Some(8.5));
        assert_eq!(data(&out.nested.weight), vec![9.0]);
        assert_eq!(out.nested.step, 10);
        let opt_nested = out.opt_nested.unwrap();
        assert_eq!(data(&opt_nested.weight), vec![11.0]);
        assert_eq!(opt_nested.step, 12);
    }

    #[test]
    fn ordinary_checkpoint_preserves_quantized_tensor_data() {
        use burn_core::tensor::quantization::{
            BlockScale, QuantScheme, QuantStore, QuantValue, ScaleDtype,
        };
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::Native)
            .with_levels([BlockScale::per_tensor(ScaleDtype::F32)]);
        let state = Inner {
            weight: tensor(&[1e-10, -2e-10]).quantize_dynamic(&scheme),
            step: 1,
        };
        let expected = state.weight.to_data();
        let restored = round_trip(&state).unwrap();
        assert_eq!(restored.weight.to_data(), expected);
    }

    #[test]
    fn absent_optionals_round_trip_to_none() {
        let state = Full::<1> {
            t: tensor(&[1.0]),
            opt_tensor: None,
            history: vec![],
            count: 0,
            opt_scalar: None,
            nested: Inner {
                weight: tensor(&[2.0]),
                step: 0,
            },
            opt_nested: None,
        };

        let out = round_trip(&state).unwrap();

        assert!(out.opt_tensor.is_none());
        assert!(out.history.is_empty());
        assert!(out.opt_scalar.is_none());
        assert!(out.opt_nested.is_none());
    }

    /// Regression: an optional nested state whose fields are all optional must come back `None`
    /// when nothing was recorded under its path — it must not be resurrected as `Some`.
    #[derive(RecordState, Clone, Debug)]
    struct AllOptional<const D: usize> {
        x: Option<Tensor<D>>,
        y: Option<f64>,
    }

    #[derive(RecordState, Clone, Debug)]
    struct OuterOpt<const D: usize> {
        inner: Option<AllOptional<D>>,
    }

    #[test]
    fn optional_all_optional_nested_stays_none() {
        let state = OuterOpt::<1> { inner: None };
        let out = round_trip(&state).unwrap();
        assert!(out.inner.is_none());
    }

    #[test]
    fn optional_empty_nested_state_preserves_presence() {
        let state = OuterOpt::<1> {
            inner: Some(AllOptional { x: None, y: None }),
        };
        assert!(round_trip(&state).unwrap().inner.is_some());
    }

    #[test]
    fn legacy_nested_state_restores_from_leaves() {
        let mut source = StateSource::default();
        source.insert_tensor("p.inner.x".into(), TensorData::from([1.0_f32]));
        let out = OuterOpt::<1>::state_unflatten("p", &mut source, &Device::default()).unwrap();
        assert_eq!(data(&out.inner.unwrap().x.unwrap()), [1.0]);
    }

    #[test]
    fn missing_required_tensor_yields_none() {
        // A source with nothing recorded cannot rebuild a struct that has a required tensor leaf.
        let mut source = StateSource::new(BTreeMap::new());
        assert!(Inner::<1>::state_unflatten("p", &mut source, &Device::default()).is_none());
    }

    #[test]
    fn restore_tensor_preserves_unsigned_dtype() {
        let device = Device::default();
        if !device.supports_dtype(DType::U32) {
            return;
        }
        let mut source = StateSource::default();
        source.insert_tensor("p.value".into(), TensorData::from([u32::MAX]));

        let value = source
            .restore_tensor::<1, Int>("p", "value", &device)
            .unwrap();
        assert_eq!(value.dtype(), DType::U32);
        assert_eq!(value.try_into_vec_as::<u32>().unwrap(), [u32::MAX]);
    }
}
