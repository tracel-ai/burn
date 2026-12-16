#![warn(missing_docs)]

//! Derive and procedural macros for Burn.
//!
//! Use these through `burn`, which re-exports them; this crate is not meant to be a direct
//! dependency.
//!
//! - `#[derive(IrBackend)]` stores a backend's native tensor primitives in IR handles.
//! - `#[derive(Module)]` implements `Module` for a struct or enum of modules, parameters and
//!   constants. `#[module(skip)]` excludes a field.
//! - `#[derive(Config)]` makes a struct a serializable configuration with a generated `new`
//!   constructor and `with_*` setters for optional fields and fields marked `#[config(default = ...)]`.
//! - `#[derive(RecordState)]` decomposes an optimizer or scheduler state into named tensors and
//!   scalars for the burnpack format.
//! - `#[derive(AutodiffSignal)]` lets a struct passed between the layers of a split model be
//!   trained as a pipeline. `#[autodiff_signal(skip)]` clones a field through.
//!
//! The function-like macros below implement `burn::tensor::assert_shape!`,
//! `debug_assert_shape!` and `einsum!`, and are not part of the public API.

#[macro_use]
extern crate derive_new;

use proc_macro::TokenStream;

pub(crate) mod autodiff_signal;
pub(crate) mod config;
pub(crate) mod einsum;
mod graph_value;
mod ir_backend;
pub(crate) mod module;
pub(crate) mod record_state;
pub(crate) mod shape;
pub(crate) mod shared;

/// Implement `IrBackend` by storing each native tensor primitive in the matching `HandleKind`
/// variant. The primitive must retain its logical shape. Recovering a handle through a different
/// tensor kind panics, even if both kinds share a Rust primitive type.
#[proc_macro_derive(IrBackend)]
pub fn ir_backend_derive(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as syn::DeriveInput);
    ir_backend::expand(input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derive `GraphValue` for a named or tuple struct of graph values.
#[proc_macro_derive(GraphValue)]
pub fn graph_value(input: TokenStream) -> TokenStream {
    graph_value::expand(syn::parse_macro_input!(input as syn::DeriveInput))
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derive macro for the `Module` trait.
///
/// # Sub-modules
///
/// Fields are treated as sub-modules unless their type is recognized as a constant or they
/// are marked `#[module(skip)]`. Participating fields must implement `Module` and `ModuleDisplay`.
///
/// Constants are detected syntactically, including `usize`, `f32`, `bool`, `String` and
/// combinations such as `Option<usize>` and `Vec<f32>`. Unlike 0.21, unknown concrete types
/// are not automatically skipped. Use `#[module(skip)]` for custom config/state fields that
/// report missing `Module` / `ModuleDisplay` implementations. Do not skip trainable children.
///
/// ## Generics
///
/// Bounds are inferred on each field's type: `Wrapper<T>` must implement `Module` and
/// `ModuleDisplay`, but `T` need not implement them. Existing bounds, including custom
/// forward traits, are preserved. Use `#[module(skip)]` for generic config/state fields;
/// the same type parameter can also appear in a participating field.
///
/// Named and tuple structs support recursive children such as `Vec<Self>` and
/// `Option<Box<Self>>`. Enum variants can hold a single unnamed field, or named fields such as
/// `Wide { first: Linear, second: Linear }`; their tensors are saved under `Wide.first` and
/// `Wide.second`.
///
/// # Field Attributes
///
/// ## `#[module(skip)]`
///
/// Explicitly marks a field to be ignored by the module derive.
///
/// Skipped fields are excluded from parameter traversal, checkpointing, device movement and
/// training/validation transitions. They are still cloned and included in debug display.
/// This is equivalent to the deprecated `Ignored<T>` wrapper.
///
/// ### Requirements
///
/// The field must implement: `Debug + Clone + Send`.
/// A `Param` field cannot be skipped.
///
/// # Example
///
/// ```ignore
/// #[derive(Module, Debug)]
/// pub struct MyModule<M, N: NonModuleTrait> {
///     /// A normal parameter.
///     weights: Param<Tensor<2>>,
///     /// A field configured at runtime.
///     dropout_prob: f64,
///     /// A field that is recomputed at runtime.
///     #[module(skip)]
///     cached_mask: Option<Tensor<2>>,
///     /// A field that contains some debug state.
///     debug_state: String,
///     /// Treated as a module (default for generics).
///     inner: M,
///     /// Hint required: this generic is NOT a module.
///     #[module(skip)]
///     other: N,
/// }
/// ```
#[proc_macro_derive(Module, attributes(module))]
pub fn module_derive(input: TokenStream) -> TokenStream {
    let input = syn::parse(input).unwrap();
    module::derive_impl(&input)
}

/// Derive a serializable configuration with a `new` constructor and `with_*` setters.
///
/// Required fields become constructor arguments. `Option<T>` fields default to `None`, and
/// `#[config(default = ...)]` supplies an explicit default; both receive setters.
/// String literals in `default` are interpreted as Rust expressions.
///
/// Add `#[config(into)]` to a field to accept `impl Into<FieldType>` in its constructor
/// argument or setter. It can be combined with a default as `#[config(default = ..., into)]`
/// or written as a separate attribute. Stored types, default expressions and serialization
/// are unchanged. For `Option<T>`, conversion targets the whole `Option<T>`, not its contents.
///
/// Opt in selectively: generic arguments can require annotations on existing `.collect()`
/// calls or removal of explicit `.into()` calls. Unannotated fields keep their exact types.
#[proc_macro_derive(Config, attributes(config))]
pub fn config_derive(input: TokenStream) -> TokenStream {
    let item = syn::parse(input).unwrap();
    config::derive_impl(&item)
}

/// Derive macro for a recordable state (optimizer or learning-rate scheduler), decomposing it
/// into named tensors and scalars for the burnpack format.
///
/// Supported field shapes: `Tensor<D>`, `Option<Tensor<D>>`, `Vec<Tensor<D>>`, scalars
/// (`usize`/`isize`/`u8`..`u64`/`i8`..`i64`/`f32`/`f64`/`bool`), `Option<scalar>`, a nested
/// `RecordState`, and `Option<Nested>`. Scalar fields must use a concrete primitive type, not a
/// type alias (e.g. `f64`, not `LearningRate`): classification is syntactic, so an alias is treated
/// as a nested state.
///
/// Use `burn` with the `optim` feature or depend directly on `burn-optim`.
#[proc_macro_derive(RecordState)]
pub fn record_state_derive(input: TokenStream) -> TokenStream {
    record_state::derive_impl(&syn::parse_macro_input!(input), &["burn-optim", "burn"])
}

/// Derive alongside `RecordState` to visit floating-point, integer and boolean tensors.
#[proc_macro_derive(StateMappable)]
pub fn state_mappable_derive(input: TokenStream) -> TokenStream {
    state_mapping(input, &["burn-optim", "burn"])
}

// The facade re-exports these derives under their ordinary names. Resolving the
// facade itself avoids selecting a direct burn-optim dependency from a different target.
#[doc(hidden)]
#[proc_macro_derive(BurnRecordState)]
pub fn burn_record_state_derive(input: TokenStream) -> TokenStream {
    record_state::derive_impl(&syn::parse_macro_input!(input), &["burn"])
}

#[doc(hidden)]
#[proc_macro_derive(BurnStateMappable)]
pub fn burn_state_mappable_derive(input: TokenStream) -> TokenStream {
    state_mapping(input, &["burn"])
}

fn state_mapping(input: TokenStream, packages: &[&str]) -> TokenStream {
    record_state::derive_mapping(&syn::parse_macro_input!(input), packages)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// Derive macro for the `AutodiffSignal` trait, for a struct passed between the layers of a split
/// model that is trained as a pipeline.
///
/// Each field must implement `AutodiffSignal`, as float, int and bool tensors, `Option` and `Vec`
/// of them, and other derived signals do. A field marked `#[autodiff_signal(skip)]` is cloned
/// through instead, and must implement `Clone`.
#[proc_macro_derive(AutodiffSignal, attributes(autodiff_signal))]
pub fn autodiff_signal_derive(input: TokenStream) -> TokenStream {
    let input = syn::parse(input).unwrap();
    autodiff_signal::derive_impl(&input).into()
}

/// Implementation of `burn_tensor::assert_shape!`. Not part of the public API.
#[doc(hidden)]
#[proc_macro]
pub fn __assert_shape(input: TokenStream) -> TokenStream {
    shape_macro(input, shape::Mode::Assert)
}

/// Implementation of `burn_tensor::debug_assert_shape!`. Not part of the public API.
#[doc(hidden)]
#[proc_macro]
pub fn __debug_assert_shape(input: TokenStream) -> TokenStream {
    shape_macro(input, shape::Mode::DebugAssert)
}

/// The input is `$crate, tensor, [pattern]`, see the wrappers in burn-tensor.
fn shape_macro(input: TokenStream, mode: shape::Mode) -> TokenStream {
    let input = syn::parse_macro_input!(input as shape::ShapeInput);
    shape::expand(input, mode).into()
}

/// Implementation of `burn_tensor::einsum!`. Not part of the public API.
#[doc(hidden)]
#[proc_macro]
pub fn __einsum(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as einsum::EinsumInput);
    einsum::expand(input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
