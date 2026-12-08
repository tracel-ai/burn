#![warn(missing_docs)]

//! The attribute a component declares itself with, re-exported as `burn::instrument::compute`.
//!
//! The declaration has to sit between the method an author writes and the call every caller
//! makes. A trait cannot put it there: a provided method wrapping an inner one renames what the
//! author writes, and a composite that forgets to call a `measured(..)` helper silently drops a
//! level out of the tree. Generating the tag into the method leaves both names alone, so an
//! annotated method cannot be called without its declaration, and declared bounds cannot drift
//! from the signature they price.
//!
//! The expansion is checked in `burn-instrument`, where the paths it names resolve.

mod compute;

use proc_macro::TokenStream;

/// Declare a method a unit of compute, leaving how it is written and how it is called as they
/// were.
///
/// ```ignore
/// #[compute]                                                    // a component, timed
/// #[compute(bounds = Self::bounds)]                             // and a floor
/// #[compute(bounds = self.bounds(&x))]                          // priced by an expression
/// #[compute(label = self.role, bounds = Self::bounds)]          // a role named by the parent
/// #[compute(bounds = Self::bounds, backward = Self::backward_bounds)] // and its backward's floor
/// #[compute(label = "attention core", variant = self.kernel().name())]
/// ```
///
/// * `label`: an expression evaluated in the method's scope naming this component.
///   Defaults to the type's name as words (`RmsNorm` is `rms norm`), which is right except for
///   a type serving several roles under one parent, such as the projections of an attention
///   block: components merge on their label among siblings.
/// * `variant`: an expression naming which execution served this entry, where that is chosen at
///   call time, yielding `&str` or `Option<&str>`. Components still merge on their label; the
///   breakdown keeps a histogram of variants per component.
/// * `bounds`: this entry's `burn::instrument::Bounds`, the floor for running it alone, as the
///   expression that computes it, evaluated with every parameter in scope. A bare path to a
///   function (`Self::bounds`, snake_case) is called with `&self` and every parameter by
///   reference, `&mut` for a parameter declared `&mut`; any other path (`None`, `Self::FLOOR`, a parameter) is taken as a value. It may
///   yield `Bounds` or `Option<Bounds>`. Omitted, the component is timed and not scored, which is right for one
///   that will be fused into its neighbour. Evaluated only for an observer that prices: the
///   instrument prices in a run it does not time, so the expression may read values back.
///   Observation is suspended while evaluating it, so annotated helpers do not become model
///   entries. The expression must preserve model state and randomness needed by the forward pass.
///   On a sharded compute device of several members the instrument prices a second run, at the
///   lead's share, where `burn::instrument::tensor_bytes` and `tensor_dims` answer for the lead's
///   shards (see `burn::instrument::pricing_lead`).
/// * `backward`: the floor of this entry's backward, written and evaluated as `bounds` is, right
///   after it. Omitted, the backward's floor is `Bounds::backward` of `bounds`. A layer whose
///   backward computes only the gradients autodiff needs reads them with
///   `burn::instrument::gradient_bytes`.
///
/// The method must take `self` (the type names the component), and with a bare-path floor bind each
/// parameter to a plain name (the path is handed them by name). It may be an inherent method, a
/// trait method's implementation or a provided trait method, but not a required one (it has no
/// body to wrap), an `async fn` (its body runs across polls that interleave on one thread) or a
/// `const fn`. A parameter only the declaration reads does not warn as unused.
///
/// With no observer installed, the method runs its body after one thread-local read.
#[proc_macro_attribute]
pub fn compute(args: TokenStream, item: TokenStream) -> TokenStream {
    compute::expand(args.into(), item.into())
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
