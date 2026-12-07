use crate::shared::dependency_path;
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::{DeriveInput, parse_quote};

pub(crate) fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let ir = dependency_path("burn-ir")
        .or_else(|| dependency_path("burn").map(|burn| quote!(#burn::backend::ir)))
        .ok_or_else(|| {
            syn::Error::new(
                Span::call_site(),
                "deriving `IrBackend` requires a direct dependency on `burn-ir` or on `burn` with the `extension` and `ir` features",
            )
        })?;
    let name = input.ident;
    let mut generics = input.generics;
    generics
        .make_where_clause()
        .predicates
        .push(parse_quote!(Self: #ir::__Backend));
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();

    let conversions = ["Float", "Int", "Bool", "Quantized"].map(|kind| {
        let lower = kind.to_lowercase();
        let variant = format_ident!("{kind}");
        let primitive = format_ident!("{kind}TensorPrimitive");
        let unpack = format_ident!("{lower}_tensor");
        let pack = format_ident!("{lower}_tensor_handle");
        quote! {
            fn #unpack(handle: #ir::TensorHandle<Self::Handle>) -> Self::#primitive {
                match handle.handle {
                    #ir::HandleKind::#variant(tensor) => tensor,
                    other => ::core::panic!("Expected {} handle, got {}", #lower, other.name()),
                }
            }

            fn #pack(tensor: Self::#primitive) -> Self::Handle {
                #ir::HandleKind::#variant(tensor)
            }
        }
    });

    Ok(quote! {
        impl #impl_generics #ir::IrBackend for #name #ty_generics #where_clause {
            type Handle = #ir::HandleKind<Self>;
            #(#conversions)*
        }
    })
}
