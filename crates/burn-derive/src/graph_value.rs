use crate::shared::dependency_path;
use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Error, Member, parse_quote};

pub(crate) fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let name = input.ident;
    let Data::Struct(data) = input.data else {
        return Err(Error::new_spanned(name, "GraphValue requires a struct"));
    };
    if data.fields.is_empty() {
        return Err(Error::new_spanned(
            name,
            "GraphValue needs at least one field",
        ));
    }
    let tensor = dependency_path("burn-tensor")
        .or_else(|| dependency_path("burn").map(|burn| quote!(#burn::tensor)))
        .or_else(|| dependency_path("burn-core").map(|core| quote!(#core::tensor)))
        .ok_or_else(|| Error::new_spanned(&name, "GraphValue requires burn or burn-tensor"))?;
    let mut generics = input.generics;
    let members = data
        .fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            let ty = &field.ty;
            generics
                .make_where_clause()
                .predicates
                .push(parse_quote!(#ty: #tensor::GraphValue));
            field
                .ident
                .clone()
                .map(Member::Named)
                .unwrap_or_else(|| Member::Unnamed(index.into()))
        })
        .collect::<Vec<_>>();
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    Ok(quote! {
        impl #impl_generics #tensor::GraphValue for #name #ty_generics #where_clause {
            fn encode(self, tensors: &mut #tensor::GraphTensors) {
                #(#tensor::GraphValue::encode(self.#members, tensors);)*
            }

            fn decode(tensors: &mut #tensor::GraphTensors) -> Self {
                Self { #(#members: #tensor::GraphValue::decode(tensors)),* }
            }
        }
    })
}
