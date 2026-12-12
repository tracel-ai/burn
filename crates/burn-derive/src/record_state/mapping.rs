use super::{FieldKind, classify, optim_path};
use quote::quote;
use syn::{Data, DeriveInput, Fields};

pub(crate) fn derive_mapping(
    ast: &DeriveInput,
    packages: &[&str],
) -> syn::Result<proc_macro2::TokenStream> {
    let name = &ast.ident;
    let (impl_generics, ty_generics, where_clause) = ast.generics.split_for_impl();
    let Data::Struct(data) = &ast.data else {
        return Err(syn::Error::new_spanned(
            name,
            "StateMappable requires named struct fields",
        ));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new_spanned(
            name,
            "StateMappable requires named struct fields",
        ));
    };
    let mut mapped = Vec::new();
    for field in &fields.named {
        let ident = field.ident.as_ref().unwrap();
        let value = match classify(&field.ty)? {
            FieldKind::Tensor | FieldKind::Nested => {
                quote!(__optim::StateMappable::map_tensors(self.#ident, mapper))
            }
            FieldKind::OptionTensor | FieldKind::OptionNested(_) => {
                quote!(self.#ident.map(|s| __optim::StateMappable::map_tensors(s, mapper)))
            }
            FieldKind::VecTensor => quote!(self.#ident.into_iter()
                .map(|t| __optim::StateMappable::map_tensors(t, mapper)).collect()),
            FieldKind::Scalar | FieldKind::OptionScalar(_) => quote!(self.#ident),
        };
        mapped.push(quote!(#ident: #value));
    }
    let root = optim_path(packages)?;
    Ok(quote! {
        const _: () = {
            use #root as __optim;
            impl #impl_generics __optim::StateMappable for #name #ty_generics #where_clause {
                fn map_tensors<__M: __optim::OptimizerStateMapper>(self, mapper: &__M) -> Self {
                    Self { #(#mapped),* }
                }
            }
        };
    })
}
