use proc_macro_crate::{FoundCrate, crate_name};
use proc_macro2::{Ident, Span, TokenStream};
use quote::quote;

pub(crate) fn dependency_path(package: &str) -> Option<TokenStream> {
    Some(match crate_name(package).ok()? {
        FoundCrate::Itself => quote!(crate),
        FoundCrate::Name(name) => {
            let ident = Ident::new_raw(&name, Span::call_site());
            quote!(::#ident)
        }
    })
}
