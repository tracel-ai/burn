//! Runtime backend catalog shared by generated and handwritten dispatch paths.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{Ident, Token};

/// How a concrete backend participates in `#[backend_extension]`.
#[derive(PartialEq, Eq)]
pub enum ExtensionSupport {
    Native,
    Router,
    Unsupported,
}

pub struct BackendSpec {
    pub name: &'static str,
    pub cfg: &'static str,
    distributed: bool,
    pub extension: ExtensionSupport,
    unidirectional_transfer: bool,
}

pub const BACKENDS: &[BackendSpec] = &[
    BackendSpec {
        // Every cubecl runtime is this one backend; a device says which of them
        // it runs on. `cube_backend` is set when any of their features is.
        name: "Cube",
        cfg: "cube_backend",
        // A runtime without a transport between its devices emulates its collectives.
        distributed: true,
        extension: ExtensionSupport::Native,
        unidirectional_transfer: false,
    },
    BackendSpec {
        name: "Flex",
        cfg: "feature = \"flex\"",
        distributed: false,
        extension: ExtensionSupport::Native,
        unidirectional_transfer: false,
    },
    BackendSpec {
        name: "External",
        cfg: "feature = \"external\"",
        distributed: false,
        extension: ExtensionSupport::Unsupported,
        unidirectional_transfer: false,
    },
    BackendSpec {
        name: "Remote",
        cfg: "feature = \"remote\"",
        distributed: true,
        extension: ExtensionSupport::Router,
        unidirectional_transfer: false,
    },
    BackendSpec {
        name: "ShardedCompute",
        cfg: "feature = \"shard\"",
        distributed: false,
        extension: ExtensionSupport::Router,
        unidirectional_transfer: false,
    },
    BackendSpec {
        name: "Capture",
        cfg: "feature = \"capture\"",
        distributed: false,
        extension: ExtensionSupport::Native,
        // Capture is one-way and is handled by dedicated transfer arms.
        unidirectional_transfer: true,
    },
];

enum CatalogKind {
    Backends,
    Distributed,
    Matrix,
}

struct CatalogInput {
    kind: CatalogKind,
    callback: Ident,
    extra: TokenStream,
}

impl Parse for CatalogInput {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let kind: Ident = input.parse()?;
        let kind = match kind.to_string().as_str() {
            "backends" => CatalogKind::Backends,
            "distributed" => CatalogKind::Distributed,
            "matrix" => CatalogKind::Matrix,
            _ => {
                return Err(syn::Error::new_spanned(
                    kind,
                    "expected `backends`, `distributed`, or `matrix`",
                ));
            }
        };
        input.parse::<Token![,]>()?;
        let callback = input.parse()?;
        input.parse::<Token![;]>()?;
        let extra = input.parse()?;

        Ok(Self {
            kind,
            callback,
            extra,
        })
    }
}

pub fn expand(input: TokenStream) -> syn::Result<TokenStream> {
    let CatalogInput {
        kind,
        callback,
        extra,
    } = syn::parse2(input)?;

    let item = |backend: &BackendSpec| {
        let ident = format_ident!("{}", backend.name);
        let cfg: TokenStream = backend.cfg.parse().expect("valid backend cfg");
        quote! { [#ident, #cfg] }
    };
    let backends: Vec<_> = BACKENDS.iter().map(item).collect();
    let distributed: Vec<_> = BACKENDS
        .iter()
        .filter(|backend| backend.distributed)
        .map(item)
        .collect();
    let matrix: Vec<_> = BACKENDS
        .iter()
        .filter(|backend| !backend.unidirectional_transfer)
        .map(|source| {
            let source_name = source.name;
            let source = item(source);
            let destinations = BACKENDS
                .iter()
                .filter(|target| !target.unidirectional_transfer && target.name != source_name)
                .map(item);
            quote! { #source => [#(#destinations),*] }
        })
        .collect();

    Ok(match kind {
        CatalogKind::Backends => quote!(#callback! { #extra; #(#backends),* }),
        CatalogKind::Distributed => quote!(#callback! { #extra; #(#distributed),* }),
        CatalogKind::Matrix => quote!(#callback! { #extra; #(#matrix);* }),
    })
}
