use super::codegen_struct::ModuleFieldType;
use syn::{DeriveInput, Field, Generics, Ident, Type, ext::IdentExt, parse_quote, visit::Visit};

/// Infer requirements from field types, not from every generic appearing inside them.
/// A `Wrapper<T>` can implement Module without requiring `T: Module`.
pub(crate) fn module_generics(
    ast: &DeriveInput,
    fields: Vec<(&Field, &ModuleFieldType)>,
) -> Generics {
    let mut generics = ast.generics.clone();
    let predicates = &mut generics.make_where_clause().predicates;
    // Debug may be derived separately and impose its own generic bounds. Send is a
    // property of the whole type, including skipped fields.
    predicates.push(parse_quote!(Self: core::fmt::Debug + Send));
    for (field, kind) in fields {
        // A concrete field type constrains no generic: its bound is either true or broken in
        // the generated bodies, which check it anyway. As a predicate, it can only make the
        // impl depend on itself, as types that are recursive through each other do.
        let bound_types = field_bound_types(&field.ty, &ast.ident)
            .into_iter()
            .filter(|ty| mentions_generic(ty, &ast.generics));
        for ty in bound_types {
            if kind.is_module {
                predicates
                    .push(parse_quote!(#ty: burn::module::Module + burn::module::ModuleDisplay));
            } else {
                predicates.push(parse_quote!(#ty: Clone + core::fmt::Debug + Send));
            }
        }
    }
    generics
}

fn field_bound_types<'a>(ty: &'a Type, name: &syn::Ident) -> Vec<&'a Type> {
    if !contains_self(ty, name) {
        return vec![ty];
    }

    // Vec<Self>: Module would make proving Self: Module depend on itself.
    // For recursive containers, only bound the non-recursive components (e.g.
    // M in Vec<(M, Self)>). Check the recursive field in the generated bodies,
    // where the current impl is available. Custom recursive wrappers may need
    // explicit bounds because their requirements cannot be inferred syntactically.
    match ty {
        Type::Path(path) if path.qself.is_none() => {
            let segment = path.path.segments.last().unwrap();
            if matches!(segment.ident.to_string().as_str(), "Box" | "Option" | "Vec")
                && let syn::PathArguments::AngleBracketed(args) = &segment.arguments
            {
                args.args
                    .iter()
                    .filter_map(|arg| match arg {
                        syn::GenericArgument::Type(ty) => Some(ty),
                        _ => None,
                    })
                    .flat_map(|ty| field_bound_types(ty, name))
                    .collect()
            } else {
                Vec::new()
            }
        }
        Type::Tuple(tuple) => tuple
            .elems
            .iter()
            .flat_map(|ty| field_bound_types(ty, name))
            .collect(),
        Type::Array(array) => field_bound_types(&array.elem, name),
        Type::Paren(paren) => field_bound_types(&paren.elem, name),
        Type::Group(group) => field_bound_types(&group.elem, name),
        _ => Vec::new(),
    }
}

fn same_ident(left: &Ident, right: &Ident) -> bool {
    left.unraw() == right.unraw()
}

/// Whether `ty` depends on a generic parameter, directly or through `Self`.
fn mentions_generic(ty: &Type, generics: &Generics) -> bool {
    struct Finder<'a> {
        generics: &'a Generics,
        found: bool,
    }
    impl<'ast> Visit<'ast> for Finder<'_> {
        fn visit_type_path(&mut self, ty: &'ast syn::TypePath) {
            // In `<Self as Trait>::Child`, Self carries the enclosing type's generics.
            if ty.qself.is_none()
                && ty.path.leading_colon.is_none()
                && let Some(first) = ty.path.segments.first()
                && (first.ident == "Self"
                    || self.generics.params.iter().any(|param| match param {
                        syn::GenericParam::Type(t) => same_ident(&t.ident, &first.ident),
                        syn::GenericParam::Const(c) => same_ident(&c.ident, &first.ident),
                        syn::GenericParam::Lifetime(_) => false,
                    }))
            {
                self.found = true;
            }
            syn::visit::visit_type_path(self, ty);
        }

        fn visit_expr_path(&mut self, expr: &'ast syn::ExprPath) {
            // A const parameter used as an array length or a const argument.
            if let Some(ident) = expr.path.get_ident()
                && self
                    .generics
                    .const_params()
                    .any(|c| same_ident(&c.ident, ident))
            {
                self.found = true;
            }
            syn::visit::visit_expr_path(self, expr);
        }

        fn visit_lifetime(&mut self, lifetime: &'ast syn::Lifetime) {
            if self
                .generics
                .lifetimes()
                .any(|l| same_ident(&l.lifetime.ident, &lifetime.ident))
            {
                self.found = true;
            }
        }
    }
    if generics.params.is_empty() {
        return false;
    }
    let mut finder = Finder {
        generics,
        found: false,
    };
    finder.visit_type(ty);
    finder.found
}

fn contains_self(ty: &Type, name: &syn::Ident) -> bool {
    struct Finder<'a> {
        name: &'a syn::Ident,
        found: bool,
    }
    impl<'ast> Visit<'ast> for Finder<'_> {
        fn visit_type_path(&mut self, ty: &'ast syn::TypePath) {
            // A projection is not the enclosing type, even when its name or
            // qualified self type matches (e.g. <Node<T> as Trait>::Child).
            if ty.qself.is_some() {
                return;
            }
            // Only bare Self or Node<T> identify recursion syntactically.
            // T::Node and other::Node<T> must retain their field bounds.
            if ty.path.leading_colon.is_none()
                && ty.path.segments.len() == 1
                && ty
                    .path
                    .segments
                    .first()
                    .is_some_and(|s| s.ident == "Self" || same_ident(&s.ident, self.name))
            {
                self.found = true;
            }
            syn::visit::visit_type_path(self, ty);
        }
    }
    let mut finder = Finder { name, found: false };
    finder.visit_type(ty);
    finder.found
}

#[cfg(test)]
mod tests {
    use super::{contains_self, mentions_generic};
    use syn::{Generics, parse_quote};

    #[test]
    fn concrete_types_mention_no_generic() {
        let generics: Generics = parse_quote!(<T, const N: usize>);
        assert!(!mentions_generic(&parse_quote!(Vec<Step>), &generics));
        assert!(!mentions_generic(&parse_quote!(other::T), &generics));
    }

    #[test]
    fn types_naming_a_parameter_mention_it() {
        let generics: Generics = parse_quote!(<'a, T, const N: usize>);
        assert!(mentions_generic(&parse_quote!(Vec<T>), &generics));
        assert!(mentions_generic(&parse_quote!(T::Child), &generics));
        assert!(mentions_generic(&parse_quote!([Step; N]), &generics));
        assert!(mentions_generic(&parse_quote!(&'a Step), &generics));
    }

    #[test]
    fn generic_names_ignore_raw_identifier_syntax() {
        let generics: Generics = parse_quote!(<'a, T, const N: usize>);
        assert!(mentions_generic(&parse_quote!(r#T), &generics));
        assert!(mentions_generic(&parse_quote!([Step; r#N]), &generics));
        assert!(mentions_generic(&parse_quote!(&'r#a Step), &generics));
    }

    #[test]
    fn recursive_type_names_ignore_raw_identifier_syntax() {
        assert!(contains_self(
            &parse_quote!(Vec<r#Tree<r#T>>),
            &parse_quote!(Tree)
        ));
    }

    #[test]
    fn projection_from_enclosing_type_is_not_recursive() {
        assert!(!contains_self(
            &parse_quote!(<Node<T> as HasNode>::Child),
            &parse_quote!(Node)
        ));
    }

    #[test]
    fn qualified_type_with_enclosing_name_is_not_recursive() {
        assert!(!contains_self(
            &parse_quote!(other::Node<T>),
            &parse_quote!(Node)
        ));
    }

    #[test]
    fn absolute_type_with_enclosing_name_is_not_recursive() {
        assert!(!contains_self(
            &parse_quote!(::Node<T>),
            &parse_quote!(Node)
        ));
    }
}
