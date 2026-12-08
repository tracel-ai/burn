//! The components open on each thread, which an operation recorded inside them keeps.

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use std::sync::Arc;

use crate::{Bounds, Declaration};

std::thread_local! {
    static INNERMOST: RefCell<Option<Arc<OpenComponent>>> = const { RefCell::new(None) };
}

/// A component open on a thread, as its entry declared it, with the one it was entered inside.
#[derive(Debug)]
pub struct OpenComponent {
    pub label: String,
    pub variant: Option<String>,
    pub site: &'static str,
    /// The bounds of its backward.
    pub backward: Option<Bounds>,
    pub parent: Option<Arc<OpenComponent>>,
}

/// The innermost component open on this thread, or `None` outside every one.
pub fn innermost_open() -> Option<Arc<OpenComponent>> {
    INNERMOST.with(|innermost| innermost.borrow().clone())
}

/// Opens `declared` inside the innermost open component, with `backward` as the bounds of its
/// backward.
pub fn open(declared: &Declaration<'_>, backward: Option<Bounds>) {
    INNERMOST.with(|innermost| {
        let parent = innermost.borrow_mut().take();
        *innermost.borrow_mut() = Some(Arc::new(OpenComponent {
            label: declared.label.into(),
            variant: declared.variant.map(Into::into),
            site: declared.site,
            backward,
            parent,
        }));
    });
}

/// Closes the innermost open component.
///
/// # Assumptions
///
/// A component is open on this thread.
pub fn close_innermost() {
    INNERMOST.with(|innermost| {
        let closed = innermost
            .borrow_mut()
            .take()
            .expect("a component is closed only by the tag that opened it");
        *innermost.borrow_mut() = closed.parent.clone();
    });
}

/// The components from the outermost down to `innermost`, empty where there is none.
pub fn path_to(innermost: Option<Arc<OpenComponent>>) -> Vec<Arc<OpenComponent>> {
    let mut path = Vec::new();
    let mut at = innermost;
    while let Some(component) = at {
        at = component.parent.clone();
        path.push(component);
    }
    path.reverse();
    path
}
