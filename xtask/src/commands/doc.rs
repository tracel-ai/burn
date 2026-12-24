use std::path::{Path, PathBuf};

use tracel_xtask::{prelude::*, utils::process::run_process};

fn set_burn_device(device: &str) {
    // SAFETY: This is called in a single-threaded context within the xtask before spawning
    // child processes.
    unsafe {
        std::env::set_var("BURN_DEVICE", device);
    }
}

pub(crate) fn handle_command(
    mut args: DocCmdArgs,
    env: Environment,
    ctx: Context,
) -> anyhow::Result<()> {
    // The doc examples execute, so they need a device. flex is lightweight and portable, so
    // it is always available on the CI runners.
    set_burn_device("flex");

    // Read before the portable exclusions below, which never leave out a checked crate.
    let covers_workspace = covers_workspace(&args.target, &args.exclude);

    // Neither backend can link on the portable documentation runner. This also applies to
    // doctests: workspace feature unification would otherwise enable the HIP/CUDA runtime in
    // shared crates and make their doctest binaries link against unavailable system libraries.
    args.exclude
        .extend(vec!["burn-cuda".to_string(), "burn-rocm".to_string()]);

    // Execute documentation command on workspace
    base_commands::doc::handle_command(args.clone(), env.clone(), ctx.clone())?;

    // Specific additional commands to build other docs
    if args.get_command() == DocSubCommand::Build {
        // `burn` re-exports other members, and rustdoc only links to their sources if their docs
        // are already on disk. Cargo doesn't order that under `--no-deps`, so now that all of
        // them are, document `burn` again. The same selection keeps its features unchanged.
        if args.target == Target::Workspace && !args.exclude.iter().any(|name| name == "burn") {
            run_process(
                "cargo",
                &["clean", "-p", "burn"],
                None,
                None,
                "Failed to clean `burn` before documenting it again",
            )?;
            base_commands::doc::handle_command(args.clone(), env, ctx)?;
        }

        // burn-dataset
        build_helpers::custom_crates_doc_build(
            vec!["burn-dataset"],
            vec!["--all-features"],
            None,
            None,
            "All features",
        )?;
        // Without them, the published docs lose the Source button on re-exported items (#1244).
        if covers_workspace {
            verify_api_doc_source_links()?;
        } else {
            log::info!("skip: API doc source link check, the build is not the whole workspace");
        }
    }
    Ok(())
}

/// Only the workspace build documents every crate in one `cargo doc` run. It ignores `--only`.
fn covers_workspace(target: &Target, exclude: &[String]) -> bool {
    *target == Target::Workspace && exclude.is_empty()
}

fn doc_root() -> PathBuf {
    match std::env::var_os("CARGO_TARGET_DIR") {
        Some(dir) => PathBuf::from(dir).join("doc"),
        None => PathBuf::from("target/doc"),
    }
}

/// Pages that are re-exported through `burn` and must keep Source links into member crates.
const SOURCE_LINK_CHECKS: &[(&str, &str)] = &[
    ("burn/nn/struct.Linear.html", "src/burn_nn/"),
    ("burn/tensor/struct.Tensor.html", "src/burn_tensor/"),
];

fn verify_api_doc_source_links() -> anyhow::Result<()> {
    let root = doc_root();
    group!("Verify API doc source links");
    for &(page, needle) in SOURCE_LINK_CHECKS {
        ensure_source_link(&root, page, needle)?;
    }
    endgroup!();
    Ok(())
}

fn ensure_source_link(root: &Path, page: &str, needle: &str) -> anyhow::Result<()> {
    let path = root.join(page);
    let html = std::fs::read_to_string(&path).map_err(|err| {
        anyhow::anyhow!(
            "missing generated API docs at {} ({err}); build with `cargo xtask doc build` \
             (workspace `--no-deps`), not `cargo doc -p burn --no-deps` alone",
            path.display()
        )
    })?;
    if !heading_links_to(&html, needle) {
        anyhow::bail!(
            "{page} has no Source link containing `{needle}`. Document the re-exported member \
             crates in the same `cargo doc --workspace --no-deps` run and publish those crate \
             directories (and `src/`) with the burn.dev API docs. See issue #1244."
        );
    }
    log::info!("ok: {page} links to {needle}");
    Ok(())
}

/// Whether the item's own Source link, in the page heading, points at `needle`. Method links
/// elsewhere in the page can name the same crate, so they don't count.
fn heading_links_to(html: &str, needle: &str) -> bool {
    html.split_once(r#"<span class="sub-heading">"#)
        .and_then(|(_, rest)| rest.split_once("</div>"))
        .is_some_and(|(heading, _)| heading.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Trimmed from rustdoc 1.100.1 output for `burn::nn::Linear`.
    fn page(heading_link: &str) -> String {
        format!(
            r##"<div class="main-heading"><h1>Struct <span class="struct">Linear</span></h1><rustdoc-toolbar></rustdoc-toolbar><span class="sub-heading">{heading_link}</span></div><pre class="rust item-decl"></pre><a class="src rightside" href="../../src/burn_nn/modules/linear.rs.html#80">Source</a>"##
        )
    }

    #[test]
    fn heading_source_link_is_found() {
        let html = page(
            r##"<a class="src" href="../../src/burn_nn/modules/linear.rs.html#49">Source</a> "##,
        );

        assert!(heading_links_to(&html, "src/burn_nn/"));
    }

    #[test]
    fn method_source_links_do_not_count() {
        assert!(!heading_links_to(&page(""), "src/burn_nn/"));
    }

    #[test]
    fn check_runs_only_for_whole_workspace_builds() {
        let none: &[String] = &[];
        let some = &["burn-std".to_string()];

        assert!(covers_workspace(&Target::Workspace, none));
        assert!(!covers_workspace(&Target::Workspace, some));
        assert!(!covers_workspace(&Target::Examples, none));
    }

    #[test]
    fn check_skips_crate_by_crate_builds() {
        assert!(!covers_workspace(&Target::Crates, &[]));
        assert!(!covers_workspace(&Target::AllPackages, &[]));
    }
}
