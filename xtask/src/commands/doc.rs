use std::path::{Path, PathBuf};

use tracel_xtask::prelude::*;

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

    // Neither backend can link on the portable documentation runner. This also applies to
    // doctests: workspace feature unification would otherwise enable the HIP/CUDA runtime in
    // shared crates and make their doctest binaries link against unavailable system libraries.
    args.exclude
        .extend(vec!["burn-cuda".to_string(), "burn-rocm".to_string()]);

    // Execute documentation command on workspace
    base_commands::doc::handle_command(args.clone(), env, ctx)?;

    // Specific additional commands to build other docs
    if args.get_command() == DocSubCommand::Build {
        // burn-dataset
        build_helpers::custom_crates_doc_build(
            vec!["burn-dataset"],
            vec!["--all-features"],
            None,
            None,
            "All features",
        )?;
        // Workspace `--no-deps` docs must still document member crates that `burn` re-exports,
        // otherwise rustdoc omits Source links for those items (see #1244).
        verify_api_doc_source_links()?;
    }
    Ok(())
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
    if !html.contains(needle) {
        anyhow::bail!(
            "{page} has no Source link containing `{needle}`. Document the re-exported member \
             crates in the same `cargo doc --workspace --no-deps` run and publish those crate \
             directories (and `src/`) with the burn.dev API docs. See issue #1244."
        );
    }
    log::info!("ok: {page} links to {needle}");
    Ok(())
}
