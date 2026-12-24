# API Docs Source Links

The API reference on [burn.dev/docs](https://burn.dev/docs/burn/) is rustdoc HTML. Items that
`burn` re-exports from member crates (for example `burn::nn::Linear` from `burn-nn`) only get a
**Source** button when those member crates are documented in the same `cargo doc` run and their
generated pages (including `src/<crate>/...`) are published next to `burn/`.

## Broken build

```bash
cargo doc -p burn --no-deps
```

This expands re-exports into the `burn` docs, but rustdoc cannot emit Source links into
`burn-nn`, `burn-tensor`, and the other member crates. The hosted site then looks like docs.rs
without the Source control for those items.

## Correct build

Use the workspace documentation command (what CI runs):

```bash
cargo xtask doc build
```

That runs `cargo doc --workspace --no-deps` (with CUDA/ROCm crates excluded on the portable
runner), documents `burn` again, documents dataset features, then checks that representative
re-exported pages still have their own Source link into the defining crate.

Cargo does not wait for a member crate's docs before documenting `burn` under `--no-deps`, so the
command then documents `burn` a second time, once all of them are on disk. Check locally with this
full build: a plain `cargo doc` run, including one over a hand-picked set of crates with `-p`, can
miss Source links from a clean build.

## Publishing burn.dev

Publish the full rustdoc output that includes:

- `burn/` and every documented member crate directory that `burn` re-exports
- the shared `src/` tree for those crates
- `static.files/` and the usual rustdoc assets

Uploading only `burn/` and `src/burn/` regenerates the missing-Source regression tracked in
[#1244](https://github.com/tracel-ai/burn/issues/1244).
