#!/usr/bin/env bash
set -euo pipefail

fixture=$(cd "$(dirname "$0")" && pwd)
root=$(git -C "$fixture" rev-parse --show-toplevel)
app=$(mktemp -d)
trap 'rm -rf "$app"' EXIT

# A path dependency on Burn would bypass Cargo's source patch. Depend on the checkout's
# committed HEAD via Git, as a downstream application would.
source_url=$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())' "$root")
rev=$(git -C "$root" rev-parse HEAD)
version=$(cargo metadata --manifest-path "$root/Cargo.toml" --format-version 1 --no-deps |
    python3 -c 'import json, sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"] == "burn-external"))')
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target}"

cd "$app"
mkdir -p src binding/src
cp "$root/Cargo.lock" .
cp "$fixture/main.rs" src/main.rs
cat > Cargo.toml <<TOML
[workspace]

[package]
name = "external-backend-consumer"
version = "0.0.0"
edition = "2024"

[dependencies]
burn = { git = "$source_url", rev = "$rev", default-features = false, features = ["std", "external"] }
TOML

cat > binding/Cargo.toml <<TOML
[package]
name = "burn-external"
version = "$version"
edition = "2024"

[dependencies]
burn-flex = { git = "$source_url", rev = "$rev", default-features = false, features = ["std"] }
TOML
echo 'pub use burn_flex::Flex as External;' > binding/src/lib.rs

cp Cargo.toml unpatched.toml
cat >> Cargo.toml <<TOML

[patch."$source_url"]
burn-external = { path = "binding" }
TOML
cargo run

mv unpatched.toml Cargo.toml
cat > src/main.rs <<'RS'
use burn::{backend::ExternalDevice, tensor::Device};

fn main() {
    let _ = Device::external(ExternalDevice::Cuda(0));
}
RS
if cargo check --color never > diagnostic.log 2>&1; then
    echo "Device::external compiled without a provider patch" >&2
    exit 1
fi
if ! grep -Fq "Add your backend provider's \`burn-external\` patch to the workspace-root Cargo.toml" diagnostic.log; then
    cat diagnostic.log >&2
    exit 1
fi
