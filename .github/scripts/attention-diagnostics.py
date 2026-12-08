"""Record cold CubeCL tuning and compilation for the slow Metal test groups."""

import argparse
import json
import os
import re
import resource
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Probe:
    name: str
    binary: str
    filters: tuple[str, ...]
    minutes: int


PROBES = (
    Probe("meshgrid", "tensor", ("tensor::float::grid::meshgrid::test_meshgrid",), 1),
    Probe(
        "forward-attention",
        "tensor",
        ("tensor::float::module::attention",),
        30,
    ),
    Probe("f32-attention-backward", "autodiff", ("autodiff::base::attention::",), 8),
    Probe("f16-attention-backward", "autodiff_f16", ("autodiff::base::attention::",), 12),
    Probe(
        "f32-convolution",
        "autodiff",
        (
            "autodiff::base::conv2d::test_conv2d_basic",
            "autodiff::base::conv2d::test_conv2d_complex",
            "autodiff::base::conv2d::test_conv2d_groups_depthwise_batched_multiplier",
            "autodiff::base::conv3d::test_conv3d_complex",
            "autodiff::base::conv_transpose2d::test_conv_transpose2d_complex_groups",
        ),
        6,
    ),
    Probe(
        "f16-average-pooling",
        "autodiff_f16",
        (
            "autodiff::base::avgpool1d::test_avg_pool1d_simple",
            "autodiff::base::avgpool1d::test_avg_pool1d_complex",
            "autodiff::base::avgpool2d::test_avg_pool2d_ceil_mode_nonuniform_gradient",
        ),
        4,
    ),
    Probe(
        "f32-matmul",
        "tensor",
        (
            "tensor::float::ops::matmul::test_float_matmul_d2",
            "tensor::float::ops::matmul::test_matmul_batched_transposed_rhs",
            "tensor::float::ops::matmul::test_float_matmul_vecmat_transposed_fused",
        ),
        5,
    ),
)


def test_executables(build_log):
    with build_log.open() as log:
        artifacts = (json.loads(line) for line in log)
        executables = {
            artifact["target"]["name"]: Path(artifact["executable"]).resolve()
            for artifact in artifacts
            if artifact.get("reason") == "compiler-artifact"
            and artifact.get("executable")
            and artifact["target"]["kind"] == ["test"]
        }
    missing = {probe.binary for probe in PROBES} - executables.keys()
    if missing:
        raise ValueError(f"Missing test binaries: {', '.join(sorted(missing))}")
    return executables


def tune_counts(tune_log):
    keys = listed = batched = timed = 0
    with tune_log.open() as log:
        for line in log:
            # A killed process may have written only part of its last record.
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            keys += 1
            listed += len(row["results"])
            batched += sum(
                "TuningStep" in event
                for event in (row["log_context"] or {}).get("events", [])
            )
            timed += sum("Ok" in result["outcome"] for result in row["results"])
    return keys, listed, batched, timed


def run_probe(probe, executable, directory, config):
    (directory / "target").mkdir(parents=True)
    (directory / "cubecl.toml").write_text(config)
    tune_log = directory / "tunes.jsonl"
    tune_log.touch()
    test_log = directory / "tests.log"
    print(f"Starting {probe.name} with a {probe.minutes}-minute cap", flush=True)
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with test_log.open("w") as log:
        try:
            status = subprocess.run(
                [executable, *probe.filters, "--test-threads", "4", "--nocapture"],
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=probe.minutes * 60,
            ).returncode
        except subprocess.TimeoutExpired:
            status = 124
            print("\nTest process reached its deadline", file=log)
    elapsed = time.monotonic() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
    output = test_log.read_text(errors="replace")
    print(output, flush=True)
    match = re.search(r"^running (\d+) tests?$", output, flags=re.MULTILINE)
    selected = int(match[1]) if match else 0
    finished = len(
        re.findall(r"^test .* \.\.\. (?:ok|FAILED|ignored)\b", output, flags=re.MULTILINE)
    )
    if status == 0 and not selected:
        print(f"No tests matched {probe.name}", flush=True)
        status = 1
    keys, listed, batched, timed = tune_counts(tune_log)
    if keys and not any(directory.glob("*.db")):
        print(f"Missing CubeCL environment database for {probe.name}", flush=True)
        status = status or 1
    row = (
        f"| {probe.name} | {elapsed:.1f}s | {cpu:.1f}s | {status} | "
        f"{finished}/{selected} | {keys} | {listed} | {batched} | {timed} |"
    )
    print(row, flush=True)
    return status, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_log", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    executables = test_executables(args.build_log)
    directory = args.results.resolve()
    directory.mkdir(parents=True)

    config = Path("crates/burn-backend-tests/cubecl.toml").read_text()
    # Basic logs keep the last kernel names even if the process is killed.
    # The environment database holds compilation timings and candidate details.
    config = config.replace(
        'file = "target/compilation.log", level = "full"',
        'file = "target/compilation.log", level = "basic"',
    )
    config += (
        '\n[environment]\npath = "local"\n[environment.records]\nlevel = "basic"\n'
        '\n[autotune.tunes]\nfile = "tunes.jsonl"\n'
    )

    summary = [
        "| Probe | Wall | Test CPU | Exit | Tests finished | Tune keys | Listed | In batches | Timed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    failed = False
    for probe in PROBES:
        status, row = run_probe(probe, executables[probe.binary], directory / probe.name, config)
        failed |= status != 0
        summary.append(row)
        (directory / "summary.md").write_text("\n".join(summary) + "\n")
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as file:
            file.write("\n".join(summary) + "\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
