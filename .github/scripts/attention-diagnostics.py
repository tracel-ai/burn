"""Run the same attention tests with cold and warm CubeCL autotune caches."""

import argparse
import json
import os
import resource
import subprocess
import time
from pathlib import Path


TESTS = (
    "tensor::float::module::attention::test_attention_causal_chunk",
    "tensor::float::module::attention::test_attention_decode_steps",
)


def tensor_executable(build_log):
    with build_log.open() as log:
        artifacts = (json.loads(line) for line in log)
        executables = [
            Path(artifact["executable"]).resolve()
            for artifact in artifacts
            if artifact.get("reason") == "compiler-artifact"
            and artifact.get("executable")
            and artifact["target"]["kind"] == ["test"]
            and artifact["target"]["name"] == "tensor"
        ]
    if len(executables) != 1:
        raise ValueError(f"Expected one tensor test binary, found {len(executables)}")
    return executables[0]


def native_tune_counts(tune_log):
    rows = [
        json.loads(line)
        for line in tune_log.read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]
    native = [
        row for row in rows
        if isinstance(row["key"], dict)
        and {"queries", "keys", "kv_heads", "masked"} <= row["key"].keys()
    ]
    listed = sum(len(row["results"]) for row in native)
    batched = sum(
        "TuningStep" in event
        for row in native
        for event in (row["log_context"] or {}).get("events", [])
    )
    timed = sum("Ok" in result["outcome"] for row in native for result in row["results"])
    return len(native), listed, batched, timed


def run_probe(executable, directory, config, phase, timeout):
    tune_log = directory / f"{phase}-tunes.jsonl"
    tune_log.touch()
    (directory / "cubecl.toml").write_text(
        config + f'\n[autotune.tunes]\nfile = "{tune_log.name}"\n'
    )
    test_log = directory / f"{phase}-tests.log"
    print(f"Starting {phase} run with a {timeout // 60}-minute cap", flush=True)
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with test_log.open("w") as log:
        try:
            status = subprocess.run(
                [executable, *TESTS, "--exact", "--test-threads", "4", "--nocapture"],
                cwd=directory,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            ).returncode
        except subprocess.TimeoutExpired:
            status = 124
            print("Test process reached its deadline", file=log)
    elapsed = time.monotonic() - started
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime
    output = test_log.read_text(errors="replace")
    print(output, flush=True)
    if status == 0 and f"running {len(TESTS)} tests" not in output.splitlines():
        print("The tensor test binary did not run both attention tests", flush=True)
        status = 1
    compilation_log = directory / "target" / "compilation.log"
    if compilation_log.exists():
        compilation_log.rename(directory / f"{phase}-compilation.log")
    keys, listed, batched, timed = native_tune_counts(tune_log)
    if status == 0 and phase == "cold" and not any(directory.glob("*.db")):
        print("The cold run produced no CubeCL environment database", flush=True)
        status = 1
    row = (
        f"| {phase} | {elapsed:.1f}s | {cpu:.1f}s | {status} | {keys} | "
        f"{listed} | {batched} | {timed} |"
    )
    return status, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_log", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    executable = tensor_executable(args.build_log)
    directory = args.results.resolve()
    (directory / "target").mkdir(parents=True)

    config = Path("crates/burn-backend-tests/cubecl.toml").read_text()
    # Both processes share the recorded environment. Kernel artifact caching
    # defaults to off, as in the regular backend test configuration.
    config += '\n[environment]\npath = "local"\n[environment.records]\nlevel = "basic"\n'

    summary = [
        "| CubeCL tune cache | Wall | Test CPU | Exit | Native tune keys | Listed | In batches | Timed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for phase, timeout in (("cold", 12 * 60), ("warm", 3 * 60)):
        status, row = run_probe(executable, directory, config, phase, timeout)
        summary.append(row)
        if status:
            break
    report = "\n".join(summary) + "\n"
    print(report)
    (directory / "summary.md").write_text(report)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as file:
            file.write(report)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
