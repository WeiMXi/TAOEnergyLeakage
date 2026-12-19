#!/usr/bin/env python3
"""Prepare only validated 223.15 K matrices, the folded CSV and checksums."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from coincidence_matrix_io import MAX_SHARD_EVENTS, _identity, read_matrices, runs, write_matrices
from coincidence_response import _reject_constant, _unique_object

TOTAL = 100_000_000
NAME = "TAO_223.15K_FV800_FV650_100M"


def _digest(value, *, newline=""):
    return hashlib.sha256((_identity(value) + newline).encode("utf-8")).hexdigest()


def validate_campaign_plan(manifest, records, plan_path):
    """Verify a custom production plan and its embedded shard receipts."""
    with plan_path.open(encoding="utf-8") as stream:
        plan = json.load(stream, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
    plan_digest = plan.pop("spec_sha256")
    shards = plan["shards"]
    inputs = manifest.get("merge", {}).get("inputs", [])
    if (plan["total_events"] != TOTAL
            or plan_digest != _digest(plan)
            or len(shards) != plan["jobs"] or len(shards) != len(records) or len(shards) != len(inputs)):
        raise ValueError("Campaign plan does not match the merged matrix")
    if plan["source_table"]["manifest"] != manifest["source_manifest"]:
        raise ValueError("Campaign plan source differs from the merged matrix")

    configuration_digest = _digest(manifest["configuration"])
    cuts_digest = _digest(manifest["cuts"])
    source_digest = _digest(manifest["source_manifest"])
    for index, (shard, run, entry) in enumerate(zip(shards, records, inputs)):
        job, seed, events = shard["job_id"], shard["seed"], shard["events"]
        identity = (job, seed, events)
        receipt_record = entry["acceptance_receipt"]
        receipt = receipt_record["content"]
        validation = receipt["validation"]
        embedded = entry["manifest"]
        if (type(events) is not int or not 0 < events <= MAX_SHARD_EVENTS
                or shard["index"] != index or receipt["index"] != index
                or (run["job_id"], run["seed"], run["generated_events"]) != identity
                or (embedded["job_id"], embedded["seed"], embedded["generated_events"]) != identity
                or (receipt["job_id"], receipt["seed"], validation["generated_events"]) != identity
                or (validation["job_id"], validation["seed"]) != (job, seed)
                or receipt["spec_sha256"] != plan_digest
                or receipt_record["sha256"] != _digest(receipt, newline="\n")
                or receipt["files"]["output"] != {"path": shard["output"], "sha256": entry["sha256"]}
                or entry["input"] != shard["output"]
                or validation["configuration_sha256"] != configuration_digest
                or validation["cuts_sha256"] != cuts_digest
                or validation["source_manifest_sha256"] != source_digest):
            raise ValueError(f"Shard {index} disagrees with its plan or acceptance receipt")
        # Older receipt writers recorded the default shard size in the outer
        # field. Require all independent records above to agree on the actual size.
        if type(receipt["generated_events"]) is not int or receipt["generated_events"] not in (events, MAX_SHARD_EVENTS):
            raise ValueError(f"Unexpected outer event count in receipt {index}")


def sanitize(response):
    m = response.manifest
    cfg = m["configuration"]
    if cfg["material_temperature_kelvin"] != 223.15:
        raise ValueError("Expected 223.15 K")
    cfg.pop("source_table", None)
    # Retain scientific run records, excluding local receipts and nested paths.
    if "merge" in m:
        m["merge"].pop("inputs", None)
        m["merge"]["nonadditive_diagnostics"] = "Per-run values retained in runs"
    for index, run in enumerate(runs(m)):
        run["job_id"] = f"run-{index + 1:03d}"
    source = m["source_manifest"]
    if (source.get("isotopes") != ["U235", "U238", "Pu239", "Pu241"]
            or source.get("fission_weights") != [0.58, 0.07, 0.30, 0.05]
            or source.get("source_schema_version") != 2):
        raise ValueError("Unexpected fission fractions")
    allowed = ("source_schema_version", "isotopes", "fission_weights", "angle_frame",
               "energy_density", "support_mev", "mass_mev", "energy_step_mev",
               "cosine_nodes", "total_sigma_multiplications", "angular_normalization")
    m["source_manifest"] = {key: source[key] for key in allowed}

    def check(value):
        if isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str) and (value.startswith(("/", "~", "file:")) or
                                         "\\" in value or "../" in value):
            raise ValueError("Local path detected in public metadata")
    check(m)


def prepare(source, dest, *, campaign_plan=None):
    response = read_matrices(source, expected_events=TOTAL)
    records = runs(response.manifest)
    if campaign_plan is not None:
        validate_campaign_plan(response.manifest, records, campaign_plan)
    elif (len(records) != 100 or any(r["generated_events"] != 1_000_000 for r in records)
            or {r["seed"] for r in records} != set(range(2026110000, 2026110100))):
        raise ValueError("Unexpected production partition")
    if "Selected_FV650" not in response.stages:
        raise ValueError("Missing FV650")
    sanitize(response)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        root = folder / (NAME + ".root")
        write_matrices(root, response)
        del response
        csv = root.with_suffix(".csv")
        subprocess.run([sys.executable, str(Path(__file__).with_name("fold_leakage_spectrum.py")),
                        "--matrices", str(root), "--output", str(csv),
                        "--expected-events", str(TOTAL)], check=True)
        with (folder / "SHA256SUMS").open("x") as sums:
            for path in (root, csv):
                with path.open("rb") as stream:
                    print(hashlib.file_digest(stream, "sha256").hexdigest(), path.name,
                          sep="  ", file=sums)
        folder.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--campaign-plan", type=Path,
                        help="original production plan for a custom shard layout")
    args = parser.parse_args()
    prepare(args.source, args.destination, campaign_plan=args.campaign_plan)
