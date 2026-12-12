#!/usr/bin/env python3
"""Independent, fail-closed 100 x 1M true-coincidence matrix campaign.

Shard 0 is real production: it runs alone and gates the remaining 99 shards.
--stop 1 runs only that gate; --resume audits all accepted ROOT content before
continuing. Failed/partial attempts are preserved, never retried automatically.
--dry-run prints the immutable plan without reserving a directory or running G4.
No transport executes on import. Relative paths are relative to TAOLeakage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

# Reuse only durable filesystem/JSON/source/timing helpers, not the old campaign
# class or its HC physics. Its code is itself part of the frozen input contract.
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from run_production import (
    BASE, CampaignError, _campaign_lock, _publish_file, _read_json,
    _validate_statistics, _write_json, absolute_path, canonical_json,
    file_digest, json_digest, load_source_manifest,
)

JOBS = 100
EVENTS_PER_JOB = 1_000_000
TOTAL_EVENTS = 100_000_000
SEED_BASE = 2_026_110_000
SCHEMA = "tao-coincidence-matrices-v1"
TIMED_RUNNER = SCRIPTS / "run_timed.py"
ENVIRONMENT_WRAPPER = SCRIPTS / "with_environment.sh"
MERGER = BASE / "tools" / "merge_coincidence_matrices.py"
THREAD_ENVIRONMENT = {
    name: "1" for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    )
}
FIXED_ARGUMENTS = [
    "--production-matrices", "--ls-composition", "gdls", "--density", "0.916",
    "--gd-mass-fraction", "0.001", "--proposal-flat-fraction", "0.5",
    "--prompt-window-ns", "200", "--horizon-us", "200",
]
FIXED_CONFIGURATION = {
    "production_matrices": True, "ls_composition": "gdls", "density_g_cm3": 0.916,
    "gd_mass_fraction": 0.001, "neutrino_source": "cylinder",
    "core_center_mm": [-43200, 0, 0], "core_radius_mm": 1850, "core_height_mm": 4200,
    "ls_radius_mm": 900, "source_radius_mm": 800, "world_radius_mm": 1200,
    "proposal_flat_fraction": 0.5, "prompt_window_ns": 200,
    "transport_horizon_ns": 200000,
    "capture_model": "G4NeutronRadCaptureHP 0..20 MeV",
    "neutron_physics": "HP elastic + radiative capture only; no inelastic/fission",
}
FIXED_CUTS = {
    "time_min_ns": 2000, "time_max_ns": 100000, "distance_max_mm": 500,
    "delayed_min_mev": 4, "delayed_max_mev": 10, "prompt_radius_max_mm": 800,
    "boundaries": "strict", "muon_veto": False,
}


@dataclasses.dataclass(frozen=True)
class RunOptions:
    """Frozen scientific inputs and operational, non-scientific controls."""

    campaign_dir: Path
    source_table: Path
    executable: Path = BASE / "build-g4-1143" / "tao_coincidence_pilot"
    workers: int = 6
    stop: int = JOBS
    resume: bool = False
    verify_only: bool = False
    dry_run: bool = False
    heartbeat_seconds: float = 30.0


def helper_paths() -> list[Path]:
    """All imported scientific and orchestration code frozen by this runner."""
    return [
        Path(__file__), SCRIPTS / "run_production.py", TIMED_RUNNER,
        ENVIRONMENT_WRAPPER, BASE / "tools" / "source_contract.py",
        BASE / "tools" / "coincidence_matrix_io.py",
        BASE / "tools" / "coincidence_response.py",
        BASE / "tools" / "merge_weighted.py",
        BASE / "tools" / "weighted_response.py",
        BASE / "tools" / "response_io.py", MERGER,
    ]


def _options_check(options: RunOptions) -> None:
    if type(options.workers) is not int or not 1 <= options.workers <= 16:
        raise CampaignError("--workers must be in [1,16]; scientific partition remains 100 x 1M")
    if type(options.stop) is not int or not 1 <= options.stop <= JOBS:
        raise CampaignError("--stop must be in [1,100], exclusive logical index")
    if options.verify_only and not options.resume:
        raise CampaignError("--verify-only requires --resume")
    if not math.isfinite(options.heartbeat_seconds) or options.heartbeat_seconds <= 0:
        raise CampaignError("--heartbeat-seconds must be finite and positive")
    if options.dry_run and (options.resume or options.verify_only):
        raise CampaignError("--dry-run is a new-plan-only operation")


def _assert_match(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    for key, value in expected.items():
        candidate = actual.get(key)
        if (key not in actual or candidate != value
                or isinstance(value, bool) and type(candidate) is not bool
                or isinstance(value, (int, float)) and not isinstance(value, bool)
                and (isinstance(candidate, bool) or not isinstance(candidate, (int, float)))):
            raise CampaignError(f"{label} mismatch: {key}; expected {value!r}")


def build_spec(options: RunOptions, source_manifest: dict[str, Any]) -> dict[str, Any]:
    """Hash immutable inputs, scientific contract, and all 100 exact commands."""
    _options_check(options)
    campaign, source, executable = map(absolute_path, (
        options.campaign_dir, options.source_table, options.executable,
    ))
    for path in (campaign, source, executable):
        if any(parent.is_symlink() for parent in (path, *path.parents)):
            raise CampaignError(f"Symlink path/ancestor forbidden: {path}")
    if not isinstance(source_manifest, dict):
        raise CampaignError("Source manifest must be an object")
    canonical_json(source_manifest)
    if not os.access(executable, os.X_OK):
        raise CampaignError(f"Executable is not executable: {executable}")
    frozen = [{"path": str(absolute_path(p)), "sha256": file_digest(absolute_path(p))}
              for p in helper_paths()]
    identity = {
        "schema": "tao-coincidence-campaign-v1", "campaign_dir": str(campaign),
        "jobs": JOBS, "events_per_job": EVENTS_PER_JOB, "total_events": TOTAL_EVENTS,
        "seed_base": SEED_BASE, "working_directory": str(BASE),
        "python_executable": os.path.abspath(sys.executable),
        "source_table": {"path": str(source), "sha256": file_digest(source),
                         "manifest": source_manifest, "manifest_sha256": json_digest(source_manifest)},
        "executable": {"path": str(executable), "sha256": file_digest(executable)},
        "helpers": frozen, "thread_environment": THREAD_ENVIRONMENT,
        "environment_overrides": {key: value for key, value in sorted(os.environ.items())
                                  if key.startswith("TAO_") or key.startswith("G4") or key in
                                  {"ROOTSYS", "LD_LIBRARY_PATH"}},
        "configuration_contract": FIXED_CONFIGURATION, "cuts_contract": FIXED_CUTS,
    }
    arguments = FIXED_ARGUMENTS + ["--source-table", str(source)]
    identity["configuration_arguments"] = arguments
    prefix = json_digest(identity)[:20]
    shards = []
    for index in range(JOBS):
        directory = campaign / "shards" / f"shard-{index:03d}"
        shard = {"index": index, "job_id": f"coincidence-{prefix}-shard-{index:03d}",
                 "seed": SEED_BASE + index, "events": EVENTS_PER_JOB, "directory": str(directory)}
        for key, filename in (("output", "output.root"), ("log", "run.log"), ("stats", "stats.json")):
            shard[key] = str(directory / filename)
            stem, suffix = filename.rsplit(".", 1)
            shard[f"temporary_{key}"] = str(directory / f"{stem}.incomplete.{suffix}")
        physics_command = [str(executable), *arguments, "--events", str(EVENTS_PER_JOB),
                           "--job-id", shard["job_id"], "--seed", str(shard["seed"]),
                           "--output", shard["temporary_output"]]
        # The timing wrapper measures the environment wrapper's exec'ed command;
        # no shell quoting or ambient shell activation is required.
        shard["command"] = ["/bin/bash", str(ENVIRONMENT_WRAPPER), *physics_command]
        shards.append(shard)
    spec = {**identity, "shards": shards}
    spec["spec_sha256"] = json_digest(spec)
    validate_plan(spec)
    return spec


def validate_plan(spec: dict[str, Any]) -> None:
    """Reject duplicate or changed partition, seed, identity and spec digest."""
    _assert_match(spec, {"jobs": JOBS, "events_per_job": EVENTS_PER_JOB,
                         "total_events": TOTAL_EVENTS, "seed_base": SEED_BASE}, "Partition")
    shards = spec.get("shards")
    if not isinstance(shards, list) or len(shards) != JOBS:
        raise CampaignError("Expected exactly 100 logical shards")
    identities: set[str] = set()
    for index, shard in enumerate(shards):
        if (shard.get("index") != index or shard.get("events") != EVENTS_PER_JOB
                or type(shard.get("seed")) is not int or shard["seed"] != SEED_BASE + index):
            raise CampaignError("Shard indices/events/seeds differ from frozen partition")
        job_id = shard.get("job_id")
        if not isinstance(job_id, str) or not job_id or job_id in identities:
            raise CampaignError("Duplicate/invalid job ID")
        identities.add(job_id)
    if spec.get("spec_sha256") != json_digest({k: v for k, v in spec.items() if k != "spec_sha256"}):
        raise CampaignError("Frozen specification digest mismatch")


def _match_manifest(manifest: dict[str, Any], spec: dict[str, Any], events: int) -> str:
    _assert_match(manifest, {"schema": SCHEMA, "production_matrices": True,
                             "generated_events": events}, "Matrix manifest")
    if type(manifest["generated_events"]) is not int:
        raise CampaignError("generated_events must be integer")
    configuration = manifest.get("configuration")
    cuts = manifest.get("cuts")
    diagnostics = manifest.get("diagnostics")
    if not all(isinstance(item, dict) for item in (configuration, cuts, diagnostics)):
        raise CampaignError("Missing configuration/cuts/diagnostics objects")
    _assert_match(configuration, {**FIXED_CONFIGURATION, "source_table": spec["source_table"]["path"]}, "Configuration")
    _assert_match(cuts, FIXED_CUTS, "True-coincidence cuts")
    _assert_match(diagnostics, {"scientific_valid": True, "neutron_processes_verified": True,
                               "invalid_events": 0, "transport_violations": 0,
                               "capture_model_violations": 0}, "Scientific diagnostics")
    for key in ("invalid_events", "transport_violations", "capture_model_violations"):
        if type(diagnostics[key]) is not int:
            raise CampaignError(f"Diagnostics.{key} must be integer zero")
    source_manifest = manifest.get("source_manifest")
    if source_manifest != spec["source_table"]["manifest"] or json_digest(source_manifest) != spec["source_table"]["manifest_sha256"]:
        raise CampaignError("Source manifest mismatch")
    fractions = configuration.get("ls_element_mass_fractions")
    expected = {"H": 0.1201, "C": 0.8776, "N": 0.0004, "O": 0.0009, "Gd": 0.001}
    if not isinstance(fractions, dict) or set(fractions) != set(expected):
        raise CampaignError("GdLS element fractions missing")
    for key, value in expected.items():
        if isinstance(fractions[key], bool) or not math.isclose(fractions[key], value, rel_tol=0, abs_tol=1e-14):
            raise CampaignError(f"GdLS fraction mismatch: {key}")
    temperature = configuration.get("material_temperature_kelvin")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or abs(temperature - 223.15) > 1e-8:
        raise CampaignError("Expected liquid scintillator at 223.15 K")
    return json_digest(configuration)


def validate_shard(path: Path, spec: dict[str, Any], shard: dict[str, Any]) -> dict[str, Any]:
    """Fully scan authoritative raw moments, headers, normalized rows and flows."""
    tools = str(BASE / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from coincidence_matrix_io import read_matrices

    response = read_matrices(path, expected_events=shard["events"])
    manifest = response.manifest
    digest = _match_manifest(manifest, spec, shard["events"])
    for key in ("seed", "job_id"):
        if type(manifest.get(key)) is not type(shard[key]) or manifest[key] != shard[key]:
            raise CampaignError(f"Run identity mismatch: {key}")
    return {"schema": SCHEMA, "generated_events": shard["events"],
            "seed": shard["seed"], "job_id": shard["job_id"],
            "configuration_sha256": digest, "cuts_sha256": json_digest(manifest["cuts"]),
            "source_manifest_sha256": spec["source_table"]["manifest_sha256"],
            "invalid_events": 0, "transport_violations": 0, "capture_model_violations": 0,
            "neutron_processes_verified": True, "scientific_valid": True}


def run_timed(shard: dict[str, Any]) -> int:
    """Run one isolated sequential G4 process with independent RSS statistics."""
    command = [os.path.abspath(sys.executable), "-B", str(TIMED_RUNNER),
               "--stats-path", shard["temporary_stats"], "--log-path", shard["temporary_log"],
               "--", *shard["command"]]
    return subprocess.run(command, cwd=BASE, env={**os.environ, **THREAD_ENVIRONMENT},
                          check=False, start_new_session=True).returncode


def available_memory_bytes() -> int:
    """Available RAM plus free swap bounded by a cgroup limit, when exposed."""
    available = 0
    swap_free = 0
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
        elif line.startswith("SwapFree:"):
            swap_free = int(line.split()[1]) * 1024
    available += swap_free
    # cgroup v2 is common on Linux; an absent/unlimited budget uses MemAvailable+SwapFree.
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        used = int(Path("/sys/fs/cgroup/memory.current").read_text())
        if limit != "max":
            available = min(available, max(0, int(limit) - used))
    except (OSError, ValueError):
        pass
    if available <= 0:
        raise CampaignError("Cannot establish available memory after the first real shard")
    return available


class CampaignRunner:
    """Exclusive, durable campaign owner with serialized full-file validation."""

    def __init__(self, options: RunOptions, *,
                 source_loader: Callable = load_source_manifest,
                 producer: Callable = run_timed,
                 validator: Callable = validate_shard,
                 memory_probe: Callable = available_memory_bytes) -> None:
        _options_check(options)
        self.options = options
        self.campaign = absolute_path(options.campaign_dir)
        self.source_loader, self.producer, self.validator = source_loader, producer, validator
        self.memory_probe = memory_probe
        self.validation_slots = threading.BoundedSemaphore(1)
        self.stopped = threading.Event()
        self.state: dict[str, Any] = {}
        self.spec: dict[str, Any] = {}
        self.started = time.monotonic()
        self.last_heartbeat = 0.0
        self.effective_workers = options.workers

    def request_stop(self) -> None:
        """Stop new admissions while allowing already admitted jobs to finish."""
        self.stopped.set()

    def _checkpoint(self) -> None:
        _write_json(self.campaign / "checkpoint.json", self.state, replace=True)

    def _check_inputs(self) -> None:
        items = [self.spec["source_table"], self.spec["executable"], *self.spec["helpers"]]
        for item in items:
            if file_digest(Path(item["path"])) != item["sha256"]:
                raise CampaignError(f"Frozen input changed: {item['path']}")

    def _prepare(self) -> None:
        self.spec = build_spec(self.options, self.source_loader(absolute_path(self.options.source_table)))
        spec_path = self.campaign / "run_spec.json"
        if self.options.resume:
            saved = _read_json(spec_path)
            validate_plan(saved)
            if saved != self.spec:
                raise CampaignError("Resume requires exactly matching frozen specification/input hashes")
            self.state = _read_json(self.campaign / "checkpoint.json")
            if self.state.get("spec_sha256") != self.spec["spec_sha256"] or self.state.get("schema") != "tao-coincidence-checkpoint-v1":
                raise CampaignError("Checkpoint/spec mismatch")
            records = self.state.get("shards")
            if not isinstance(records, list) or len(records) != JOBS or any(
                not isinstance(record, dict) or record.get("index") != i
                or record.get("status") not in {"pending", "running", "failed", "accepted"}
                for i, record in enumerate(records)
            ):
                raise CampaignError("Invalid checkpoint shard records")
            count = EVENTS_PER_JOB * sum(record["status"] == "accepted" for record in records)
            if type(self.state.get("accepted_events")) is not int or self.state["accepted_events"] != count:
                raise CampaignError("Checkpoint accepted event count mismatch")
            if count and any(not isinstance(self.state.get(key), str) for key in ("configuration_sha256", "cuts_sha256")):
                raise CampaignError("Accepted checkpoint lacks configuration/cuts digest")
        else:
            if any(entry.name != "campaign.lock" for entry in self.campaign.iterdir()):
                raise CampaignError("New campaign directory must be empty")
            _write_json(spec_path, self.spec)
            (self.campaign / "shards").mkdir()
            self.state = {"schema": "tao-coincidence-checkpoint-v1", "spec_sha256": self.spec["spec_sha256"],
                          "status": "prepared", "configuration_sha256": None, "cuts_sha256": None, "accepted_events": 0,
                          "shards": [{"index": i, "status": "pending"} for i in range(JOBS)]}
            self._checkpoint()

    def _validate(self, path: Path, shard: dict[str, Any]) -> dict[str, Any]:
        file_digest(path)
        with self.validation_slots:
            result = self.validator(path, self.spec, shard)
            canonical_json(result)
            expected = {"schema": SCHEMA, "generated_events": EVENTS_PER_JOB,
                        "seed": shard["seed"], "job_id": shard["job_id"],
                        "source_manifest_sha256": self.spec["source_table"]["manifest_sha256"],
                        "invalid_events": 0, "transport_violations": 0, "capture_model_violations": 0,
                        "neutron_processes_verified": True, "scientific_valid": True}
            for key, value in expected.items():
                if type(result.get(key)) is not type(value) or result[key] != value:
                    raise CampaignError(f"Validator did not certify {key}")
            for key in ("configuration_sha256", "cuts_sha256"):
                digest = result.get(key)
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise CampaignError(f"Validator did not certify canonical {key}")
            return result

    def _receipt(self, shard: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
        return {"schema": "tao-coincidence-acceptance-v1", "acceptance_schema_version": 1,
                "spec_sha256": self.spec["spec_sha256"],
                "index": shard["index"], "generated_events": shard["events"],
                "job_id": shard["job_id"], "seed": shard["seed"], "validation": validation,
                "files": {key: {"path": shard[key], "sha256": file_digest(Path(shard[key]))}
                          for key in ("output", "log", "stats")}}

    def _record_acceptance(self, shard: dict[str, Any], validation: dict[str, Any]) -> None:
        for key in ("configuration_sha256", "cuts_sha256"):
            if self.state[key] not in (None, validation[key]):
                raise CampaignError(f"Canonical {key} differs between shards")
            self.state[key] = validation[key]
        self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "accepted",
                                                   "acceptance": str(Path(shard["directory"]) / "acceptance.json")}
        self.state["accepted_events"] = EVENTS_PER_JOB * sum(r["status"] == "accepted" for r in self.state["shards"])
        self.state["status"] = (
            "failed" if any(r["status"] == "failed" for r in self.state["shards"])
            else "shards_complete" if self.state["accepted_events"] == TOTAL_EVENTS else "running"
        )
        self._checkpoint()
        self._heartbeat(force=True)

    def _audit_existing(self) -> None:
        """Full serialized reread; recover receipts lost between publication/checkpoint."""
        allowed = {"campaign.lock", "run_spec.json", "checkpoint.json", "shards", "final"}
        if any(entry.name not in allowed for entry in self.campaign.iterdir()):
            raise CampaignError("Unexpected campaign file; no automatic cleanup")
        shards_dir = self.campaign / "shards"
        planned = {Path(shard["directory"]).name for shard in self.spec["shards"]}
        if shards_dir.is_symlink() or not shards_dir.is_dir() or any(
            p.name not in planned or p.is_symlink() or not p.is_dir() for p in shards_dir.iterdir()
        ):
            raise CampaignError("Unexpected shard backend entry")
        issues = []
        for shard, record in zip(self.spec["shards"], self.state["shards"]):
            directory = Path(shard["directory"])
            if record["status"] == "failed":
                issues.append(f"shard {shard['index']}: failed attempt retained; no retry")
                continue
            if not directory.exists():
                if record["status"] != "pending":
                    issues.append(f"shard {shard['index']}: missing accepted/running directory")
                continue
            names = {p.name for p in directory.iterdir()}
            if not {"output.root", "run.log", "stats.json"} <= names or not names <= {
                "output.root", "run.log", "stats.json", "acceptance.json",
            }:
                issues.append(f"shard {shard['index']}: partial/incomplete attempt retained; no retry")
                continue
            try:
                self._check_inputs()
                stats = _validate_statistics(Path(shard["stats"]), shard)
                validation = self._validate(Path(shard["output"]), shard)
                self._check_inputs()
                if any(self.state[key] not in (None, validation[key]) for key in ("configuration_sha256", "cuts_sha256")):
                    raise CampaignError("Canonical configuration/cuts differ between shards")
                receipt = self._receipt(shard, validation)
                receipt_path = directory / "acceptance.json"
                if receipt_path.exists():
                    if _read_json(receipt_path) != receipt:
                        raise CampaignError("Immutable acceptance receipt/content hash mismatch")
                elif record["status"] == "accepted" or self.options.verify_only:
                    raise CampaignError("Missing immutable acceptance receipt")
                else:
                    _write_json(receipt_path, receipt)
                if self.options.verify_only and record["status"] != "accepted":
                    raise CampaignError("Finalized output requires acceptance recovery, not verify-only")
                if not self.options.verify_only and record["status"] != "accepted":
                    self._record_acceptance(shard, validation)
                if shard["index"] == 0:
                    self.first_stats = stats
            except Exception as error:
                issues.append(f"shard {shard['index']}: {error}")
            self._heartbeat()
        if issues:
            raise CampaignError("Resume/audit refused:\n" + "\n".join(issues))
        if any(r["status"] == "accepted" for r in self.state["shards"][1:]) and self.state["shards"][0]["status"] != "accepted":
            raise CampaignError("Shard 0 gate not accepted")
        if (self.campaign / "final").exists():
            self._audit_final()

    def _run_one(self, shard: dict[str, Any]) -> dict[str, Any]:
        try:
            self._check_inputs()
            code = self.producer(shard)
            if code != 0:
                raise CampaignError(f"Timed subprocess exited {code}; incomplete diagnostics retained")
            self._check_inputs()
            stats = _validate_statistics(Path(shard["temporary_stats"]), shard)
            file_digest(Path(shard["temporary_log"]))
            validation = self._validate(Path(shard["temporary_output"]), shard)
            self._check_inputs()
            return {"ok": True, "validation": validation, "stats": stats}
        except Exception as error:
            self.request_stop()
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}

    def _commit(self, shard: dict[str, Any], result: dict[str, Any]) -> None:
        try:
            if not result["ok"]:
                raise CampaignError(result["error"])
            self._check_inputs()
            validation = result["validation"]
            if any(self.state[key] not in (None, validation[key]) for key in ("configuration_sha256", "cuts_sha256")):
                raise CampaignError("Canonical configuration/cuts differ between shards")
            for key in ("output", "log", "stats"):
                _publish_file(Path(shard[f"temporary_{key}"]), Path(shard[key]))
            _write_json(Path(shard["directory"]) / "acceptance.json", self._receipt(shard, validation))
            if shard["index"] == 0:
                self.first_stats = result["stats"]
            self._record_acceptance(shard, validation)
        except Exception as error:
            self.request_stop()
            self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "failed", "error": str(error)}
            self.state["status"] = "failed"
            self._checkpoint()

    def _admit(self, shard: dict[str, Any], pool: concurrent.futures.ThreadPoolExecutor) -> concurrent.futures.Future | None:
        directory = Path(shard["directory"])
        directory.mkdir()  # exclusive: never overwrite a real or failed attempt
        if self.stopped.is_set():
            directory.rmdir()
            return None
        self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "running"}
        self._checkpoint()
        if self.stopped.is_set():
            self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "pending"}
            self._checkpoint()
            directory.rmdir()
            return None
        return pool.submit(self._run_one, shard)

    def _memory_gate(self) -> None:
        peak = self.first_stats["peak_resident_bytes"]
        if peak <= 0:
            raise CampaignError("First real shard has no positive RSS measurement")
        available = self.memory_probe()
        # Reserve 25% of currently available RAM for the serialized validator,
        # OS and other work, and budget 1.5 x measured G4 RSS per future child.
        # This is an adaptive concurrency guard, not a user-invented RSS cap.
        capacity = int(available * 0.75 // (peak * 1.5))
        # Local escape hatch for hosts where the conservative 1.5x-peak budget
        # under-uses the machine (peak occurs only during short finalization).
        override = os.environ.get("TAO_WORKER_CAP")
        if override:
            if not override.isdigit() or int(override) < 1:
                raise CampaignError("TAO_WORKER_CAP must be a positive integer")
            capacity = max(capacity, int(override))
        if capacity < 1:
            raise CampaignError("First-shard memory gate: insufficient available RAM for even one additional shard")
        self.effective_workers = min(self.options.workers, capacity)
        self.state["first_shard_gate"] = {
            "peak_resident_bytes": peak, "wall_seconds": self.first_stats["wall_seconds"],
            "available_memory_bytes": available, "workers_requested": self.options.workers,
            "workers_admitted": self.effective_workers,
            "worker_cap_override": os.environ.get("TAO_WORKER_CAP"),
            "policy": "available*0.75 / (first peak RSS*1.5); no fixed RSS cap",
        }
        self._checkpoint()
        print(f"first-shard gate: wall={self.first_stats['wall_seconds']:.1f}s RSS={peak / 2**20:.1f}MiB "
              f"available={available / 2**30:.2f}GiB workers={self.effective_workers}", flush=True)

    def _heartbeat(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last_heartbeat < self.options.heartbeat_seconds:
            return
        self.last_heartbeat = now
        stats = []
        for shard, record in zip(self.spec.get("shards", []), self.state.get("shards", [])):
            if record["status"] == "accepted":
                stats.append(_read_json(Path(shard["stats"])))
        average = sum(s["wall_seconds"] for s in stats) / len(stats) if stats else None
        eta = (JOBS - len(stats)) * average / self.effective_workers if average is not None else None
        rss = max((s["peak_resident_bytes"] for s in stats), default=0)
        running = sum(r["status"] == "running" for r in self.state.get("shards", []))
        print(f"accepted_N={self.state.get('accepted_events', 0)}/{TOTAL_EVENTS} accepted_shards={len(stats)}/100 "
              f"running={running} elapsed={now - self.started:.1f}s "
              f"ETA={'unmeasured' if eta is None else f'{eta / 3600:.2f}h'} "
              f"mean_job_wall={'unmeasured' if average is None else f'{average:.1f}s'} max_RSS={rss / 2**20:.1f}MiB", flush=True)

    def _dispatch(self) -> int:
        futures: dict[concurrent.futures.Future, dict[str, Any]] = {}
        pending = iter(s for s in self.spec["shards"][1:self.options.stop]
                       if self.state["shards"][s["index"]]["status"] == "pending")
        exhausted = False
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.options.workers) as pool:
            # Never dispatch shard 1 while shard 0 is still transporting/validating.
            if self.state["shards"][0]["status"] == "pending" and not self.stopped.is_set():
                shard = self.spec["shards"][0]
                future = self._admit(shard, pool)
                if future is not None:
                    while not future.done():
                        concurrent.futures.wait([future], timeout=self.options.heartbeat_seconds)
                        self._heartbeat()
                    self._commit(shard, future.result())
            if self.stopped.is_set():
                return 1
            if self.state["shards"][0]["status"] != "accepted":
                raise CampaignError("First real 1M shard must be accepted before additional admissions")
            if self.options.stop == 1 or not any(
                r["status"] == "pending" for r in self.state["shards"][1:self.options.stop]
            ):
                return 0
            self._memory_gate()
            while futures or not exhausted:
                while not self.stopped.is_set() and not exhausted and len(futures) < self.effective_workers:
                    shard = next(pending, None)
                    if shard is None:
                        exhausted = True
                        break
                    try:
                        future = self._admit(shard, pool)
                        if future is not None:
                            futures[future] = shard
                    except Exception as error:
                        self.request_stop()
                        self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "failed", "error": str(error)}
                        self._checkpoint()
                if self.stopped.is_set():
                    exhausted = True
                if futures:
                    completed, _ = concurrent.futures.wait(futures, timeout=self.options.heartbeat_seconds,
                                                          return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in completed:
                        shard = futures.pop(future)
                        self._commit(shard, future.result())
                self._heartbeat()
        return int(self.stopped.is_set() or any(r["status"] in {"failed", "running"} for r in self.state["shards"]))

    def _audit_final(self) -> None:
        directory = self.campaign / "final"
        if directory.is_symlink() or self.state["accepted_events"] != TOTAL_EVENTS:
            raise CampaignError("Unexpected finalization backend")
        receipt = _read_json(directory / "acceptance.json")
        expected_status = "matrices_complete"
        _assert_match(receipt, {"schema": "tao-coincidence-final-v1", "status": expected_status,
                               "spec_sha256": self.spec["spec_sha256"],
                               "generated_events": TOTAL_EVENTS}, "Final acceptance")
        files = receipt.get("files")
        required = {"output", "merge_log"}
        if not isinstance(files, dict) or not required <= files.keys():
            raise CampaignError("Final receipt is missing required output/log content hashes")
        expected_files = set()
        for item in files.values():
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise CampaignError("Invalid final receipt file entry")
            path = Path(item["path"])
            if not path.is_absolute() or directory not in path.parents or ".." in path.parts:
                raise CampaignError("Final receipt references a path outside its backend")
            if file_digest(path) != item.get("sha256"):
                raise CampaignError("Final product content hash mismatch")
            expected_files.add(path)
        for key, name in (("output", "coincidence.root"), ("merge_log", "merge.log")):
            if files[key]["path"] != str(directory / name):
                raise CampaignError("Canonical final output/log path mismatch")
        actual_files = {p for p in directory.rglob("*") if p.is_file() or p.is_symlink()}
        if actual_files != expected_files | {directory / "acceptance.json"}:
            raise CampaignError("Unexpected/unreceipted final backend files")
        self._validate_merged(directory / "coincidence.root")
        if not self.options.verify_only:
            self.state["status"] = expected_status
            self._checkpoint()

    def _validate_merged(self, path: Path) -> None:
        tools = str(BASE / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        from coincidence_matrix_io import read_matrices
        response = read_matrices(path, expected_events=TOTAL_EVENTS)
        digest = _match_manifest(response.manifest, self.spec, TOTAL_EVENTS)
        if (digest != self.state["configuration_sha256"]
                or json_digest(response.manifest["cuts"]) != self.state["cuts_sha256"]):
            raise CampaignError("Merged ROOT configuration/cuts mismatch")
        runs = response.manifest.get("runs")
        if not isinstance(runs, list) or len(runs) != JOBS:
            raise CampaignError("Merged ROOT must retain exactly 100 independent run identities")
        expected = {(s["job_id"], s["seed"], s["events"]) for s in self.spec["shards"]}
        actual = set()
        for run in runs:
            if (not isinstance(run, dict) or not isinstance(run.get("job_id"), str)
                    or type(run.get("seed")) is not int or type(run.get("generated_events")) is not int):
                raise CampaignError("Merged ROOT run identity has invalid types")
            actual.add((run["job_id"], run["seed"], run["generated_events"]))
        if actual != expected:
            raise CampaignError("Merged ROOT run identities do not match the accepted campaign")

    def _finalize(self) -> None:
        if self.state["accepted_events"] != TOTAL_EVENTS:
            return
        if (self.campaign / "final").exists():
            self._audit_final()
            return
        self._check_inputs()
        directory = self.campaign / "final"
        directory.mkdir()
        self.state["status"] = "finalizing"
        self._checkpoint()
        temporary = directory / "coincidence.incomplete.root"
        merge_command = [self.spec["python_executable"], "-B", str(MERGER),
                         *[argument for shard in self.spec["shards"]
                           for argument in ("--input", shard["output"], "--receipt",
                                            str(Path(shard["directory"]) / "acceptance.json"))],
                         "--output", str(temporary), "--expected-events", str(TOTAL_EVENTS)]
        files = {}
        for name, command in [("merge", merge_command)]:
            log = directory / f"{name}.log"
            with log.open("xb") as stream:
                code = subprocess.run(command, cwd=BASE, env={**os.environ, **THREAD_ENVIRONMENT},
                                      stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
            if code != 0:
                raise CampaignError(f"{name} exited {code}; finalization artifacts retained, no automatic retry")
            files[name + "_log"] = {"path": str(log), "sha256": file_digest(log)}
        self._check_inputs()
        self._validate_merged(temporary)
        _publish_file(temporary, directory / "coincidence.root")
        self._check_inputs()
        files["output"] = {"path": str(directory / "coincidence.root"),
                           "sha256": file_digest(directory / "coincidence.root")}
        status = "matrices_complete"
        _write_json(directory / "acceptance.json", {"schema": "tao-coincidence-final-v1",
                    "spec_sha256": self.spec["spec_sha256"], "generated_events": TOTAL_EVENTS,
                    "status": status, "files": files})
        self.state["status"] = status
        self._checkpoint()

    def run(self) -> int:
        """Reserve/run or fully audit a frozen campaign; never retry partial jobs."""
        if self.options.dry_run:
            self.spec = build_spec(self.options, self.source_loader(absolute_path(self.options.source_table)))
            print(canonical_json(self.spec).decode(), flush=True)
            return 0
        if self.options.resume:
            if self.campaign.is_symlink() or not self.campaign.is_dir():
                raise CampaignError("--resume requires an existing campaign directory")
        else:
            build_spec(self.options, self.source_loader(absolute_path(self.options.source_table)))
            self.campaign.parent.mkdir(parents=True, exist_ok=True)
            self.campaign.mkdir(exist_ok=False)
        with _campaign_lock(self.campaign):
            self._prepare()
            self._check_inputs()
            self._audit_existing()
            if self.options.verify_only:
                return 0
            status = self._dispatch()
            if status == 0 and not self.stopped.is_set():
                if self.state["accepted_events"] < TOTAL_EVENTS:
                    self.state["status"] = "paused"
                    self._checkpoint()
                try:
                    self._finalize()
                except Exception as error:
                    self.state["status"] = "finalization_failed"
                    self.state["finalization_error"] = f"{type(error).__name__}: {error}"
                    self._checkpoint()
                    raise
            elif not any(r["status"] == "failed" for r in self.state["shards"]):
                self.state["status"] = "stopped"
                self._checkpoint()
            return status


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; SIGINT/SIGTERM stop admissions, not active children."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign-dir", type=Path, help="new independent directory; default build/results/coincidence-100m/run_TIMESTAMP")
    parser.add_argument("--source-table", required=True, type=Path)
    parser.add_argument("--executable", type=Path, default=RunOptions.__dataclass_fields__["executable"].default)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stop", type=int, default=100, help="exclusive logical index; --stop 1 runs the first real 1M gate")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    if args.campaign_dir is None:
        if args.resume:
            parser.error("--resume requires --campaign-dir")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        args.campaign_dir = BASE / "build" / "results" / "coincidence-100m" / f"run_{stamp}"
    previous = {}
    try:
        # Set before lazy scientific imports so the one serialized validator is
        # single-threaded as well as each independent transport/timing child.
        os.environ.update(THREAD_ENVIRONMENT)
        runner = CampaignRunner(RunOptions(**vars(args)))
        def stop(signum: int, _frame: Any) -> None:
            runner.request_stop()
            print(f"Signal {signum}: stop new admissions; collecting active shards", file=sys.stderr, flush=True)
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, stop)
        print(f"campaign={runner.campaign}", flush=True)
        status = runner.run()
        if not args.dry_run:
            print(f"campaign={runner.campaign} accepted_N={runner.state.get('accepted_events', 0)} "
                  f"status={runner.state.get('status')} checkpoint={runner.campaign / 'checkpoint.json'}", flush=True)
        return status
    except (CampaignError, OSError, ValueError, ImportError) as error:
        print(f"Coincidence production refused: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
