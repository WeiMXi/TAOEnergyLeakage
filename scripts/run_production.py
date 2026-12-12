#!/usr/bin/env python3
"""Fail-closed, resumable 100 x 1,000,000 cold-HC weighted-cylinder campaign.

Pilot shard 0: --campaign-dir NEW --source-table SOURCE --stop 1
Continue:      --campaign-dir NEW --source-table SOURCE --resume
Audit only:    --campaign-dir NEW --source-table SOURCE --resume --verify-only

Relative CLI paths are relative to TAOLeakage, never the caller's working directory.
A failed/interrupted shard is retained for diagnosis and is never automatically
replaced or retried. Acceptance is recorded only after a successful fresh timed
subprocess and a full weighted schema-v2 read. No transport runs on --verify-only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Any, Callable, Iterator
import uuid

BASE = Path(__file__).resolve().parents[1]
TIMED_RUNNER = BASE / "scripts" / "run_timed.py"
JOBS = 100
EVENTS_PER_JOB = 1_000_000
TOTAL_EVENTS = 100_000_000
MAX_SEED = 2_147_483_646
SPEC_VERSION = 1

# All physics choices are explicit. In forward mode --energy-sampling and legacy
# row selectors are forbidden. Omitting --save-events is deliberate.
FIXED_ARGUMENTS = [
    "--mode", "ibd-forward", "--neutrino-source", "cylinder",
    "--reactor-center-mm", "-43200", "0", "0", "--core-axis", "0", "0", "1",
    "--core-radius-mm", "1850", "--core-height-mm", "4200",
    "--ls-composition", "hc", "--ls-density-g-cm3", "0.916",
    "--ls-radius-mm", "900", "--source", "uniform", "--source-radius-mm", "800",
    "--world-radius-mm", "1200", "--scoring", "ls", "--em", "option4",
    "--annihilation", "native", "--prompt-window-ns", "200",
    "--cut-mm", "0.1", "--max-step-mm", "1", "--proposal-flat-fraction", "0.5",
    "--acrylic-thickness-mm", "0", "--buffer-thickness-mm", "0",
    "--acrylic-material", "G4_PLEXIGLASS", "--buffer-material", "G4_WATER",
    "--ls-gd-mass-fraction", "0.001",
]


class CampaignError(RuntimeError):
    """An input, checkpoint, admission or verification failure; never retry silently."""


@dataclasses.dataclass(frozen=True)
class RunOptions:
    """Frozen physics/partition inputs plus operational dispatch/audit controls."""

    campaign_dir: Path
    source_table: Path
    executable: Path = BASE / "build-g4-1143" / "tao_leakage"
    jobs: int = JOBS
    events_per_job: int = EVENTS_PER_JOB
    workers: int = 6
    seed_base: int = 2_026_101_000
    start: int = 0
    stop: int = JOBS
    resume: bool = False
    verify_only: bool = False


def absolute_path(path: str | Path) -> Path:
    """Resolve paths against the project base, not ambient cwd."""
    path = Path(path).expanduser()
    # Never resolve a supplied symlink before checking it: that would silently
    # bless a linked output/lock/campaign or mutable linked input.
    return Path(os.path.abspath(path if path.is_absolute() else BASE / path))


def canonical_json(value: Any) -> bytes:
    """Encode deterministic finite JSON for immutable contract digests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_digest(value: Any) -> str:
    """Return a SHA-256 digest of canonical finite JSON."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_digest(path: Path) -> str:
    """Hash a regular nonsymlink file without loading it into memory."""
    if path.is_symlink() or not path.is_file():
        raise CampaignError(f"Expected a regular nonsymlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant: {value}")


def _read_json(path: Path) -> dict[str, Any]:
    file_digest(path)  # Reject missing files, directories and symlinks.
    try:
        value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        canonical_json(value)
        return value
    except (ValueError, TypeError) as error:
        raise CampaignError(f"Invalid JSON {path}: {error}") from error


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json(path: Path, value: dict[str, Any], *, replace: bool = False) -> None:
    """Durably publish JSON atomically; only the checkpoint may be replaced."""
    encoded = canonical_json(value) + b"\n"
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.incomplete")
    with temporary.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        if path.is_symlink():
            raise CampaignError(f"Refusing symlink checkpoint: {path}")
        os.replace(temporary, path)
    else:
        # link, unlike rename, is atomic AND refuses an existing destination.
        os.link(temporary, path)
        temporary.unlink()
    _sync_directory(path.parent)


def _publish_file(temporary: Path, final: Path) -> None:
    file_digest(temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.link(temporary, final)
    temporary.unlink()
    _sync_directory(final.parent)


def load_source_manifest(path: Path) -> dict[str, Any]:
    """Read the audited source contract lazily (CLI help needs no ROOT packages)."""
    tools = str(BASE / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from source_contract import read_source_manifest

    return read_source_manifest(path)


def _validate_options(options: RunOptions) -> None:
    if options.jobs != JOBS or options.events_per_job != EVENTS_PER_JOB:
        raise CampaignError("Frozen campaign requires --jobs 100 and --events-per-job 1000000 (exactly 1e8)")
    if type(options.workers) is not int or not 1 <= options.workers <= JOBS:
        raise CampaignError("--workers must be in [1,100]")
    if type(options.seed_base) is not int or not 1 <= options.seed_base <= MAX_SEED - JOBS + 1:
        raise CampaignError("All 100 unique seeds must be in Ranecu's [1,2147483646] range")
    if not 0 <= options.start < options.stop <= JOBS:
        raise CampaignError("Logical shard range must satisfy 0 <= --start < --stop <= 100 (stop exclusive)")
    if options.verify_only and not options.resume:
        raise CampaignError("--verify-only requires --resume of an existing frozen campaign")


def build_spec(options: RunOptions, source_manifest: dict[str, Any]) -> dict[str, Any]:
    """Freeze all 100 logical shards, hashes, absolute inputs and exact argv lists."""
    _validate_options(options)
    canonical_json(source_manifest)
    campaign, source, executable = map(absolute_path, (options.campaign_dir, options.source_table, options.executable))
    parent = campaign.parent
    while parent != parent.parent:
        if parent.is_symlink():
            raise CampaignError(f"Refusing symlink campaign ancestor: {parent}")
        parent = parent.parent
    if campaign.is_symlink():
        raise CampaignError(f"Refusing symlink campaign directory: {campaign}")
    if not isinstance(source_manifest, dict):
        raise CampaignError("Source manifest must be an object")
    if not os.access(executable, os.X_OK):
        raise CampaignError(f"Executable is not executable: {executable}")
    arguments = FIXED_ARGUMENTS + ["--source-table", str(source), "--ibd-table", str(BASE / "data" / "ibd_kinematics_table.root")]
    identity = {
        "spec_schema_version": SPEC_VERSION,
        "campaign_dir": str(campaign),
        "jobs": JOBS, "events_per_job": EVENTS_PER_JOB, "total_events": TOTAL_EVENTS,
        "seed_base": options.seed_base,
        "source_table": {"path": str(source), "sha256": file_digest(source),
                         "manifest": source_manifest, "manifest_sha256": json_digest(source_manifest)},
        "executable": {"path": str(executable), "sha256": file_digest(executable)},
        "timed_runner": {"path": str(TIMED_RUNNER), "sha256": file_digest(TIMED_RUNNER)},
        "working_directory": str(BASE),
        "python_executable": str(Path(sys.executable).resolve()),
        "configuration_arguments": arguments,
        "backend": "fresh run_timed.py per logical shard; immutable acceptance receipts; atomic JSON checkpoint",
    }
    prefix = json_digest(identity)[:20]
    shards = []
    for index in range(JOBS):
        directory = campaign / "shards" / f"shard-{index:03d}"
        shard = {
            "index": index, "job_id": f"cold-hc-cylinder-{prefix}-shard-{index:03d}",
            "seed": options.seed_base + index, "events": EVENTS_PER_JOB,
            "directory": str(directory), "output": str(directory / "output.root"),
            "log": str(directory / "run.log"), "stats": str(directory / "stats.json"),
            "temporary_output": str(directory / "output.incomplete.root"),
            "temporary_log": str(directory / "run.incomplete.log"),
            "temporary_stats": str(directory / "stats.incomplete.json"),
        }
        shard["command"] = [str(executable)] + arguments + [
            "--events", str(EVENTS_PER_JOB), "--seed", str(shard["seed"]),
            "--job-id", shard["job_id"], "--output", shard["temporary_output"],
        ]
        shards.append(shard)
    spec = {**identity, "shards": shards}
    spec["spec_sha256"] = json_digest(spec)
    validate_plan(spec)
    return spec


def validate_plan(spec: dict[str, Any]) -> None:
    """Reject duplicate IDs/seeds, invalid Ranecu seeds or a changed partition."""
    if spec.get("jobs") != JOBS or spec.get("events_per_job") != EVENTS_PER_JOB or spec.get("total_events") != TOTAL_EVENTS:
        raise CampaignError("Invalid frozen 100 x 1e6 partition")
    for key in ("source_table", "executable", "timed_runner"):
        item = spec.get(key)
        if (not isinstance(item, dict) or not isinstance(item.get("path"), str)
                or not Path(item["path"]).is_absolute() or not isinstance(item.get("sha256"), str)
                or len(item["sha256"]) != 64):
            raise CampaignError(f"Missing absolute/hash frozen input: {key}")
    if (spec["source_table"].get("manifest_sha256") != json_digest(spec["source_table"].get("manifest"))):
        raise CampaignError("Source manifest digest mismatch in frozen spec")
    shards = spec.get("shards")
    if not isinstance(shards, list) or len(shards) != JOBS:
        raise CampaignError("Expected 100 planned logical shards")
    jobs, seeds = set(), set()
    for index, shard in enumerate(shards):
        if shard.get("index") != index or shard.get("events") != EVENTS_PER_JOB:
            raise CampaignError("Shard indices/events differ from frozen partition")
        job, seed = shard.get("job_id"), shard.get("seed")
        if not isinstance(job, str) or not job or job in jobs:
            raise CampaignError("Duplicate or invalid job IDs")
        if type(seed) is not int or not 1 <= seed <= MAX_SEED or seed in seeds:
            raise CampaignError("Duplicate or invalid Ranecu seeds")
        jobs.add(job)
        seeds.add(seed)
    unsigned = {key: value for key, value in spec.items() if key != "spec_sha256"}
    if spec.get("spec_sha256") != json_digest(unsigned):
        raise CampaignError("Frozen spec digest mismatch")


def _match_configuration(configuration: dict[str, Any], spec: dict[str, Any]) -> None:
    expected = {
        "bins": 2400, "energy_min_mev": 0, "energy_max_mev": 12,
        "mode": "ibd-forward", "generation_scope": "global-forward",
        "source_table": spec["source_table"]["path"], "proposal_flat_fraction": 0.5,
        "scoring": "ls", "energy_sampling": "source-cdf-continuous", "source": "uniform",
        "ls_radius_mm": 900, "ls_density_g_cm3": 0.916, "ls_hydrogen_mass_fraction": 0.1201,
        "ls_gd_mass_fraction": 0.001, "ls_composition_model": "simplified H+C, no Gd",
        "source_radius_mm": 800, "world_radius_mm": 1200,
        "acrylic_thickness_mm": 0, "buffer_thickness_mm": 0,
        "acrylic_material": "G4_PLEXIGLASS", "buffer_material": "G4_WATER",
        "em": "option4", "annihilation": "native", "prompt_window_ns": 200,
        "cut_mm": 0.1, "max_step_mm": 1, "save_events": False,
        "trace_energy_violations": False, "optical_physics": False, "birks_quenching": False,
        "nonlinearity": False, "resolution_smearing": False,
        "random_engine": "CLHEP::RanecuEngine", "run_manager": "G4RunManager sequential",
        "source_isotropic_position": False, "source_isotropic_independent_direction": False,
        "vertex_shell_mm": [0, 800], "tn_quantile_band": [0, 1], "stratum_weight": 1,
        "ibd_table": str(BASE / "data" / "ibd_kinematics_table.root"),
        "neutron_processes_verified": True,
    }
    for key in ("job_id", "seed", "events", "events_requested", "generated_events"):
        if key in configuration:
            raise CampaignError(f"Run-specific {key} must not pollute file configuration")
    for key, value in expected.items():
        if (key not in configuration or configuration[key] != value
                or isinstance(value, bool) and type(configuration[key]) is not bool
                or isinstance(value, (int, float)) and not isinstance(value, bool)
                and isinstance(configuration[key], bool)):
            raise CampaignError(f"Configuration mismatch: {key}, expected {value!r}")
    # The source is certified against linked Geant4 masses, so the physical X
    # threshold must be exactly that source's 2*m_e, not merely positive.
    electron_mass = spec["source_table"]["manifest"].get("mass_mev", {}).get("electron")
    threshold = configuration.get("threshold_mev")
    if (isinstance(electron_mass, bool) or not isinstance(electron_mass, (int, float))
            or isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isclose(threshold, 2 * electron_mass, rel_tol=1e-12, abs_tol=1e-12)):
        raise CampaignError("Configuration mismatch: physical threshold/source mass")
    fractions = configuration.get("ls_element_mass_fractions", {})
    expected_fraction_keys = {"H", "C"}
    if (not isinstance(fractions, dict) or set(fractions) != expected_fraction_keys
            or not math.isclose(fractions["H"], 0.1201, rel_tol=0, abs_tol=1e-15)
            or not math.isclose(fractions["C"], 0.8799, rel_tol=0, abs_tol=1e-15)):
        raise CampaignError("Configuration mismatch: HC element fractions")
    spatial = configuration.get("reactor_source", {})
    if not isinstance(spatial, dict):
        raise CampaignError("Configuration mismatch: reactor_source must be an object")
    for key, value in {
        "model": "cylinder", "sampler_version": 1, "beam_direction": [1, 0, 0],
        "center_mm": [-43200, 0, 0], "axis": [0, 0, 1], "radius_mm": 1850,
        "height_mm": 4200, "vertex_radius_mm": 800, "spatial_weight": 1,
        "P_ee": 1, "energy_spatial_factorized": True,
    }.items():
        if (key not in spatial or spatial[key] != value
                or isinstance(value, bool) and type(spatial[key]) is not bool
                or isinstance(value, (int, float)) and not isinstance(value, bool) and isinstance(spatial[key], bool)):
            raise CampaignError(f"Configuration mismatch: reactor_source.{key}")
    minimum = 43200 - math.hypot(1850, 2100) - 800
    if not math.isclose(spatial.get("minimum_baseline_mm", math.nan), minimum, rel_tol=1e-13):
        raise CampaignError("Configuration mismatch: reactor minimum baseline")
    recorded = configuration.get("source_manifest")
    if isinstance(recorded, str):
        recorded = json.loads(recorded)
    if recorded != spec["source_table"]["manifest"] or json_digest(recorded) != spec["source_table"]["manifest_sha256"]:
        raise CampaignError("Source manifest/digest mismatch in output")
    canonical_json(configuration)


def validate_shard(path: Path, spec: dict[str, Any], shard: dict[str, Any]) -> dict[str, Any]:
    """Fully read one schema-v2 ROOT file and verify physics, moments and identity."""
    tools = str(BASE / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import uproot
    from weighted_response import read_weighted_response

    # read_weighted_response validates canonical axes, all channels and all finite
    # count/W/W2 moments, physics diagnostics, row statuses and flow accounting.
    response = read_weighted_response(path)
    manifest = response.manifest
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2:
        raise CampaignError("Only weighted schema_version 2 is admissible")
    configuration = manifest["configuration"]
    _match_configuration(configuration, spec)
    runs = manifest["runs"]
    if len(runs) != 1:
        raise CampaignError("A logical shard must contain exactly one run")
    run = runs[0]
    for key, expected in {"job_id": shard["job_id"], "seed": shard["seed"],
                          "events_requested": shard["events"], "generated_events": shard["events"]}.items():
        if type(run.get(key)) is not type(expected) or run[key] != expected:
            raise CampaignError(f"Run identity/count mismatch: {key}")
    generated = sum(map(int, response.generated_counts))
    if generated != shard["events"]:
        raise CampaignError("Flow-inclusive generated count differs from planned 1000000")
    for key, value in (("generated_x_underflow", response.generated_counts[0]),
                       ("generated_x_overflow", response.generated_counts[-1])):
        if type(run.get(key)) is not int or run[key] != int(value):
            raise CampaignError(f"Generated flow count mismatch: {key}")
    diagnostics = manifest["diagnostics"]
    for name in ("invalid_events", "energy_violations"):
        if type(diagnostics.get(name)) is not int or diagnostics[name] != 0:
            raise CampaignError(f"Physics failure: diagnostics.{name} must be integer zero")
    if type(diagnostics.get("spatial_accepted")) is not int or diagnostics["spatial_accepted"] != shard["events"]:
        raise CampaignError("Spatial accepted count differs from planned events")
    with uproot.open(path) as root:
        if "Events" in root:
            raise CampaignError("Full Events tree is forbidden in this production campaign")
    return {"generated_events": generated, "configuration_sha256": json_digest(configuration),
            "source_manifest_sha256": spec["source_table"]["manifest_sha256"], "schema_version": 2,
            "invalid_events": 0, "energy_violations": 0}


def run_timed(shard: dict[str, Any]) -> int:
    """Launch a fresh timing wrapper so RSS is independent for every logical job."""
    command = [str(Path(sys.executable).resolve()), "-B", str(TIMED_RUNNER),
               "--stats-path", shard["temporary_stats"], "--log-path", shard["temporary_log"],
               "--", *shard["command"]]
    # Isolate the child process group from terminal SIGINT; the campaign owner
    # handles it by stopping admissions while already dispatched jobs finish.
    return subprocess.run(command, cwd=BASE, check=False, start_new_session=True).returncode


@contextlib.contextmanager
def _campaign_lock(campaign: Path) -> Iterator[None]:
    path = campaign / "campaign.lock"
    if path.is_symlink():
        raise CampaignError("Refusing symlink campaign lock")
    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CampaignError("Campaign is already owned by another runner") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _validate_statistics(path: Path, shard: dict[str, Any]) -> dict[str, Any]:
    record = _read_json(path)
    if type(record.get("returncode")) is not int or record["returncode"] != 0 or record.get("command") != shard["command"]:
        raise CampaignError("Timing record command/returncode mismatch")
    for key in ("wall_seconds", "user_cpu_seconds", "system_cpu_seconds", "peak_resident_bytes"):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise CampaignError(f"Missing/invalid independent timing measurement: {key}")
    if record.get("measurement") != "getrusage(RUSAGE_CHILDREN); one command per fresh runner process":
        raise CampaignError("Unexpected RSS measurement backend")
    return record


class CampaignRunner:
    """Exclusive campaign owner; accepts immutable shards with bounded validators.

    source_loader, producer and validator are injectable for tiny unit tests;
    production CLI always uses the audited ROOT loader and fresh timed producer.
    Validator responses never retain matrices: a semaphore of one bounds full
    weighted ROOT reads independently of the number of transport workers.
    """

    def __init__(self, options: RunOptions, *,
                 source_loader: Callable[[Path], dict[str, Any]] = load_source_manifest,
                 producer: Callable[[dict[str, Any]], int] = run_timed,
                 validator: Callable[[Path, dict[str, Any], dict[str, Any]], dict[str, Any]] = validate_shard) -> None:
        _validate_options(options)
        self.options = options
        self.campaign = absolute_path(options.campaign_dir)
        self.source_loader, self.producer, self.validator = source_loader, producer, validator
        self.validation_slots = threading.BoundedSemaphore(1)
        self.stopped = threading.Event()
        self.state: dict[str, Any] = {}
        self.spec: dict[str, Any] = {}

    def request_stop(self) -> None:
        """Stop admitting new shards; already dispatched subprocesses finish."""
        self.stopped.set()

    def _checkpoint(self) -> None:
        _write_json(self.campaign / "checkpoint.json", self.state, replace=True)

    def _check_inputs(self) -> None:
        for key in ("source_table", "executable", "timed_runner"):
            item = self.spec[key]
            if file_digest(Path(item["path"])) != item["sha256"]:
                raise CampaignError(f"Frozen input changed: {key}")

    def _prepare(self) -> None:
        self.spec = build_spec(self.options, self.source_loader(absolute_path(self.options.source_table)))
        spec_path = self.campaign / "run_spec.json"
        if self.options.resume:
            saved = _read_json(spec_path)
            validate_plan(saved)
            if saved != self.spec:
                raise CampaignError("Resume requires exactly matching frozen specification and input hashes")
            self.state = _read_json(self.campaign / "checkpoint.json")
            if self.state.get("spec_sha256") != saved["spec_sha256"] or self.state.get("checkpoint_schema_version") != 1:
                raise CampaignError("Checkpoint does not match frozen specification")
            records = self.state.get("shards")
            if not isinstance(records, list) or len(records) != JOBS or any(
                record.get("index") != i or record.get("status") not in {"pending", "running", "failed", "accepted"}
                for i, record in enumerate(records)
            ):
                raise CampaignError("Invalid checkpoint shard records")
            expected_events = EVENTS_PER_JOB * sum(record["status"] == "accepted" for record in records)
            if type(self.state.get("accepted_events")) is not int or self.state["accepted_events"] != expected_events:
                raise CampaignError("Checkpoint accepted event count mismatch")
            digest = self.state.get("configuration_sha256")
            if expected_events and (not isinstance(digest, str) or len(digest) != 64):
                raise CampaignError("Accepted checkpoint has no complete configuration digest")
        else:
            if any(entry.name != "campaign.lock" for entry in self.campaign.iterdir()):
                raise CampaignError("New campaign directory is not empty")
            _write_json(spec_path, self.spec)
            (self.campaign / "shards").mkdir()
            self.state = {"checkpoint_schema_version": 1, "spec_sha256": self.spec["spec_sha256"],
                          "configuration_sha256": None,
                          "shards": [{"index": i, "status": "pending"} for i in range(JOBS)],
                          "accepted_events": 0}
            self._checkpoint()

    def _validate(self, path: Path, shard: dict[str, Any]) -> dict[str, Any]:
        file_digest(path)
        with self.validation_slots:
            result = self.validator(path, self.spec, shard)
            canonical_json(result)
            for key, value in {"generated_events": shard["events"], "schema_version": 2,
                               "invalid_events": 0, "energy_violations": 0,
                               "source_manifest_sha256": self.spec["source_table"]["manifest_sha256"]}.items():
                if type(result.get(key)) is not type(value) or result[key] != value:
                    raise CampaignError(f"Validator did not certify {key}")
            digest = result.get("configuration_sha256")
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise CampaignError("Validator did not certify a complete configuration digest")
            return result

    def _receipt(self, shard: dict[str, Any], validation: dict[str, Any]) -> dict[str, Any]:
        return {"acceptance_schema_version": 1, "spec_sha256": self.spec["spec_sha256"],
                "index": shard["index"], "job_id": shard["job_id"], "seed": shard["seed"],
                "validation": validation,
                "files": {key: {"path": shard[key], "sha256": file_digest(Path(shard[key]))}
                          for key in ("output", "log", "stats")}}

    def _record_acceptance(self, shard: dict[str, Any], validation: dict[str, Any]) -> None:
        config_digest = validation["configuration_sha256"]
        old = self.state["configuration_sha256"]
        if old is not None and old != config_digest:
            raise CampaignError("Complete file configuration differs between logical shards")
        self.state["configuration_sha256"] = config_digest
        if self.state["shards"][shard["index"]]["status"] == "accepted":
            return
        self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "accepted",
                                                  "acceptance": str(Path(shard["directory"]) / "acceptance.json")}
        self.state["accepted_events"] = EVENTS_PER_JOB * sum(r["status"] == "accepted" for r in self.state["shards"])
        self._checkpoint()

    def _audit_existing(self) -> None:
        """Re-read each finalized shard singly; incomplete output is never accepted."""
        permitted = {"campaign.lock", "run_spec.json", "checkpoint.json", "shards"}
        if any(entry.name not in permitted for entry in self.campaign.iterdir()):
            raise CampaignError("Unexpected/incomplete campaign backend file; no automatic cleanup")
        allowed = {"output.root", "run.log", "stats.json", "acceptance.json"}
        shards_dir = self.campaign / "shards"
        if shards_dir.is_symlink() or not shards_dir.is_dir():
            raise CampaignError("Invalid campaign shards directory")
        planned = {Path(shard["directory"]).name for shard in self.spec["shards"]}
        if any(entry.name not in planned or entry.is_symlink() or not entry.is_dir() for entry in shards_dir.iterdir()):
            raise CampaignError("Unexpected directory/entry in frozen shard backend")
        issues = []
        for shard, record in zip(self.spec["shards"], self.state["shards"]):
            directory = Path(shard["directory"])
            if not directory.exists():
                if record["status"] != "pending":
                    issues.append(f"shard {shard['index']}: checkpoint references a missing directory")
                continue
            names = {entry.name for entry in directory.iterdir()}
            if not {"output.root", "run.log", "stats.json"} <= names or not names <= allowed:
                issues.append(f"shard {shard['index']}: partial/incomplete output retained; no automatic overwrite or retry")
                continue
            try:
                self._check_inputs()
                _validate_statistics(Path(shard["stats"]), shard)
                validation = self._validate(Path(shard["output"]), shard)
                self._check_inputs()
                if self.state["configuration_sha256"] not in (None, validation["configuration_sha256"]):
                    raise CampaignError("Complete file configuration differs between logical shards")
                receipt = self._receipt(shard, validation)
                acceptance = directory / "acceptance.json"
                if acceptance.exists():
                    if _read_json(acceptance) != receipt:
                        raise CampaignError("Immutable acceptance file/hash/configuration mismatch")
                elif record["status"] == "accepted":
                    raise CampaignError("Accepted checkpoint has no immutable acceptance receipt")
                elif not self.options.verify_only:
                    _write_json(acceptance, receipt)
                if self.options.verify_only:
                    if record["status"] != "accepted" or not acceptance.exists():
                        raise CampaignError("Finalized raw output is not accepted; resume without --verify-only to admit it")
                    if validation["configuration_sha256"] != self.state["configuration_sha256"]:
                        raise CampaignError("Checkpoint configuration digest mismatch")
                else:
                    self._record_acceptance(shard, validation)
            except Exception as error:
                # A raw finalized file that fails validation is not pending and
                # must never be redispatched just because it lacked a receipt.
                if not self.options.verify_only and record["status"] != "accepted":
                    self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "failed", "error": str(error)}
                    self._checkpoint()
                issues.append(f"shard {shard['index']}: {error}")
        expected = EVENTS_PER_JOB * sum(r["status"] == "accepted" for r in self.state["shards"])
        if self.state.get("accepted_events") != expected:
            issues.append("Checkpoint accepted event count mismatch")
        if issues:
            raise CampaignError("Resume/audit refused:\n" + "\n".join(issues))

    def _run_one(self, shard: dict[str, Any]) -> dict[str, Any]:
        try:
            self._check_inputs()
            result = self.producer(shard)
            if result != 0:
                raise CampaignError(f"Timed subprocess exited {result}; retained incomplete diagnostics")
            self._check_inputs()
            _validate_statistics(Path(shard["temporary_stats"]), shard)
            file_digest(Path(shard["temporary_log"]))
            # Only one validator retains an entire file's matrices; inputs are
            # checked again after reading, not merely before it.
            validation = self._validate(Path(shard["temporary_output"]), shard)
            self._check_inputs()
            return {"ok": True, "validation": validation}
        except Exception as error:
            self.request_stop()
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}

    def _commit(self, shard: dict[str, Any], result: dict[str, Any]) -> None:
        if not result["ok"]:
            self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "failed", "error": result["error"]}
            self._checkpoint()
            return
        try:
            self._check_inputs()
            validation = result["validation"]
            old = self.state["configuration_sha256"]
            if old is not None and old != validation["configuration_sha256"]:
                raise CampaignError("Complete file configuration differs between logical shards")
            for key in ("output", "log", "stats"):
                _publish_file(Path(shard[f"temporary_{key}"]), Path(shard[key]))
            _write_json(Path(shard["directory"]) / "acceptance.json", self._receipt(shard, validation))
            self._record_acceptance(shard, validation)
        except Exception as error:
            self.request_stop()
            self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "failed", "error": str(error)}
            self._checkpoint()

    def _dispatch(self) -> int:
        pending = iter(shard for shard in self.spec["shards"][self.options.start:self.options.stop]
                       if self.state["shards"][shard["index"]]["status"] == "pending")
        futures: dict[concurrent.futures.Future, dict[str, Any]] = {}
        exhausted = False
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.options.workers) as pool:
            while futures or not exhausted:
                while not self.stopped.is_set() and not exhausted and len(futures) < self.options.workers:
                    shard = next(pending, None)
                    if shard is None:
                        exhausted = True
                        break
                    directory = Path(shard["directory"])
                    try:
                        directory.mkdir()  # Exclusive reservation; no existing attempt is reused.
                        if self.stopped.is_set():
                            directory.rmdir()  # Empty reservation, no process/data admitted.
                            exhausted = True
                            break
                        self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "running"}
                        self._checkpoint()
                        if self.stopped.is_set():
                            self.state["shards"][shard["index"]] = {"index": shard["index"], "status": "pending"}
                            self._checkpoint()
                            directory.rmdir()
                            exhausted = True
                            break
                        futures[pool.submit(self._run_one, shard)] = shard
                    except Exception as error:
                        self.stopped.set()
                        exhausted = True
                        self.state["shards"][shard["index"]] = {
                            "index": shard["index"], "status": "failed", "error": str(error),
                        }
                        self._checkpoint()
                        break
                if self.stopped.is_set():
                    exhausted = True
                if futures:
                    completed, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in completed:
                        shard = futures.pop(future)
                        self._commit(shard, future.result())
        failed = any(record["status"] in {"failed", "running"} for record in self.state["shards"])
        return 1 if failed or self.stopped.is_set() else 0

    def run(self) -> int:
        """Create/resume, revalidate completed shards, then admit at most workers jobs."""
        if self.options.resume:
            if self.campaign.is_symlink() or not self.campaign.is_dir():
                raise CampaignError("--resume requires an existing nonsymlink campaign directory")
        else:
            # Validate before creating the directory; _prepare repeats the input
            # contract inside its exclusive owner lock, avoiding stale hashes.
            build_spec(self.options, self.source_loader(absolute_path(self.options.source_table)))
            self.campaign.mkdir(parents=False, exist_ok=False)
        with _campaign_lock(self.campaign):
            self._prepare()
            self._check_inputs()
            self._audit_existing()
            if self.options.verify_only:
                return 0
            return self._dispatch()


def main(argv: list[str] | None = None) -> int:
    """Parse the frozen campaign CLI and handle termination without new admissions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign-dir", type=Path, required=True, help="NEW directory; use --resume only for the same frozen campaign")
    parser.add_argument("--source-table", type=Path, required=True)
    parser.add_argument("--executable", type=Path, default=BASE / "build-g4-1143" / "tao_leakage")
    parser.add_argument("--jobs", type=int, default=JOBS, help="frozen: 100")
    parser.add_argument("--events-per-job", type=int, default=EVENTS_PER_JOB, help="frozen: 1000000")
    parser.add_argument("--workers", type=int, default=6, help="concurrent transport processes; full ROOT validation is serialized")
    parser.add_argument("--seed-base", type=int, default=2_026_101_000)
    parser.add_argument("--start", type=int, default=0, help="inclusive logical shard index, pilot 0 is a production shard")
    parser.add_argument("--stop", type=int, default=JOBS, help="exclusive logical shard index; --stop 1 pilots shard 0")
    parser.add_argument("--resume", action="store_true", help="require matching hashes/spec, revalidate outputs, skip accepted shards")
    parser.add_argument("--verify-only", action="store_true", help="with --resume: full read of completed shards, no transport or acceptance changes")
    args = parser.parse_args(argv)
    try:
        runner = CampaignRunner(RunOptions(**vars(args)))
    except CampaignError as error:
        parser.error(str(error))
    previous = {}
    def stop(signum: int, _frame: Any) -> None:
        # Event.set is thread-safe and requires no admission mutex in a signal
        # handler; dispatched children have independent process groups.
        runner.stopped.set()
        print(f"Signal {signum}: stop new dispatch; collecting already admitted shards", file=sys.stderr)
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, stop)
        status = runner.run()
        print(f"campaign={runner.campaign} accepted_events={runner.state['accepted_events']} target_events={TOTAL_EVENTS} "
              f"spec={runner.campaign / 'run_spec.json'} checkpoint={runner.campaign / 'checkpoint.json'}")
        return status
    except (CampaignError, OSError, ImportError, ValueError) as error:
        print(f"Production runner refused: {error}", file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
