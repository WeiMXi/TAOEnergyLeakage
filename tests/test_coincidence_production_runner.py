"""Tiny durable-runner tests: injected backend/scanner, no 1M simulation runs."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_coincidence_production.py"
MODULE_SPEC = importlib.util.spec_from_file_location("coincidence_production_runner", SCRIPT)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
runner = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = runner
MODULE_SPEC.loader.exec_module(runner)
SOURCE_MANIFEST = {"source_schema_version": 1, "source": "tiny fake", "mass_mev": {"electron": 0.51099895}}
CONFIG_DIGEST = "a" * 64


class CampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / "source.root"
        self.source.write_bytes(b"tiny injected source")
        self.executable = self.base / "backend.py"
        self.executable.write_text("#!/usr/bin/env python3\nprint('fake')\n")
        self.executable.chmod(0o755)
        self.helper = self.base / "validator.py"
        self.helper.write_text("# frozen synthetic helper\n")
        helper_patch = patch.object(runner, "helper_paths", return_value=[SCRIPT, self.helper])
        helper_patch.start()
        self.addCleanup(helper_patch.stop)
        # Suppress progress noise but exercise printing/heartbeat itself below.
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        self.options = runner.RunOptions(self.base / "campaign", self.source, self.executable,
                                         workers=2, stop=1, heartbeat_seconds=0.02)
        self.dispatched: list[int] = []
        self.dispatch_lock = threading.Lock()

    def source_loader(self, path: Path) -> dict:
        self.assertEqual(path, self.source)
        return copy.deepcopy(SOURCE_MANIFEST)

    def produce(self, shard: dict) -> int:
        with self.dispatch_lock:
            self.dispatched.append(shard["index"])
        Path(shard["temporary_output"]).write_bytes(f"tiny shard {shard['index']}".encode())
        Path(shard["temporary_log"]).write_text("all diagnostics passed\n")
        stats = {"command": shard["command"], "returncode": 0, "wall_seconds": 0.01,
                 "user_cpu_seconds": 0.005, "system_cpu_seconds": 0.001,
                 "peak_resident_bytes": 4096,
                 "measurement": "getrusage(RUSAGE_CHILDREN); one command per fresh runner process"}
        Path(shard["temporary_stats"]).write_text(json.dumps(stats))
        return 0

    def validate(self, path: Path, spec: dict, shard: dict) -> dict:
        self.assertEqual(path.read_bytes(), f"tiny shard {shard['index']}".encode())
        self.assertEqual(spec["source_table"]["manifest"], SOURCE_MANIFEST)
        return {"schema": runner.SCHEMA, "generated_events": 1_000_000,
                "seed": shard["seed"], "job_id": shard["job_id"],
                "configuration_sha256": CONFIG_DIGEST, "cuts_sha256": "b" * 64,
                "source_manifest_sha256": spec["source_table"]["manifest_sha256"],
                "invalid_events": 0, "transport_violations": 0, "capture_model_violations": 0,
                "scientific_valid": True, "neutron_processes_verified": True}

    def campaign(self, options=None, *, producer=None, validator=None, memory_probe=None):
        return runner.CampaignRunner(options or self.options, source_loader=self.source_loader,
                                     producer=producer or self.produce, validator=validator or self.validate,
                                     memory_probe=memory_probe or (lambda: 8 * 2**30))

    def resume_options(self, **changes):
        return dataclasses.replace(self.options, resume=True, **changes)

    def test_frozen_100m_new_seeds_and_true_coincidence_arguments(self) -> None:
        spec = runner.build_spec(self.options, SOURCE_MANIFEST)
        self.assertEqual((spec["jobs"], spec["events_per_job"], spec["total_events"]),
                         (100, 1_000_000, 100_000_000))
        self.assertEqual([s["seed"] for s in spec["shards"]], list(range(2026110000, 2026110100)))
        self.assertEqual(len({s["job_id"] for s in spec["shards"]}), 100)
        self.assertEqual(spec["source_table"]["sha256"], runner.file_digest(self.source))
        self.assertEqual(spec["source_table"]["manifest_sha256"], runner.json_digest(SOURCE_MANIFEST))
        self.assertEqual(spec["helpers"][1]["sha256"], runner.file_digest(self.helper))
        command = spec["shards"][0]["command"]
        self.assertEqual(command[:3], ["/bin/bash", str(runner.ENVIRONMENT_WRAPPER), str(self.executable)])
        self.assertEqual(command.count("--production-matrices"), 1)
        self.assertTrue(command[command.index("--production-matrices") + 1].startswith("--"))
        for flag, value in (("--events", "1000000"), ("--density", "0.916"),
                            ("--ls-composition", "gdls"), ("--gd-mass-fraction", "0.001"),
                            ("--proposal-flat-fraction", "0.5"), ("--prompt-window-ns", "200"),
                            ("--horizon-us", "200"), ("--source-table", str(self.source))):
            self.assertEqual(command[command.index(flag) + 1], value)
        for flag in ("--save-events", "--events-per-bin", "--energy-sampling", "--muon-veto"):
            self.assertNotIn(flag, command)
        self.assertTrue(all(value == "1" for value in spec["thread_environment"].values()))
        for shard in spec["shards"]:
            for key in ("directory", "output", "stats", "log", "temporary_output"):
                self.assertTrue(Path(shard[key]).is_absolute())

    def test_invalid_operational_options_and_corrupt_plan_rejected(self) -> None:
        for changes in ({"workers": 0}, {"workers": 17}, {"stop": 0}, {"stop": 101},
                        {"verify_only": True}, {"heartbeat_seconds": 0}, {"heartbeat_seconds": float("nan")},
                        {"resume": True, "dry_run": True}):
            with self.subTest(changes=changes), self.assertRaises(runner.CampaignError):
                self.campaign(dataclasses.replace(self.options, **changes))
        for key in ("seed", "job_id"):
            spec = runner.build_spec(self.options, SOURCE_MANIFEST)
            spec["shards"][1][key] = spec["shards"][0][key]
            spec["spec_sha256"] = runner.json_digest({k: v for k, v in spec.items() if k != "spec_sha256"})
            with self.assertRaises(runner.CampaignError):
                runner.validate_plan(spec)
        spec = runner.build_spec(self.options, SOURCE_MANIFEST)
        spec["shards"][0]["command"].append("--save-events")
        with self.assertRaisesRegex(runner.CampaignError, "digest"):
            runner.validate_plan(spec)

    def test_first_real_shard_is_alone_until_fully_accepted(self) -> None:
        checked_zero = threading.Event()
        zero_commit = []
        def producer(shard):
            if shard["index"] > 0:
                self.assertTrue(checked_zero.is_set())
                receipt = Path(shard["directory"]).parent / "shard-000" / "acceptance.json"
                self.assertTrue(receipt.is_file())
                zero_commit.append(json.loads((self.options.campaign_dir / "checkpoint.json").read_text())["shards"][0]["status"])
            return self.produce(shard)
        def validator(path, spec, shard):
            result = self.validate(path, spec, shard)
            if shard["index"] == 0:
                time.sleep(0.02)
                self.assertEqual(self.dispatched, [0])
                checked_zero.set()
            return result
        campaign = self.campaign(dataclasses.replace(self.options, stop=4), producer=producer, validator=validator)
        self.assertEqual(campaign.run(), 0)
        self.assertEqual(sorted(self.dispatched), [0, 1, 2, 3])
        self.assertEqual(zero_commit, ["accepted"] * 3)
        self.assertEqual(campaign.state["accepted_events"], 4_000_000)

    def test_resume_counts_zero_once_and_verify_only_is_read_only(self) -> None:
        first = self.campaign()
        self.assertEqual(first.run(), 0)
        spec_bytes = (first.campaign / "run_spec.json").read_bytes()
        receipt = first.campaign / "shards/shard-000/acceptance.json"
        receipt_bytes = receipt.read_bytes()
        resumed = self.campaign(self.resume_options(stop=4))
        self.assertEqual(resumed.run(), 0)
        self.assertEqual(sorted(self.dispatched), [0, 1, 2, 3])
        self.assertEqual(resumed.state["accepted_events"], 4_000_000)
        self.assertEqual((first.campaign / "run_spec.json").read_bytes(), spec_bytes)
        self.assertEqual(receipt.read_bytes(), receipt_bytes)
        checkpoint_bytes = (first.campaign / "checkpoint.json").read_bytes()
        self.assertEqual(self.campaign(self.resume_options(verify_only=True)).run(), 0)
        self.assertEqual((first.campaign / "checkpoint.json").read_bytes(), checkpoint_bytes)
        self.assertEqual(self.dispatched.count(0), 1)

    def test_full_content_audit_not_existence_and_no_reproduction(self) -> None:
        campaign = self.campaign()
        self.assertEqual(campaign.run(), 0)
        output = Path(campaign.spec["shards"][0]["output"])
        output.write_bytes(b"corrupt but existing ROOT placeholder")
        with self.assertRaisesRegex(runner.CampaignError, "audit refused"):
            self.campaign(self.resume_options()).run()
        self.assertEqual(self.dispatched, [0])

    def test_changes_to_source_exe_or_manifest_helper_refuse_resume(self) -> None:
        options = self.options
        self.assertEqual(self.campaign(options).run(), 0)
        for path in (self.source, self.executable, self.helper):
            old = path.read_bytes()
            path.write_bytes(old + b"changed")
            with self.subTest(path=path), self.assertRaisesRegex(runner.CampaignError, "matching"):
                self.campaign(dataclasses.replace(options, resume=True)).run()
            path.write_bytes(old)
        campaign = self.campaign(dataclasses.replace(options, resume=True))
        campaign.source_loader = lambda _: {**SOURCE_MANIFEST, "changed": True}
        with self.assertRaisesRegex(runner.CampaignError, "matching"):
            campaign.run()
        self.assertEqual(self.dispatched, [0])

    def test_receipt_recovers_after_checkpoint_crash_without_retry(self) -> None:
        campaign = self.campaign()
        self.assertEqual(campaign.run(), 0)
        checkpoint = json.loads((campaign.campaign / "checkpoint.json").read_text())
        checkpoint["shards"][0] = {"index": 0, "status": "running"}
        checkpoint["accepted_events"] = 0
        (campaign.campaign / "checkpoint.json").write_text(json.dumps(checkpoint))
        resumed = self.campaign(self.resume_options())
        self.assertEqual(resumed.run(), 0)
        self.assertEqual(resumed.state["accepted_events"], 1_000_000)
        self.assertEqual(self.dispatched, [0])

    def test_receipt_records_the_actual_shard_size(self) -> None:
        campaign = self.campaign()
        self.assertEqual(campaign.run(), 0)
        shard = {**campaign.spec["shards"][0], "events": 568_182}
        validation = {"generated_events": shard["events"]}
        receipt = campaign._receipt(shard, validation)
        self.assertEqual(receipt["generated_events"], validation["generated_events"])

    def test_receipt_corruption_and_missing_accepted_receipt_refused(self) -> None:
        campaign = self.campaign()
        campaign.run()
        receipt = campaign.campaign / "shards/shard-000/acceptance.json"
        before = receipt.read_bytes()
        changed = json.loads(before)
        changed["seed"] += 1
        receipt.write_text(json.dumps(changed))
        with self.assertRaisesRegex(runner.CampaignError, "receipt"):
            self.campaign(self.resume_options()).run()
        receipt.write_bytes(before)
        receipt.unlink()
        with self.assertRaisesRegex(runner.CampaignError, "receipt"):
            self.campaign(self.resume_options()).run()
        self.assertEqual(self.dispatched, [0])

    def test_partial_failed_attempt_is_never_accepted_or_retried(self) -> None:
        def partial(shard):
            self.dispatched.append(shard["index"])
            Path(shard["temporary_output"]).write_bytes(b"incomplete retained")
            return 137
        campaign = self.campaign(dataclasses.replace(self.options, stop=10), producer=partial)
        self.assertEqual(campaign.run(), 1)
        self.assertEqual(self.dispatched, [0])
        self.assertEqual(campaign.state["accepted_events"], 0)
        partial_path = Path(campaign.spec["shards"][0]["temporary_output"])
        before = partial_path.read_bytes()
        with self.assertRaisesRegex(runner.CampaignError, "failed attempt"):
            self.campaign(self.resume_options(stop=10)).run()
        self.assertEqual(partial_path.read_bytes(), before)
        self.assertEqual(self.dispatched, [0])

    def test_science_failure_drains_existing_and_stops_new_admissions(self) -> None:
        self.assertEqual(self.campaign().run(), 0)
        both = threading.Barrier(2)
        def synchronized(shard):
            result = self.produce(shard)
            both.wait(timeout=3)
            if shard["index"] == 2:
                time.sleep(0.08)
            return result
        def fail(path, spec, shard):
            if shard["index"] == 1:
                raise ValueError("capture_model_violations=1")
            return self.validate(path, spec, shard)
        campaign = self.campaign(self.resume_options(stop=10), producer=synchronized, validator=fail)
        self.assertEqual(campaign.run(), 1)
        self.assertEqual(sorted(self.dispatched), [0, 1, 2])
        self.assertEqual(campaign.state["shards"][1]["status"], "failed")
        self.assertEqual(campaign.state["shards"][2]["status"], "accepted")
        self.assertEqual(campaign.state["accepted_events"], 2_000_000)
        self.assertFalse(Path(campaign.spec["shards"][3]["directory"]).exists())

    def test_serialized_validators_bound_memory_even_with_parallel_transport(self) -> None:
        self.campaign().run()
        active = 0
        maximum = 0
        mutex = threading.Lock()
        def slow_validator(path, spec, shard):
            nonlocal active, maximum
            with mutex:
                active += 1
                maximum = max(maximum, active)
            try:
                time.sleep(0.02)
                return self.validate(path, spec, shard)
            finally:
                with mutex:
                    active -= 1
        campaign = self.campaign(self.resume_options(stop=6), validator=slow_validator)
        self.assertEqual(campaign.run(), 0)
        self.assertEqual(maximum, 1)

    def test_first_real_rss_adapts_worker_count_to_available_memory(self) -> None:
        def high_rss(shard):
            code = self.produce(shard)
            path = Path(shard["temporary_stats"])
            value = json.loads(path.read_text())
            value["peak_resident_bytes"] = 3 * 2**30
            path.write_text(json.dumps(value))
            return code
        options = dataclasses.replace(self.options, workers=6, stop=3)
        campaign = self.campaign(options, producer=high_rss, memory_probe=lambda: 8 * 2**30)
        self.assertEqual(campaign.run(), 0)
        self.assertEqual(campaign.effective_workers, 1)
        self.assertEqual(campaign.state["first_shard_gate"]["workers_requested"], 6)
        self.assertEqual(campaign.state["first_shard_gate"]["peak_resident_bytes"], 3 * 2**30)

    def test_insufficient_memory_stops_after_accepted_first_shard(self) -> None:
        campaign = self.campaign(dataclasses.replace(self.options, stop=2), memory_probe=lambda: 1)
        with self.assertRaisesRegex(runner.CampaignError, "insufficient available RAM"):
            campaign.run()
        self.assertEqual(self.dispatched, [0])
        self.assertEqual(campaign.state["accepted_events"], 1_000_000)

    def test_stop_request_drains_first_real_shard_without_more_transport(self) -> None:
        campaign = self.campaign(dataclasses.replace(self.options, stop=10))
        def stop_after_launch(shard):
            result = self.produce(shard)
            campaign.request_stop()
            return result
        campaign.producer = stop_after_launch
        self.assertEqual(campaign.run(), 1)
        self.assertEqual(self.dispatched, [0])
        self.assertEqual(campaign.state["accepted_events"], 1_000_000)

    def test_existing_directory_and_concurrent_owner_refused(self) -> None:
        self.options.campaign_dir.mkdir()
        marker = self.options.campaign_dir / "marker"
        marker.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.campaign().run()
        self.assertEqual(marker.read_bytes(), b"keep")
        marker.unlink()
        self.options.campaign_dir.rmdir()
        self.campaign().run()
        with runner._campaign_lock(self.options.campaign_dir):
            with self.assertRaisesRegex(runner.CampaignError, "owned"):
                self.campaign(self.resume_options()).run()

    def test_dry_run_no_campaign_directory_no_transport(self) -> None:
        campaign = self.campaign(dataclasses.replace(self.options, dry_run=True))
        self.assertEqual(campaign.run(), 0)
        self.assertFalse(campaign.campaign.exists())
        self.assertEqual(self.dispatched, [])
        self.assertEqual(len(campaign.spec["shards"]), 100)

    def test_validator_certification_identity_and_bool_strictness(self) -> None:
        for changes in ({"generated_events": 999999}, {"seed": 2026110099},
                        {"scientific_valid": 1}, {"neutron_processes_verified": False},
                        {"capture_model_violations": True}, {"configuration_sha256": "x" * 64}):
            path = self.base / "tiny.root"
            path.write_bytes(b"tiny shard 0")
            campaign = self.campaign()
            campaign.spec = runner.build_spec(self.options, SOURCE_MANIFEST)
            def changed_validator(path, spec, shard):
                return {**self.validate(path, spec, shard), **changes}
            campaign.validator = changed_validator
            with self.subTest(changes=changes), self.assertRaises(runner.CampaignError):
                campaign._validate(path, campaign.spec["shards"][0])

    def test_real_reader_interface_exact_n_and_config_and_cut_checks(self) -> None:
        spec = runner.build_spec(self.options, SOURCE_MANIFEST)
        shard = spec["shards"][0]
        configuration = {**runner.FIXED_CONFIGURATION, "source_table": str(self.source),
                         "ls_element_mass_fractions": {"H": 0.1201, "C": 0.8776, "N": 0.0004, "O": 0.0009, "Gd": 0.001},
                         "material_temperature_kelvin": 223.15}
        manifest = {"schema": runner.SCHEMA, "production_matrices": True,
                    "generated_events": 1_000_000, "seed": shard["seed"], "job_id": shard["job_id"],
                    "source_manifest": SOURCE_MANIFEST, "configuration": configuration,
                    "cuts": copy.deepcopy(runner.FIXED_CUTS),
                    "diagnostics": {"scientific_valid": True, "neutron_processes_verified": True,
                                    "invalid_events": 0, "transport_violations": 0, "capture_model_violations": 0}}
        calls = []
        module = types.ModuleType("coincidence_matrix_io")
        def read(path, expected_events=None):
            calls.append(expected_events)
            return types.SimpleNamespace(manifest=manifest)
        module.read_matrices = read
        with patch.dict(sys.modules, {"coincidence_matrix_io": module}):
            result = runner.validate_shard(self.base / "not_real.root", spec, shard)
            self.assertEqual(calls, [1_000_000])
            self.assertEqual(result["generated_events"], 1_000_000)
            for section, key, value in (("configuration", "ls_composition", "hc"),
                                        ("configuration", "transport_horizon_ns", 100000),
                                        ("configuration", "material_temperature_kelvin", 293.15),
                                        ("cuts", "muon_veto", True), ("cuts", "boundaries", "inclusive"),
                                        ("diagnostics", "capture_model_violations", 1)):
                old = manifest[section][key]
                manifest[section][key] = value
                with self.subTest(key=key), self.assertRaises(runner.CampaignError):
                    runner.validate_shard(self.base / "not_real.root", spec, shard)
                manifest[section][key] = old

    def test_timing_subprocess_singlethread_environment_and_wrapper(self) -> None:
        spec = runner.build_spec(self.options, SOURCE_MANIFEST)
        with patch.object(runner.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)) as run:
            self.assertEqual(runner.run_timed(spec["shards"][0]), 0)
        command = run.call_args.args[0]
        self.assertIn(str(runner.TIMED_RUNNER), command)
        self.assertEqual(command[command.index("--") + 1:][:2], ["/bin/bash", str(runner.ENVIRONMENT_WRAPPER)])
        self.assertTrue(run.call_args.kwargs["start_new_session"])
        for key in runner.THREAD_ENVIRONMENT:
            self.assertEqual(run.call_args.kwargs["env"][key], "1")

    def test_full_100_shard_finalization_merge_and_audit(self) -> None:
        options = dataclasses.replace(self.options, stop=100, workers=6)
        commands = []
        def finalize_command(command, **kwargs):
            commands.append(command)
            self.assertIn(str(runner.MERGER), command)
            self.assertEqual(command.count("--input"), 100)
            self.assertEqual(command.count("--receipt"), 100)
            self.assertEqual(command[command.index("--expected-events") + 1], "100000000")
            Path(command[command.index("--output") + 1]).write_bytes(b"tiny merged canonical ROOT")
            return types.SimpleNamespace(returncode=0)
        campaign = self.campaign(options)
        merged_reads = []
        def validate_merged(path):
            self.assertEqual(path.read_bytes(), b"tiny merged canonical ROOT")
            merged_reads.append(path)
        campaign._validate_merged = validate_merged
        with patch.object(runner.subprocess, "run", side_effect=finalize_command):
            self.assertEqual(campaign.run(), 0)
        self.assertEqual(len(commands), 1)
        self.assertEqual(sorted(self.dispatched), list(range(100)))
        self.assertEqual(campaign.state["accepted_events"], 100_000_000)
        self.assertEqual(campaign.state["status"], "matrices_complete")
        receipt = json.loads((campaign.campaign / "final/acceptance.json").read_text())
        self.assertEqual(receipt["generated_events"], 100_000_000)
        self.assertEqual(receipt["status"], "matrices_complete")
        self.assertEqual(set(receipt["files"]), {"merge_log", "output"})
        self.assertEqual(len(merged_reads), 1)
        before = (campaign.campaign / "checkpoint.json").read_bytes()
        audit = self.campaign(dataclasses.replace(options, resume=True, verify_only=True))
        audit._validate_merged = validate_merged
        self.assertEqual(audit.run(), 0)
        self.assertEqual((campaign.campaign / "checkpoint.json").read_bytes(), before)
        self.assertEqual(len(merged_reads), 2)
        (campaign.campaign / "final/merge.log").write_text("changed")
        with self.assertRaisesRegex(runner.CampaignError, "content hash"):
            audit.run()
        self.assertEqual(len(self.dispatched), 100)

    def test_finalization_failure_retains_artifacts_and_never_auto_retries(self) -> None:
        options = dataclasses.replace(self.options, stop=100, workers=6)
        campaign = self.campaign(options)
        with patch.object(runner.subprocess, "run", return_value=types.SimpleNamespace(returncode=2)) as command:
            with self.assertRaisesRegex(runner.CampaignError, "merge exited 2"):
                campaign.run()
        self.assertEqual(command.call_count, 1)
        self.assertEqual(campaign.state["accepted_events"], 100_000_000)
        self.assertEqual(campaign.state["status"], "finalization_failed")
        self.assertTrue((campaign.campaign / "final/merge.log").is_file())
        self.assertFalse((campaign.campaign / "final/acceptance.json").exists())
        with patch.object(runner.subprocess, "run") as command:
            with self.assertRaises((runner.CampaignError, OSError)):
                self.campaign(dataclasses.replace(options, resume=True)).run()
        command.assert_not_called()
        self.assertEqual(len(self.dispatched), 100)

    def test_import_and_cli_help_do_not_require_root_dependencies(self) -> None:
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--help"],
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--dry-run", result.stdout)
        self.assertIn("--verify-only", result.stdout)


if __name__ == "__main__":
    unittest.main()
