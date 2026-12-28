"""Unit and local-execution tests for nodes.experiment_runner_node and CLI."""

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from main import main
from nodes.experiment_runner_node import (
    EXPERIMENT_SYSTEM_PROMPT,
    GeneratedExperimentScript,
    build_optimized_experiment_runner,
    build_paper_experiment_bundle,
    generate_experiment_script,
    list_paper_experiments,
    repair_experiment_bundle,
    repair_experiment_script,
    run_experiment_bundle,
    select_experiment_subset,
)
from nodes.probe_codegen_node import PROBE_SYSTEM_PROMPT


def _sample_report(*, with_code: bool = True, with_candidates: bool = True) -> dict:
    if not with_candidates:
        return {
            "paper_id": "W_EMPTY",
            "title": "Empty Paper",
            "experiments": [],
            "contributions": [],
        }

    artifacts = [{"kind": "code", "location": "https://github.com/org/repo"}] if with_code else []
    return {
        "paper_id": "W12345",
        "title": "Test Paper",
        "experiments": [
            {
                "id": "exp-1",
                "experiment": "Baseline single-GPU run",
                "importance": "main",
                "required_runs": ["run 1", "run 2"],
                "artifacts": artifacts,
                "hardware_fit": [{"hardware": "NVIDIA T4", "status": "fits"}],
                "reproduction_scope": {"reduced_setup": "1x T4 fp16"},
                "missing_information": [],
                "workload_probe": {"estimated_full_minutes": 12.5},
            },
            {
                "id": "exp-2",
                "experiment": "Distributed multi-GPU ablation",
                "importance": "ablation",
                "required_runs": ["run A using DDP on 2x GPU"],
                "artifacts": artifacts,
                "hardware_fit": [{"hardware": "NVIDIA T4", "status": "likely_fits"}],
                "reproduction_scope": {"reduced_setup": "DistributedDataParallel 2x T4"},
                "missing_information": [],
                "workload_probe": {"estimated_full_minutes": 45.0},
            },
            {
                "id": "exp-3",
                "experiment": "Quick synthetic check",
                "importance": "auxiliary",
                "required_runs": ["run X"],
                "artifacts": artifacts,
                "hardware_fit": [],
                "reproduction_scope": {"reduced_setup": "single GPU"},
                "missing_information": [],
            },
        ],
        "contributions": [
            {
                "id": "c1",
                "claim": "Main claim",
                "sources": ["sec 5"],
                "evidence": [{"experiment_ids": ["exp-1", "exp-2"]}],
                "proposals": [{"id": "p1", "experiment_id": "exp-1", "summary": "Run exp-1"}],
            },
            {
                "id": "c2",
                "claim": "Aux claim",
                "sources": ["sec 6"],
                "evidence": [{"experiment_ids": ["exp-3"]}],
                "proposals": [],
            },
        ],
    }


class TestListAndSelectExperiments(unittest.TestCase):
    def test_list_paper_experiments(self):
        report = _sample_report()
        items = list_paper_experiments(report)
        self.assertEqual([i["experiment_id"] for i in items], ["exp-1", "exp-2", "exp-3"])

        by_id = {i["experiment_id"]: i for i in items}
        self.assertTrue(by_id["exp-1"]["suggested"])
        self.assertTrue(by_id["exp-1"]["has_proposal"])
        self.assertEqual(by_id["exp-1"]["hardware_fit"], "fits")
        self.assertEqual(by_id["exp-1"]["estimated_minutes"], 12.5)
        self.assertEqual(by_id["exp-1"]["required_runs_count"], 2)
        self.assertEqual(by_id["exp-1"]["code_url"], "https://github.com/org/repo")

        self.assertFalse(by_id["exp-2"]["suggested"])
        self.assertEqual(by_id["exp-2"]["hardware_fit"], "likely_fits")
        self.assertEqual(by_id["exp-3"]["hardware_fit"], "unknown")
        self.assertIsNone(by_id["exp-3"]["estimated_minutes"])

    def test_select_experiment_subset_custom_order_dedup_and_errors(self):
        report = _sample_report()

        selected = select_experiment_subset(report, ["exp-3", "exp-1", "exp-3", "exp-2"])
        self.assertEqual([s["experiment_id"] for s in selected], ["exp-3", "exp-1", "exp-2"])
        self.assertEqual([s["priority"] for s in selected], [1, 2, 3])
        self.assertEqual([s["gpu_requirement"] for s in selected], [1, 1, 2])
        self.assertEqual(selected[1]["estimated_minutes"], 12.5)
        self.assertEqual(selected[2]["estimated_minutes"], 45.0)

        with self.assertRaises(ValueError) as ctx:
            select_experiment_subset(report, ["exp-1", "exp-999"])
        self.assertIn("exp-999", str(ctx.exception))
        self.assertIn("exp-1", str(ctx.exception))

        default_selected = select_experiment_subset(report, None)
        self.assertEqual([s["experiment_id"] for s in default_selected], ["exp-1", "exp-3"])

        with self.assertRaises(ValueError):
            select_experiment_subset(_sample_report(with_candidates=False))


class TestGenerateExperimentScript(unittest.TestCase):
    def _mock_model(self, generated: GeneratedExperimentScript):
        structured = MagicMock()
        structured.invoke.return_value = generated
        model_instance = MagicMock()
        model_instance.with_structured_output.return_value = structured
        return model_instance

    def test_system_prompt_has_kaggle_requirements(self):
        for token in (
            "VideoReader",
            "is_torchao_available",
            "WANDB_DISABLED",
            "fp16",
            "experiment_result.json",
            "nyu-mll/glue",
            "bitsandbytes",
            'tempfile.mkdtemp(prefix="repo_")',
        ):
            self.assertIn(token, EXPERIMENT_SYSTEM_PROMPT)
            if token != "experiment_result.json":
                self.assertIn(token, PROBE_SYSTEM_PROMPT)

    def test_generate_with_and_without_github_url_and_syntax_check(self):
        valid_resp = GeneratedExperimentScript(
            script="import argparse\nprint('ok')\n",
            gpu_requirement=1,
            assumptions=["T4 fp16"],
            upstream_risks=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch("nodes.experiment_runner_node.fetch_github_repo_context") as mock_fetch, \
                 patch("nodes.experiment_runner_node._load_gemini_model", return_value=self._mock_model(valid_resp)):
                mock_fetch.return_value = {"repo_url": "https://github.com/org/repo", "files": {}}
                res_code = generate_experiment_script(
                    _sample_report(with_code=True),
                    "exp-1",
                    out_path=tmp_path / "with_code.py",
                )
            mock_fetch.assert_called_once_with("https://github.com/org/repo")
            self.assertEqual(res_code["code_url"], "https://github.com/org/repo")
            self.assertTrue((tmp_path / "with_code.py").is_file())

            with patch("nodes.experiment_runner_node.fetch_github_repo_context") as mock_fetch_no_code, \
                 patch("nodes.experiment_runner_node._load_gemini_model", return_value=self._mock_model(valid_resp)):
                res_no_code = generate_experiment_script(
                    _sample_report(with_code=False),
                    "exp-1",
                    out_path=tmp_path / "no_code.py",
                )
            mock_fetch_no_code.assert_not_called()
            self.assertIsNone(res_no_code["code_url"])
            self.assertTrue((tmp_path / "no_code.py").is_file())

            bad_resp = GeneratedExperimentScript(
                script="def broken(:\n",
                gpu_requirement=1,
                assumptions=[],
                upstream_risks=[],
            )
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=self._mock_model(bad_resp)):
                with self.assertRaises(ValueError):
                    generate_experiment_script(
                        _sample_report(with_code=False),
                        "exp-1",
                        out_path=tmp_path / "bad.py",
                    )


class TestBuildBundleAndParallelScheduler(unittest.TestCase):
    def test_build_bundle_fetches_repo_context_once(self):
        report = _sample_report(with_code=True)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bundle"

            def fake_gen(rep, exp_id, *, out_path, repo_context=None, **kwargs):
                Path(out_path).write_text("print('hi')\n", encoding="utf-8")
                return {
                    "script_path": str(out_path),
                    "experiment_id": exp_id,
                    "gpu_requirement": 2 if exp_id == "exp-2" else 1,
                    "assumptions": [],
                    "upstream_risks": [],
                }

            with patch("nodes.experiment_runner_node.fetch_github_repo_context") as mock_fetch:
                mock_fetch.return_value = {"repo_url": "https://github.com/org/repo", "files": {"README.md": "hi"}}
                manifest = build_paper_experiment_bundle(
                    report,
                    experiment_ids=["exp-1", "exp-2", "exp-3"],
                    out_dir=out_dir,
                    generate_fn=fake_gen,
                )

            mock_fetch.assert_called_once_with("https://github.com/org/repo")
            self.assertTrue((out_dir / "run_experiments.py").is_file())
            self.assertTrue((out_dir / "bundle_manifest.json").is_file())
            self.assertEqual(manifest["selected_experiments"], ["exp-1", "exp-2", "exp-3"])
            compile(Path(manifest["runner_script"]).read_text(encoding="utf-8"), "run_experiments.py", "exec")

    def test_parallel_1gpu_and_exclusive_2gpu_and_error_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trace_log = tmp_path / "trace.jsonl"

            def _make_dummy_script(name: str, sleep_sec: float, fail: bool = False) -> Path:
                p = tmp_path / name
                p.write_text(
                    "import argparse, json, os, time\n"
                    "from pathlib import Path\n"
                    "parser = argparse.ArgumentParser()\n"
                    "parser.add_argument('--output-dir', type=Path, required=True)\n"
                    "args = parser.parse_args()\n"
                    "args.output_dir.mkdir(parents=True, exist_ok=True)\n"
                    f"t0 = time.monotonic()\n"
                    f"time.sleep({sleep_sec})\n"
                    f"t1 = time.monotonic()\n"
                    "entry = {'script': " + repr(name) + ", 'gpus': os.environ.get('CUDA_VISIBLE_DEVICES'), 't0': t0, 't1': t1}\n"
                    f"with open({str(trace_log)!r}, 'a', encoding='utf-8') as f:\n"
                    "    f.write(json.dumps(entry) + '\\n')\n"
                    + ("raise RuntimeError('boom')\n" if fail else
                       "(args.output_dir / 'experiment_result.json').write_text(json.dumps({'status': 'ok', 'metrics': {'acc': 0.9}}), encoding='utf-8')\n"),
                    encoding="utf-8",
                )
                return p

            s1 = _make_dummy_script("s1.py", 0.35)
            s2 = _make_dummy_script("s2.py", 0.35)
            s_fail = _make_dummy_script("s_fail.py", 0.05, fail=True)
            s_2gpu = _make_dummy_script("s_2gpu.py", 0.20)

            runner_code = build_optimized_experiment_runner(
                [
                    {"experiment_id": "e1", "script_path": s1, "gpu_requirement": 1, "estimated_minutes": 10.0, "priority": 1},
                    {"experiment_id": "e2", "script_path": s2, "gpu_requirement": 1, "estimated_minutes": 10.0, "priority": 2},
                    {"experiment_id": "e_fail", "script_path": s_fail, "gpu_requirement": 1, "estimated_minutes": 5.0, "priority": 3},
                    {"experiment_id": "e_2gpu", "script_path": s_2gpu, "gpu_requirement": 2, "estimated_minutes": 20.0, "priority": 4},
                ],
                max_parallel_gpus=2,
                optimize_order=False,
                paper_id="W_TEST",
            )
            runner_path = tmp_path / "run_experiments.py"
            runner_path.write_text(runner_code, encoding="utf-8")
            out_dir = tmp_path / "out"

            env = os.environ.copy()
            env["EXPERIMENT_RUNNER_FORCE_GPU_COUNT"] = "2"
            t_start = time.monotonic()
            proc = subprocess.run(
                [sys.executable, str(runner_path), "--output-dir", str(out_dir)],
                capture_output=True,
                text=True,
                env=env,
            )
            wall_time = time.monotonic() - t_start
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            report = json.loads((out_dir / "experiments_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["gpu_count"], 2)
            by_id = {j["experiment_id"]: j for j in report["jobs"]}

            # 2 single-GPU jobs ran concurrently on GPU 0 and GPU 1
            self.assertEqual({by_id["e1"]["gpu_assigned"], by_id["e2"]["gpu_assigned"]}, {"0", "1"})
            self.assertLess(wall_time, 0.90)

            # Failing job is isolated; remaining jobs still succeed
            self.assertEqual(by_id["e_fail"]["status"], "error")
            self.assertEqual(by_id["e1"]["status"], "ok")
            self.assertEqual(by_id["e2"]["status"], "ok")
            self.assertEqual(by_id["e_2gpu"]["status"], "ok")
            self.assertEqual(by_id["e_2gpu"]["gpu_assigned"], "0,1")
            self.assertEqual(by_id["e_2gpu"]["result"]["metrics"]["acc"], 0.9)

            # 2-GPU job did not overlap any 1-GPU job
            traces = [json.loads(line) for line in trace_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            two_gpu_trace = next(t for t in traces if t["script"] == "s_2gpu.py")
            for other in traces:
                if other["script"] == "s_2gpu.py":
                    continue
                overlaps = not (other["t1"] <= two_gpu_trace["t0"] or other["t0"] >= two_gpu_trace["t1"])
                self.assertFalse(overlaps, msg=f"2-GPU job overlapped with {other}")

    def test_optimize_order_lpt_dispatches_longest_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            order_log = tmp_path / "order.txt"

            scripts = []
            for name in ("short.py", "long.py", "mid.py"):
                p = tmp_path / name
                p.write_text(
                    "import argparse\nfrom pathlib import Path\n"
                    "parser = argparse.ArgumentParser()\n"
                    "parser.add_argument('--output-dir', type=Path, required=True)\n"
                    "args = parser.parse_args()\n"
                    "args.output_dir.mkdir(parents=True, exist_ok=True)\n"
                    f"with open({str(order_log)!r}, 'a', encoding='utf-8') as f:\n"
                    f"    f.write({name!r} + '\\n')\n",
                    encoding="utf-8",
                )
                scripts.append(p)

            runner_code = build_optimized_experiment_runner(
                [
                    {"experiment_id": "short", "script_path": scripts[0], "gpu_requirement": 1, "estimated_minutes": 5.0, "priority": 1},
                    {"experiment_id": "long", "script_path": scripts[1], "gpu_requirement": 1, "estimated_minutes": 60.0, "priority": 2},
                    {"experiment_id": "mid", "script_path": scripts[2], "gpu_requirement": 1, "estimated_minutes": 20.0, "priority": 3},
                ],
                max_parallel_gpus=1,
                optimize_order=True,
            )
            runner_path = tmp_path / "run_experiments.py"
            runner_path.write_text(runner_code, encoding="utf-8")
            out_dir = tmp_path / "out"

            env = os.environ.copy()
            env["EXPERIMENT_RUNNER_FORCE_GPU_COUNT"] = "1"
            proc = subprocess.run([sys.executable, str(runner_path), "--output-dir", str(out_dir)], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertEqual(order_log.read_text(encoding="utf-8").splitlines(), ["long.py", "mid.py", "short.py"])


class TestCLIExperiments(unittest.TestCase):
    def test_cli_list_and_build_experiments_export_and_local(self):
        report = _sample_report(with_code=False)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            report_path = tmp_path / "report.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")

            buf = io.StringIO()
            with patch.object(sys, "argv", ["main.py", "--list-experiments", str(report_path)]), \
                 redirect_stdout(buf):
                main()
            listed = json.loads(buf.getvalue())
            self.assertEqual([x["experiment_id"] for x in listed], ["exp-1", "exp-2", "exp-3"])

            out_dir = tmp_path / "bundle_export"
            generated_script = (
                "import argparse, json\n"
                "from pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--output-dir', type=Path, required=True)\n"
                "a = p.parse_args()\n"
                "a.output_dir.mkdir(parents=True, exist_ok=True)\n"
                "(a.output_dir / 'experiment_result.json').write_text(json.dumps({'status': 'ok', 'metrics': {'loss': 0.1}}))\n"
            )
            mock_model = MagicMock()
            mock_model.with_structured_output.return_value.invoke.return_value = GeneratedExperimentScript(
                script=generated_script,
                gpu_requirement=1,
                assumptions=[],
                upstream_risks=[],
            )

            buf_export = io.StringIO()
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=mock_model), \
                 patch.object(sys, "argv", [
                     "main.py",
                     "--build-experiments", str(report_path),
                     "--experiment-ids", "exp-3", "exp-1",
                     "--optimize-order",
                     "--max-parallel-gpus", "2",
                     "--experiments-out", str(out_dir),
                 ]), \
                 redirect_stdout(buf_export):
                main()
            export_res = json.loads(buf_export.getvalue())
            self.assertEqual(export_res["manifest"]["selected_experiments"], ["exp-3", "exp-1"])
            self.assertNotIn("execution", export_res)

            out_local = tmp_path / "bundle_local"
            buf_local = io.StringIO()
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=mock_model), \
                 patch.dict(os.environ, {"EXPERIMENT_RUNNER_FORCE_GPU_COUNT": "2"}), \
                 patch.object(sys, "argv", [
                     "main.py",
                     "--build-experiments", str(report_path),
                     "--experiment-ids", "exp-1", "exp-3",
                     "--probe-backend", "local",
                     "--experiments-out", str(out_local),
                 ]), \
                 redirect_stdout(buf_local):
                main()
            local_res = json.loads(buf_local.getvalue())
            self.assertEqual(local_res["execution"]["backend"], "local")
            self.assertEqual(local_res["execution"]["status"], "ok")
            self.assertEqual(len(local_res["execution"]["jobs"]), 2)
            self.assertTrue(all(j["status"] == "ok" for j in local_res["execution"]["jobs"]))


class TestRepairExperiments(unittest.TestCase):
    def _mock_model(self, repaired: GeneratedExperimentScript):
        structured = MagicMock()
        structured.invoke.return_value = repaired
        model_instance = MagicMock()
        model_instance.with_structured_output.return_value = structured
        return model_instance

    def test_repair_experiment_script_overwrites_and_checks_syntax(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_path = Path(tmp) / "1_exp-1.py"
            script_path.write_text("print('broken')\n", encoding="utf-8")

            bad_resp = GeneratedExperimentScript(
                script="def bad(:\n",
                gpu_requirement=1,
                assumptions=[],
                upstream_risks=[],
            )
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=self._mock_model(bad_resp)):
                with self.assertRaises(ValueError):
                    repair_experiment_script(script_path, "SyntaxError")
            self.assertEqual(script_path.read_text(encoding="utf-8"), "print('broken')\n")

            good_resp = GeneratedExperimentScript(
                script="import argparse\nprint('fixed')\n",
                gpu_requirement=2,
                assumptions=["needs 2 GPUs"],
                upstream_risks=["tight VRAM"],
            )
            mock_model = self._mock_model(good_resp)
            long_log = "X" * 5000 + "TAIL_ERR"
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=mock_model):
                res = repair_experiment_script(script_path, long_log, model_name="gpt-4.1")

            self.assertEqual(script_path.read_text(encoding="utf-8"), "import argparse\nprint('fixed')\n")
            self.assertEqual(res["script_path"], str(script_path))
            self.assertEqual(res["gpu_requirement"], 2)
            self.assertEqual(res["assumptions"], ["needs 2 GPUs"])
            self.assertEqual(res["upstream_risks"], ["tight VRAM"])
            invoked_msgs = mock_model.with_structured_output.return_value.invoke.call_args[0][0]
            human_payload = json.loads(invoked_msgs[1][1])
            self.assertEqual(len(human_payload["error_log_tail"]), 4000)
            self.assertTrue(human_payload["error_log_tail"].endswith("TAIL_ERR"))

    def test_repair_experiment_bundle_only_failed_and_all_and_zero_failed(self):
        report = _sample_report(with_code=False)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"

            def fake_gen(rep, exp_id, *, out_path, **kwargs):
                Path(out_path).write_text(f"print('{exp_id}')\n", encoding="utf-8")
                return {"script_path": str(out_path), "gpu_requirement": 1, "assumptions": [], "upstream_risks": []}

            build_paper_experiment_bundle(
                report,
                experiment_ids=["exp-1", "exp-2", "exp-3"],
                out_dir=bundle_dir,
                generate_fn=fake_gen,
                max_parallel_gpus=2,
                optimize_order=True,
            )

            # 1) Zero failed jobs -> repair_fn not called
            ok_report_path = Path(tmp) / "ok_report.json"
            ok_report_path.write_text(json.dumps({
                "jobs": [
                    {"experiment_id": "exp-1", "status": "ok"},
                    {"experiment_id": "exp-2", "status": "ok"},
                    {"experiment_id": "exp-3", "status": "ok"},
                ]
            }), encoding="utf-8")
            spy_repair = MagicMock()
            zero_res = repair_experiment_bundle(bundle_dir, ok_report_path, repair_fn=spy_repair)
            spy_repair.assert_not_called()
            self.assertEqual(zero_res["repaired_experiment_ids"], [])
            self.assertEqual(zero_res["skipped_ok_experiment_ids"], ["exp-1", "exp-2", "exp-3"])
            self.assertEqual(zero_res["rebuilt_job_count"], 0)

            # 2) Partial failure with only_failed=True
            fail_report_path = Path(tmp) / "fail_report.json"
            fail_report_path.write_text(json.dumps({
                "jobs": [
                    {"experiment_id": "exp-1", "status": "ok"},
                    {"experiment_id": "exp-2", "status": "error", "error": "HfUriError: glue", "stderr_tail": "trace"},
                    {"experiment_id": "exp-3", "status": "oom", "result": {"error": "CUDA OOM"}},
                ]
            }), encoding="utf-8")

            repaired_calls = []

            def fake_repair(script_path, error_log, **kwargs):
                repaired_calls.append((Path(script_path).name, error_log))
                Path(script_path).write_text("print('repaired')\n", encoding="utf-8")
                return {
                    "script_path": str(script_path),
                    "gpu_requirement": 2 if "exp-2" in str(script_path) else 1,
                    "assumptions": ["fixed"],
                    "upstream_risks": [],
                }

            res_only_failed = repair_experiment_bundle(bundle_dir, fail_report_path, repair_fn=fake_repair, only_failed=True)
            self.assertEqual(res_only_failed["repaired_experiment_ids"], ["exp-2", "exp-3"])
            self.assertEqual(res_only_failed["skipped_ok_experiment_ids"], ["exp-1"])
            self.assertEqual(res_only_failed["rebuilt_job_count"], 2)
            self.assertEqual([c[0] for c in repaired_calls], ["2_exp-2.py", "3_exp-3.py"])
            self.assertIn("HfUriError: glue", repaired_calls[0][1])
            self.assertIn("CUDA OOM", repaired_calls[1][1])

            manifest_updated = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
            by_id = {j["experiment_id"]: j for j in manifest_updated["jobs"]}
            self.assertEqual(by_id["exp-2"]["gpu_requirement"], 2)

            runner_src = (bundle_dir / "run_experiments.py").read_text(encoding="utf-8")
            compile(runner_src, "run_experiments.py", "exec")
            self.assertIn('"exp-2"', runner_src)
            self.assertIn('"exp-3"', runner_src)
            self.assertNotIn('"exp-1"', runner_src)

            # 3) only_failed=False includes all manifest jobs in rebuilt runner
            res_all = repair_experiment_bundle(bundle_dir, fail_report_path, repair_fn=fake_repair, only_failed=False)
            self.assertEqual(res_all["rebuilt_job_count"], 3)
            runner_all_src = (bundle_dir / "run_experiments.py").read_text(encoding="utf-8")
            self.assertIn('"exp-1"', runner_all_src)
            self.assertIn('"exp-2"', runner_all_src)
            self.assertIn('"exp-3"', runner_all_src)

    def test_repair_experiment_bundle_target_experiment_ids(self):
        report = _sample_report(with_code=False)
        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"

            def fake_gen(rep, exp_id, *, out_path, **kwargs):
                Path(out_path).write_text(f"print('{exp_id}_orig')\n", encoding="utf-8")
                return {"script_path": str(out_path), "gpu_requirement": 1, "assumptions": [], "upstream_risks": []}

            build_paper_experiment_bundle(
                report,
                experiment_ids=["exp-1", "exp-2", "exp-3"],
                out_dir=bundle_dir,
                generate_fn=fake_gen,
            )

            fail_report_path = Path(tmp) / "fail_report.json"
            fail_report_path.write_text(json.dumps({
                "jobs": [
                    {"experiment_id": "exp-1", "status": "ok"},
                    {"experiment_id": "exp-2", "status": "error", "error": "err2"},
                    {"experiment_id": "exp-3", "status": "oom", "error": "err3"},
                ]
            }), encoding="utf-8")

            repaired_calls = []

            def fake_repair(script_path, error_log, **kwargs):
                repaired_calls.append(Path(script_path).name)
                Path(script_path).write_text("print('repaired_target')\n", encoding="utf-8")
                return {"script_path": str(script_path), "gpu_requirement": 1, "assumptions": [], "upstream_risks": []}

            # Targeting only exp-2 leaves exp-3 untouched and skips ok exp-1
            res = repair_experiment_bundle(
                bundle_dir,
                fail_report_path,
                repair_fn=fake_repair,
                only_failed=True,
                target_experiment_ids=["exp-2"],
            )
            self.assertEqual(res["repaired_experiment_ids"], ["exp-2"])
            self.assertEqual(res["skipped_ok_experiment_ids"], ["exp-1"])
            self.assertEqual(res["rebuilt_job_count"], 1)
            self.assertEqual(repaired_calls, ["2_exp-2.py"])
            self.assertEqual((bundle_dir / "scripts" / "3_exp-3.py").read_text(encoding="utf-8"), "print('exp-3_orig')\n")
            runner_src = (bundle_dir / "run_experiments.py").read_text(encoding="utf-8")
            self.assertIn('"exp-2"', runner_src)
            self.assertNotIn('"exp-3"', runner_src)

            # Targeting an ok job repairs nothing
            spy_repair = MagicMock()
            res_ok_only = repair_experiment_bundle(
                bundle_dir,
                fail_report_path,
                repair_fn=spy_repair,
                target_experiment_ids=["exp-1"],
            )
            spy_repair.assert_not_called()
            self.assertEqual(res_ok_only["repaired_experiment_ids"], [])
            self.assertEqual(res_ok_only["rebuilt_job_count"], 0)

    def test_cli_repair_experiments_from_report(self):
        report = _sample_report(with_code=False)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "bundle"

            def fake_gen(rep, exp_id, *, out_path, **kwargs):
                Path(out_path).write_text("print('init')\n", encoding="utf-8")
                return {"script_path": str(out_path), "gpu_requirement": 1, "assumptions": [], "upstream_risks": []}

            build_paper_experiment_bundle(
                report,
                experiment_ids=["exp-1", "exp-3"],
                out_dir=bundle_dir,
                generate_fn=fake_gen,
            )
            exec_report_path = tmp_path / "experiments_report.json"
            exec_report_path.write_text(json.dumps({
                "jobs": [
                    {"experiment_id": "exp-1", "status": "ok"},
                    {"experiment_id": "exp-3", "status": "error", "error": "ModuleNotFoundError: bitsandbytes"},
                ]
            }), encoding="utf-8")

            fixed_script = (
                "import argparse, json\n"
                "from pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--output-dir', type=Path, required=True)\n"
                "a = p.parse_args()\n"
                "a.output_dir.mkdir(parents=True, exist_ok=True)\n"
                "(a.output_dir / 'experiment_result.json').write_text(json.dumps({'status': 'ok', 'metrics': {'acc': 1.0}}))\n"
            )
            mock_model = self._mock_model(GeneratedExperimentScript(
                script=fixed_script,
                gpu_requirement=1,
                assumptions=[],
                upstream_risks=[],
            ))

            # export_only mode
            buf_export = io.StringIO()
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=mock_model) as mock_loader, \
                 patch.object(sys, "argv", [
                     "main.py",
                     "--repair-experiments", str(bundle_dir),
                     "--from-report", str(exec_report_path),
                     "--model", "gpt-4.1",
                 ]), \
                 redirect_stdout(buf_export):
                main()
            mock_loader.assert_called_once_with("gpt-4.1", 120.0)
            out_export = json.loads(buf_export.getvalue())
            self.assertEqual(out_export["repair"]["repaired_experiment_ids"], ["exp-3"])
            self.assertEqual(out_export["repair"]["rebuilt_job_count"], 1)
            self.assertNotIn("run", out_export)

            # local mode runs rebuilt runner and includes "run"
            buf_local = io.StringIO()
            with patch("nodes.experiment_runner_node._load_gemini_model", return_value=mock_model), \
                 patch.dict(os.environ, {"EXPERIMENT_RUNNER_FORCE_GPU_COUNT": "1"}), \
                 patch.object(sys, "argv", [
                     "main.py",
                     "--repair-experiments", str(bundle_dir),
                     "--from-report", str(exec_report_path),
                     "--probe-backend", "local",
                     "--repair-all-in-runner",
                 ]), \
                 redirect_stdout(buf_local):
                main()
            out_local = json.loads(buf_local.getvalue())
            self.assertEqual(out_local["repair"]["rebuilt_job_count"], 2)
            self.assertEqual(out_local["run"]["backend"], "local")
            self.assertEqual(out_local["run"]["status"], "ok")
            self.assertEqual(len(out_local["run"]["jobs"]), 2)
            self.assertTrue(all(j["status"] == "ok" for j in out_local["run"]["jobs"]))


if __name__ == "__main__":
    unittest.main()
