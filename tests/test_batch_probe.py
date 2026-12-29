import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from nodes.batch_probe_node import (
    check_probe_codegen_batch,
    import_probe_codegen_batch,
    list_probe_codegen_batches,
    submit_probe_codegen_batch,
)
from nodes.probe_codegen_node import GeneratedProbeScript


def _sample_probe_script_json() -> str:
    return GeneratedProbeScript(
        script="import json\nprint('ok')\n",
        assumptions=["Synthetic probe"],
        upstream_risks=[],
    ).model_dump_json()


def _sample_report() -> dict:
    return {
        "paper_id": "W1",
        "paper_title": "Test Paper",
        "hardware_options": [{"device": "NVIDIA T4", "count": 2, "vram_gb_per_device": 16.0}],
        "experiments": [
            {
                "id": "experiment-1",
                "experiment": "Main Exp",
                "claim": "Improves accuracy",
                "importance": "main",
                "required_runs": ["baseline", "ours"],
                "artifacts": [
                    {
                        "kind": "code",
                        "location": "https://github.com/org/repo",
                        "access_verified": True,
                        "access_status": "200",
                    }
                ],
                "hardware_fit": [{"hardware": "NVIDIA T4", "status": "likely_fits", "bottleneck": ""}],
                "estimated_runtime": [{"hardware": "NVIDIA T4", "hours": 1.0, "confidence": "estimated", "basis": ""}],
                "reproduction_scope": {"original_setup": "1 GPU", "reduced_setup": None, "claim_retained": None},
                "evidence": [],
                "missing_information": [],
            }
        ],
        "contributions": [
            {
                "id": "contribution-1",
                "claim": "Improves accuracy",
                "sources": ["#/texts/1"],
                "experiment_ids": ["experiment-1"],
                "evidence": [{"kind": "table", "source": "Table 1", "scope": "Main", "experiment_ids": ["experiment-1"]}],
                "proposals": [],
            }
        ],
    }


class _FakeOpenAIClient:
    def __init__(self, output_text: str):
        self._output_text = output_text
        self.uploaded_bytes = b""
        self.files = SimpleNamespace(create=self._upload_file, content=self._file_content)
        self.batches = SimpleNamespace(create=self._create_batch, retrieve=self._retrieve_batch)

    def _upload_file(self, *, file, purpose):
        _, buf = file
        self.uploaded_bytes = buf.read()
        return SimpleNamespace(id="file_probe_in")

    def _create_batch(self, *, input_file_id, endpoint, completion_window, metadata):
        return SimpleNamespace(id="batch_probe_openai_1", status="validating", output_file_id=None)

    def _retrieve_batch(self, batch_id):
        return SimpleNamespace(
            id=batch_id,
            status="completed",
            output_file_id="file_probe_out",
            error_file_id=None,
            request_counts=SimpleNamespace(total=1, completed=1, failed=0),
        )

    def _file_content(self, file_id):
        return SimpleNamespace(text=self._output_text)


class _FakeGeminiClient:
    def __init__(self, response_text: str):
        self._response_text = response_text
        self.batches = SimpleNamespace(create=self._create_batch, get=self._get_batch)

    def _create_batch(self, *, model, src, config):
        return SimpleNamespace(name="batches/probe_gem_1", state="JOB_STATE_PENDING")

    def _get_batch(self, *, name):
        return SimpleNamespace(
            name=name,
            state="JOB_STATE_SUCCEEDED",
            error=None,
            dest=SimpleNamespace(
                inlined_responses=[
                    SimpleNamespace(error=None, response=SimpleNamespace(text=self._response_text))
                ]
            ),
        )


class TestBatchProbe(unittest.TestCase):
    def test_openai_probe_batch_submit_check_and_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_file = root / "01-W1.json"
            report_file.write_text(json.dumps(_sample_report()), encoding="utf-8")
            out_dir = root / "out"
            out_line = json.dumps({
                "custom_id": "probe_0_01-W1.py",
                "response": {"body": {"choices": [{"message": {"content": _sample_probe_script_json()}}]}},
                "error": None,
            })
            fake_client = _FakeOpenAIClient(out_line + "\n")

            with (
                patch("nodes.batch_probe_node._get_openai_client", return_value=fake_client),
                patch("nodes.batch_probe_node.fetch_github_repo_context", return_value={"repo": "org/repo"}),
            ):
                submitted = submit_probe_codegen_batch(
                    [report_file],
                    out_dir=out_dir,
                    state_dir=root,
                    model_name="gpt-4.1",
                )
                self.assertEqual(submitted["provider"], "openai")
                self.assertEqual(submitted["batch_id"], "batch_probe_openai_1")
                self.assertIn(b'"custom_id": "probe_0_01-W1.py"', fake_client.uploaded_bytes)

                checked = check_probe_codegen_batch(root, "batch_probe_openai_1")
                self.assertEqual(checked["status"], "completed")

                imported = import_probe_codegen_batch(root, "batch_probe_openai_1")
                self.assertEqual(len(imported["script_paths"]), 1)
                self.assertEqual(imported["failed_items"], [])
                self.assertTrue((out_dir / "scripts" / "probe_0_01-W1.py").is_file())
                self.assertEqual(len(list_probe_codegen_batches(root)), 1)

    def test_gemini_probe_batch_api_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "demo-run"
            analysis_dir = run_dir / "analysis"
            analysis_dir.mkdir(parents=True)
            (run_dir / "manifest.json").write_text("[]", encoding="utf-8")
            report_file = analysis_dir / "01-W1.json"
            report_file.write_text(json.dumps(_sample_report()), encoding="utf-8")
            fake_client = _FakeGeminiClient(_sample_probe_script_json())

            with (
                patch.object(main, "PDF_RUNS_DIR", root),
                patch.object(main, "_resolve_workspace_path", side_effect=lambda raw: (root / raw).resolve()),
                patch("nodes.batch_probe_node._get_gemini_client", return_value=fake_client),
                patch("nodes.batch_probe_node.fetch_github_repo_context", return_value=None),
                patch(
                    "nodes.workload_probe_node.run_batch_probe",
                    return_value={"backend": "kaggle", "status": "submitted", "source": "u/probe-slug", "url": "https://kaggle.com/code/u/probe-slug"},
                ),
            ):
                client = TestClient(main.app)
                r1 = client.post(
                    "/probes/run-auto-batch",
                    json={
                        "run_id": "demo-run",
                        "report_paths": ["demo-run/analysis/01-W1.json"],
                        "out_dir": "out_probes",
                        "model": "gemini-4-helium",
                        "backend": "kaggle",
                    },
                )
                self.assertEqual(r1.status_code, 200)
                batch_id = r1.json()["batch"]["batch_id"]
                self.assertEqual(batch_id, "batches/probe_gem_1")

                r2 = client.get("/probes/batches", params={"run_id": "demo-run"})
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(len(r2.json()["batches"]), 1)

                r3 = client.get(f"/probes/batches/{batch_id}", params={"run_id": "demo-run"})
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(r3.json()["batch"]["status"], "completed")

                r4 = client.post(
                    f"/probes/batches/{batch_id}/import",
                    json={"run_id": "demo-run", "backend": "kaggle", "run_after_import": True},
                )
                self.assertEqual(r4.status_code, 200)
                self.assertEqual(len(r4.json()["generated"]), 1)
                self.assertEqual(r4.json()["probe_run"]["source"], "u/probe-slug")

    def test_probe_repair_batch_and_experiment_build_repair_batch(self):
        from nodes.batch_experiment_node import (
            check_experiment_batch,
            import_experiment_batch,
            submit_experiment_build_batch,
            submit_experiment_repair_batch,
        )
        from nodes.batch_probe_node import submit_probe_repair_batch
        from nodes.experiment_runner_node import GeneratedExperimentScript

        exp_json = GeneratedExperimentScript(
            script="import json\nprint('exp ok')\n",
            gpu_requirement=1,
            assumptions=[],
            upstream_risks=[],
        ).model_dump_json()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) Probe repair batch
            scripts_dir = root / "probe_out" / "scripts"
            scripts_dir.mkdir(parents=True)
            bad_probe = scripts_dir / "probe_0_p1.py"
            bad_probe.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
            fake_gem_probe = _FakeGeminiClient(_sample_probe_script_json())
            with patch("nodes.batch_probe_node._get_gemini_client", return_value=fake_gem_probe):
                rep_batch = submit_probe_repair_batch(
                    [{"job_id": "j0", "script": "probe_0_p1.py", "script_path": str(bad_probe), "error": "RuntimeError: boom"}],
                    out_dir=root / "probe_out",
                    state_dir=root,
                    model_name="gemini-4-helium",
                )
                self.assertEqual(rep_batch["kind"], "probe_repair")
                imp_probe = import_probe_codegen_batch(root, rep_batch["batch_id"])
                self.assertEqual(len(imp_probe["script_paths"]), 1)
                self.assertIn("print('ok')", bad_probe.read_text(encoding="utf-8"))

            # 2) Experiment build batch + repair batch
            bundle_dir = root / "exp_bundle"
            fake_gem_exp = _FakeGeminiClient(exp_json)
            with (
                patch("nodes.batch_experiment_node._get_gemini_client", return_value=fake_gem_exp),
                patch("nodes.batch_experiment_node.fetch_github_repo_context", return_value=None),
            ):
                b1 = submit_experiment_build_batch(
                    _sample_report(),
                    experiment_ids=["experiment-1"],
                    out_dir=bundle_dir,
                    model_name="gemini-4-helium",
                )
                self.assertEqual(b1["kind"], "experiment_build")
                c1 = check_experiment_batch(bundle_dir, b1["batch_id"])
                self.assertEqual(c1["status"], "completed")
                i1 = import_experiment_batch(bundle_dir, b1["batch_id"])
                self.assertEqual(len(i1["jobs"]), 1)
                self.assertTrue((bundle_dir / "run_experiments.py").is_file())
                self.assertTrue((bundle_dir / "bundle_manifest.json").is_file())

                # Simulate failed experiments_report.json and submit repair batch
                exp_report = bundle_dir / "experiments_report.json"
                exp_report.write_text(
                    json.dumps({"jobs": [{"experiment_id": "experiment-1", "status": "error", "error": "OOM"}]}),
                    encoding="utf-8",
                )
                b2 = submit_experiment_repair_batch(
                    bundle_dir,
                    exp_report,
                    experiment_ids=["experiment-1"],
                    model_name="gemini-4-helium",
                )
                self.assertEqual(b2["kind"], "experiment_repair")
                i2 = import_experiment_batch(bundle_dir, b2["batch_id"])
                self.assertEqual(len(i2["jobs"]), 1)


if __name__ == "__main__":
    unittest.main()
