"""Unit tests for the FastAPI endpoints in main.py."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from nodes.analysis_node import GeminiUnavailableError
from tools.kaggle_mcp import KaggleMCPError


def _sample_report(paper_id: str = "https://openalex.org/W1", title: str = "Sample Paper") -> dict:
    return {
        "paper_id": paper_id,
        "title": title,
        "pdf_url": "https://example.com/paper.pdf",
        "contributions": [
            {
                "id": "C1",
                "claim": "Improves throughput.",
                "sources": ["Section 1"],
                "evidence": [
                    {
                        "claim": "Main benchmark",
                        "experiment_ids": ["E1"],
                        "sources": ["Table 1"],
                    }
                ],
                "proposals": [],
            }
        ],
        "experiments": [
            {
                "id": "E1",
                "experiment": "Main Benchmark",
                "importance": "main",
                "required_runs": ["baseline", "ours"],
                "reproduction_scope": "core",
                "hardware_fit": [{"hardware": "NVIDIA T4", "status": "fits", "bottleneck": "None"}],
                "artifacts": [{"kind": "code", "location": "https://github.com/org/repo", "access_verified": True}],
                "missing_information": [],
            }
        ],
    }


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def _workspace_tempdir(self) -> Path:
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        return Path(tmp.name)

    def test_cors_headers(self):
        resp = self.client.get("/papers/topics", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "*")

    def test_list_paper_runs_empty_and_sorted_with_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp) / "runs"
            with patch.object(main, "PDF_RUNS_DIR", runs_root):
                resp = self.client.get("/papers/runs")
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json(), {"runs": []})

                older = runs_root / "run-old"
                older.mkdir(parents=True)
                old_manifest = older / "manifest.json"
                old_manifest.write_text(json.dumps([{"id": "W1", "status": "parsed"}]), encoding="utf-8")
                (older / "analysis-helium").mkdir()
                (older / "analysis-helium" / "p1.json").write_text("{}", encoding="utf-8")
                os.utime(old_manifest, (1000, 1000))

                newer = runs_root / "run-new"
                newer.mkdir(parents=True)
                new_manifest = newer / "manifest.json"
                new_manifest.write_text(
                    json.dumps([{"id": "W1", "status": "parsed"}, {"id": "W2", "status": "failed"}]),
                    encoding="utf-8",
                )
                (newer / "analysis").mkdir()
                (newer / "analysis" / "p1.json").write_text("{}", encoding="utf-8")
                (newer / "analysis" / "reproduction-plans.json").write_text("{}", encoding="utf-8")
                os.utime(new_manifest, (2000, 2000))

                resp = self.client.get("/papers/runs")
                self.assertEqual(resp.status_code, 200)
                runs = resp.json()["runs"]
                self.assertEqual([r["run_id"] for r in runs], ["run-new", "run-old"])
                self.assertEqual(runs[0]["paper_count"], 2)
                self.assertEqual(runs[0]["parsed_count"], 1)
                self.assertEqual(runs[0]["analysis_count"], 1)
                self.assertTrue(runs[0]["analysis_files"][0].endswith("p1.json"))
                self.assertIn("analysis-helium", runs[1]["analysis_dir"])

    def test_create_paper_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = runs_root / "web-run-123"
            run_dir.mkdir()
            manifest_path = run_dir / "manifest.json"
            entries = [{"id": "W1", "title": "Paper 1", "status": "parsed"}]
            manifest_path.write_text(json.dumps(entries), encoding="utf-8")

            with patch.object(main, "PDF_RUNS_DIR", runs_root), \
                 patch("nodes.pdf_parse_node.parse_paper_pdfs", return_value=manifest_path) as m_parse:
                resp = self.client.post("/papers/runs", json={"papers": [{"id": "W1", "title": "Paper 1"}]})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["run_id"], "web-run-123")
            self.assertEqual(body["papers"], entries)
            m_parse.assert_called_once()

    def test_analyze_paper_run_and_gemini_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = runs_root / "run-1"
            run_dir.mkdir()
            manifest_path = run_dir / "manifest.json"
            manifest_path.write_text("[]", encoding="utf-8")
            out_file = run_dir / "analysis" / "p1.json"

            with patch.object(main, "PDF_RUNS_DIR", runs_root):
                with patch("nodes.analysis_node.analyze_manifest", return_value=[out_file]) as m_analyze:
                    resp = self.client.post("/papers/runs/run-1/analyze", json={"resume": False, "model": "gpt-4.1"})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["run_id"], "run-1")
                self.assertEqual(len(resp.json()["analyses"]), 1)
                m_analyze.assert_called_once_with(manifest_path.resolve(), resume=False, model_name="gpt-4.1")

                with patch("nodes.analysis_node.analyze_manifest", side_effect=GeminiUnavailableError("busy")):
                    resp_err = self.client.post("/papers/runs/run-1/analyze", json={})
                self.assertEqual(resp_err.status_code, 503)

    def test_plan_paper_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_root = Path(tmp)
            run_dir = runs_root / "run-plan"
            analysis_dir = run_dir / "analysis"
            analysis_dir.mkdir(parents=True)
            (run_dir / "manifest.json").write_text("[]", encoding="utf-8")
            (analysis_dir / "paper1.json").write_text(json.dumps(_sample_report()), encoding="utf-8")
            (analysis_dir / "reproduction-plans.json").write_text(json.dumps({"ranked_papers": []}), encoding="utf-8")
            (analysis_dir / "not-a-report.json").write_text(json.dumps({"foo": "bar"}), encoding="utf-8")

            with patch.object(main, "PDF_RUNS_DIR", runs_root):
                resp = self.client.get("/papers/runs/run-plan/plan")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["run_id"], "run-plan")
            self.assertIn("https://openalex.org/W1", body["report_paths"])
            self.assertEqual(len(body["ranked_papers"]), 1)
            self.assertEqual(len(body["plans"]), 1)

    def test_get_report_and_path_traversal_rejection(self):
        ws_tmp = self._workspace_tempdir()
        report_file = ws_tmp / "report.json"
        report_file.write_text(json.dumps({"ok": True}), encoding="utf-8")
        rel_path = str(report_file.relative_to(Path.cwd().resolve()))

        resp = self.client.get("/reports", params={"path": rel_path})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"ok": True})

        resp_traversal = self.client.get("/reports", params={"path": "../etc/passwd"})
        self.assertEqual(resp_traversal.status_code, 400)

        resp_abs_outside = self.client.get("/reports", params={"path": "/etc/passwd"})
        self.assertEqual(resp_abs_outside.status_code, 400)

        resp_missing = self.client.get("/reports", params={"path": f"{ws_tmp.name}/missing.json"})
        self.assertEqual(resp_missing.status_code, 404)

    def test_generate_and_batch_probes(self):
        ws_tmp = self._workspace_tempdir()
        report_file = ws_tmp / "r1.json"
        report_file.write_text(json.dumps(_sample_report()), encoding="utf-8")
        rel_report = str(report_file.relative_to(Path.cwd().resolve()))
        rel_out = str((ws_tmp / "probe_out").relative_to(Path.cwd().resolve()))
        generated_script = ws_tmp / "probe_out" / "probe_r1.py"

        with patch("nodes.probe_codegen_node.generate_probe_script", return_value={
            "script_path": str(generated_script),
            "paper_id": "https://openalex.org/W1",
            "experiment_id": "E1",
            "code_url": "https://github.com/org/repo",
            "assumptions": [],
            "upstream_risks": [],
        }) as m_gen:
            resp = self.client.post("/probes/generate", json={"report_path": rel_report, "out_dir": rel_out})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["experiment_id"], "E1")
        m_gen.assert_called_once()

        generated_script.parent.mkdir(parents=True, exist_ok=True)
        generated_script.write_text("print('hi')\n", encoding="utf-8")
        rel_script = str(generated_script.relative_to(Path.cwd().resolve()))

        with patch("nodes.workload_probe_node.run_batch_probe", return_value={
            "backend": "export_only", "batch": True, "status": "exported", "results": [],
        }) as m_batch:
            resp_b = self.client.post("/probes/batch", json={"script_paths": [rel_script], "out_dir": rel_out})
        self.assertEqual(resp_b.status_code, 200)
        self.assertEqual(resp_b.json()["status"], "exported")
        m_batch.assert_called_once()

    def test_import_probe(self):
        ws_tmp = self._workspace_tempdir()
        report_file = ws_tmp / "r1.json"
        report_file.write_text(json.dumps(_sample_report()), encoding="utf-8")
        probe_file = ws_tmp / "probe.json"
        probe_file.write_text(json.dumps({
            "backend": "local",
            "paper_id": "https://openalex.org/W1",
            "experiment_id": "E1",
            "status": "fits",
            "target_hardware": {"device": "NVIDIA T4", "count": 2, "vram_gb_per_device": 16.0},
            "peak_vram_mb_per_gpu": 2048.0,
        }), encoding="utf-8")

        resp = self.client.post("/probes/import", json={
            "probe_path": str(probe_file.relative_to(Path.cwd().resolve())),
            "report_path": str(report_file.relative_to(Path.cwd().resolve())),
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["probe_status"], "fits")
        updated = json.loads(report_file.read_text(encoding="utf-8"))
        self.assertIn("Measured pilot", updated["experiments"][0]["hardware_fit"][0]["bottleneck"])

    def test_get_kaggle_session(self):
        long_log = "\n".join(f"line-{i}" for i in range(60))
        with patch("tools.kaggle_mcp.session_status", return_value={"status": "RUNNING"}), \
             patch("tools.kaggle_mcp.session_output", return_value={"files": [{"file_name": "out.json"}], "log": long_log}):
            resp = self.client.get("/kaggle/sessions/u1/slug1")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], {"status": "RUNNING"})
        self.assertEqual(len(body["files"]), 1)
        tail_lines = body["log_tail"].splitlines()
        self.assertEqual(len(tail_lines), 40)
        self.assertEqual(tail_lines[0], "line-20")

        with patch("tools.kaggle_mcp.session_status", side_effect=KaggleMCPError("mcp down")):
            resp_err = self.client.get("/kaggle/sessions/u1/slug1")
        self.assertEqual(resp_err.status_code, 502)

    def test_list_build_and_repair_experiments(self):
        ws_tmp = self._workspace_tempdir()
        report_file = ws_tmp / "r1.json"
        report_file.write_text(json.dumps(_sample_report()), encoding="utf-8")
        rel_report = str(report_file.relative_to(Path.cwd().resolve()))
        rel_bundle = str((ws_tmp / "bundle").relative_to(Path.cwd().resolve()))

        resp_list = self.client.get("/experiments/list", params={"report_path": rel_report})
        self.assertEqual(resp_list.status_code, 200)
        self.assertEqual(resp_list.json()["experiments"][0]["experiment_id"], "E1")

        manifest = {"runner_script": str(ws_tmp / "bundle" / "run_experiments.py"), "jobs": []}
        with patch("nodes.experiment_runner_node.build_paper_experiment_bundle", return_value=manifest):
            resp_exp = self.client.post("/experiments/build", json={
                "report_path": rel_report,
                "out_dir": rel_bundle,
                "backend": "export_only",
            })
        self.assertEqual(resp_exp.status_code, 200)
        self.assertEqual(resp_exp.json(), {"manifest": manifest})

        with patch("nodes.experiment_runner_node.build_paper_experiment_bundle", return_value=manifest), \
             patch("nodes.experiment_runner_node.run_experiment_bundle", return_value={"status": "ok"}) as m_run:
            resp_local = self.client.post("/experiments/build", json={
                "report_path": rel_report,
                "out_dir": rel_bundle,
                "backend": "local",
            })
        self.assertEqual(resp_local.status_code, 200)
        self.assertEqual(resp_local.json(), {"manifest": manifest, "run": {"status": "ok"}})
        m_run.assert_called_once()

        bundle_dir = ws_tmp / "bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        exp_report = ws_tmp / "exp_report.json"
        exp_report.write_text("{}", encoding="utf-8")
        rel_exp_report = str(exp_report.relative_to(Path.cwd().resolve()))

        repair_ok = {"runner_script": str(bundle_dir / "run_experiments.py"), "repaired_experiment_ids": ["E1"]}
        with patch("nodes.experiment_runner_node.repair_experiment_bundle", return_value=repair_ok), \
             patch("nodes.experiment_runner_node.run_experiment_bundle", return_value={"status": "ok"}):
            resp_rep = self.client.post("/experiments/repair", json={
                "bundle_dir": rel_bundle,
                "report_path": rel_exp_report,
                "backend": "local",
            })
        self.assertEqual(resp_rep.status_code, 200)
        self.assertEqual(resp_rep.json(), {"repair": repair_ok, "run": {"status": "ok"}})

        repair_none = {"runner_script": str(bundle_dir / "run_experiments.py"), "repaired_experiment_ids": []}
        with patch("nodes.experiment_runner_node.repair_experiment_bundle", return_value=repair_none), \
             patch("nodes.experiment_runner_node.run_experiment_bundle") as m_run2:
            resp_rep_none = self.client.post("/experiments/repair", json={
                "bundle_dir": rel_bundle,
                "report_path": rel_exp_report,
                "backend": "local",
            })
        self.assertEqual(resp_rep_none.status_code, 200)
        self.assertEqual(resp_rep_none.json(), {"repair": repair_none})
        m_run2.assert_not_called()

        # Repair with explicit experiment_ids forwards target_experiment_ids
        with patch("nodes.experiment_runner_node.repair_experiment_bundle", return_value=repair_ok) as m_rep_ids:
            resp_rep_ids = self.client.post("/experiments/repair", json={
                "bundle_dir": rel_bundle,
                "report_path": rel_exp_report,
                "backend": "export_only",
                "experiment_ids": ["E1"],
            })
        self.assertEqual(resp_rep_ids.status_code, 200)
        self.assertEqual(m_rep_ids.call_args.kwargs["target_experiment_ids"], ["E1"])

    def test_run_probes_auto(self):
        ws_tmp = self._workspace_tempdir()
        r1 = ws_tmp / "r1.json"
        r2 = ws_tmp / "r2.json"
        r1.write_text(json.dumps(_sample_report()), encoding="utf-8")
        r2.write_text(json.dumps(_sample_report()), encoding="utf-8")
        rel_r1 = str(r1.relative_to(Path.cwd().resolve()))
        rel_r2 = str(r2.relative_to(Path.cwd().resolve()))
        rel_out = str((ws_tmp / "auto_out").relative_to(Path.cwd().resolve()))
        script1 = ws_tmp / "auto_out" / "scripts" / "probe_0_r1.py"

        def fake_gen(report, *, out_path, **kwargs):
            if "r2" in Path(out_path).name:
                raise ValueError("No GitHub code artifact")
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text("print('probe')\n", encoding="utf-8")
            return {
                "script_path": str(out_path),
                "paper_id": "https://openalex.org/W1",
                "experiment_id": "E1",
                "code_url": "https://github.com/org/repo",
            }

        with patch("nodes.probe_codegen_node.generate_probe_script", side_effect=fake_gen), \
             patch("nodes.workload_probe_node.run_batch_probe", return_value={
                 "backend": "kaggle", "status": "completed", "results": [],
             }) as m_batch:
            resp = self.client.post("/probes/run-auto", json={
                "report_paths": [rel_r1, rel_r2],
                "out_dir": rel_out,
                "kaggle_token": "tok-123",
            })
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(len(body["generated"]), 1)
        self.assertEqual(body["generated"][0]["script_path"], str(script1.relative_to(Path.cwd().resolve())))
        self.assertEqual(body["skipped"], [{"report_path": rel_r2, "reason": "No GitHub code artifact"}])
        self.assertEqual(body["batch"]["status"], "completed")
        m_batch.assert_called_once()
        self.assertEqual(m_batch.call_args.kwargs["token"], "tok-123")

        # Zero generated scripts -> 422
        with patch("nodes.probe_codegen_node.generate_probe_script", side_effect=ValueError("No GitHub code")):
            resp_422 = self.client.post("/probes/run-auto", json={
                "report_paths": [rel_r2],
                "out_dir": rel_out,
            })
        self.assertEqual(resp_422.status_code, 422)

    def test_get_experiment_bundle_status(self):
        import os
        ws_tmp = self._workspace_tempdir()
        bundle_dir = ws_tmp / "bundle"
        rel_bundle = str(bundle_dir.relative_to(Path.cwd().resolve()))

        # Missing bundle/report -> exists: False
        resp_missing = self.client.get("/experiments/bundle-status", params={"bundle_dir": rel_bundle})
        self.assertEqual(resp_missing.status_code, 200)
        self.assertEqual(resp_missing.json(), {
            "bundle_dir": rel_bundle,
            "report_path": None,
            "exists": False,
            "jobs": [],
            "failed_jobs": [],
            "available_reports": [],
        })

        # Fallback to newest kaggle_output*/experiments_report.json
        old_dir = bundle_dir / "kaggle_output_1"
        new_dir = bundle_dir / "kaggle_output_2"
        old_dir.mkdir(parents=True)
        new_dir.mkdir(parents=True)
        old_report = old_dir / "experiments_report.json"
        new_report = new_dir / "experiments_report.json"
        old_report.write_text(json.dumps({"total_elapsed_sec": 1.0, "jobs": []}), encoding="utf-8")
        new_report.write_text(json.dumps({
            "total_elapsed_sec": 12.5,
            "jobs": [
                {"experiment_id": "E1", "status": "ok"},
                {"experiment_id": "E2", "status": "error", "error": "boom"},
            ],
        }), encoding="utf-8")
        os.utime(old_report, (1000, 1000))
        os.utime(new_report, (2000, 2000))

        resp_kag = self.client.get("/experiments/bundle-status", params={"bundle_dir": rel_bundle})
        self.assertEqual(resp_kag.status_code, 200)
        body_kag = resp_kag.json()
        self.assertTrue(body_kag["exists"])
        self.assertEqual(body_kag["report_path"], str(new_report.relative_to(Path.cwd().resolve())))
        self.assertEqual(body_kag["total_elapsed_sec"], 12.5)
        self.assertEqual(len(body_kag["jobs"]), 2)
        self.assertEqual([j["experiment_id"] for j in body_kag["failed_jobs"]], ["E2"])

        # Direct experiments_report.json takes precedence
        direct_report = bundle_dir / "experiments_report.json"
        direct_report.write_text(json.dumps({
            "total_elapsed_sec": 3.0,
            "jobs": [{"experiment_id": "E1", "status": "ok"}],
        }), encoding="utf-8")
        resp_direct = self.client.get("/experiments/bundle-status", params={"bundle_dir": rel_bundle})
        self.assertEqual(resp_direct.status_code, 200)
        body_direct = resp_direct.json()
        self.assertTrue(body_direct["exists"])
        self.assertEqual(body_direct["report_path"], str(direct_report.relative_to(Path.cwd().resolve())))
        self.assertEqual(body_direct["failed_jobs"], [])

    def test_run_probes_auto_saves_kaggle_session_and_lists_it(self):
        ws_tmp = self._workspace_tempdir()
        runs_root = ws_tmp / "runs"
        run_dir = runs_root / "run-1"
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text("[]", encoding="utf-8")
        r1 = analysis_dir / "W1.json"
        r1.write_text(json.dumps(_sample_report()), encoding="utf-8")
        rel_r1 = str(r1.relative_to(Path.cwd().resolve()))
        rel_out = str((ws_tmp / "auto_out").relative_to(Path.cwd().resolve()))

        def fake_gen(report, *, out_path, **kwargs):
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_text("print('probe')\n", encoding="utf-8")
            return {
                "script_path": str(out_path),
                "paper_id": "https://openalex.org/W1",
                "experiment_id": "E1",
                "code_url": "https://github.com/org/repo",
            }

        with patch.object(main, "PDF_RUNS_DIR", runs_root), \
             patch("nodes.probe_codegen_node.generate_probe_script", side_effect=fake_gen), \
             patch("nodes.workload_probe_node.run_batch_probe", return_value={
                 "backend": "kaggle",
                 "batch": True,
                 "status": "submitted",
                 "source": "u1/batch-slug",
                 "user": "u1",
                 "slug": "batch-slug",
                 "url": "https://www.kaggle.com/code/u1/batch-slug",
                 "results": [],
             }) as m_batch:
            resp = self.client.post("/probes/run-auto", json={
                "report_paths": [rel_r1],
                "out_dir": rel_out,
                "run_id": "run-1",
            })
            self.assertEqual(resp.status_code, 200)
            self.assertIs(m_batch.call_args.kwargs["wait"], False)

            resp_list = self.client.get("/papers/runs/run-1/kaggle-sessions")
            self.assertEqual(resp_list.status_code, 200)
            sessions = resp_list.json()["sessions"]
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]["ref"], "u1/batch-slug")
            self.assertEqual(sessions[0]["kind"], "probe_batch")
            self.assertFalse(sessions[0]["imported"])

    def test_import_kaggle_session_and_409_when_not_ready(self):
        ws_tmp = self._workspace_tempdir()
        runs_root = ws_tmp / "runs"
        run_dir = runs_root / "run-2"
        analysis_dir = run_dir / "analysis"
        analysis_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text("[]", encoding="utf-8")
        r1 = analysis_dir / "W1.json"
        r1.write_text(json.dumps(_sample_report()), encoding="utf-8")
        (run_dir / "kaggle_sessions.json").write_text(json.dumps([{
            "ref": "u1/batch-slug",
            "user": "u1",
            "slug": "batch-slug",
            "url": None,
            "kind": "probe_batch",
            "report_paths": [str(r1.relative_to(Path.cwd().resolve()))],
            "created_at": "2026-12-28T00:00:00+00:00",
            "imported": False,
        }]), encoding="utf-8")

        batch_payload = {
            "jobs": [
                {
                    "job_id": "job_0_W1",
                    "script": "probe_0_W1.py",
                    "status": "ok",
                    "raw_report": {
                        "paper_id": "https://openalex.org/W1",
                        "experiment_id": "E1",
                        "target_hardware": {"device": "NVIDIA T4", "count": 2, "vram_gb_per_device": 16.0},
                        "arms": [
                            {
                                "peak_vram_reserved_mb_per_gpu": 2048.0,
                                "mean_sec_per_step": 0.5,
                                "estimated_10_epoch_minutes": 10.0,
                            }
                        ],
                    },
                }
            ]
        }

        def fake_download(url, dest):
            dest = Path(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(batch_payload), encoding="utf-8")
            return dest

        with patch.object(main, "PDF_RUNS_DIR", runs_root):
            with patch("tools.kaggle_mcp.session_status", return_value={"status": "RUNNING"}), \
                 patch("tools.kaggle_mcp.session_output", return_value={"files": [], "log": ""}):
                resp_409 = self.client.post("/kaggle/sessions/u1/batch-slug/import", json={"run_id": "run-2"})
            self.assertEqual(resp_409.status_code, 409)

            with patch("tools.kaggle_mcp.session_status", return_value={"status": "COMPLETE"}), \
                 patch("tools.kaggle_mcp.session_output", return_value={
                     "files": [{"file_name": "batch_probe_report.json", "url": "https://signed/batch_probe_report.json"}],
                     "log": "done",
                 }), \
                 patch("tools.kaggle_mcp.download", side_effect=fake_download):
                resp_ok = self.client.post("/kaggle/sessions/u1/batch-slug/import", json={"run_id": "run-2"})
            self.assertEqual(resp_ok.status_code, 200)
            body = resp_ok.json()
            self.assertEqual(body["imported_count"], 1)
            self.assertEqual(body["updated_reports"], [str(r1.relative_to(Path.cwd().resolve()))])
            self.assertEqual(len(body["results"]), 1)

        updated = json.loads(r1.read_text(encoding="utf-8"))
        self.assertIn("Measured pilot", updated["experiments"][0]["hardware_fit"][0]["bottleneck"])
        sessions_after = json.loads((run_dir / "kaggle_sessions.json").read_text(encoding="utf-8"))
        self.assertTrue(sessions_after[0]["imported"])
        self.assertTrue((run_dir / "kaggle_probe_imports" / "batch-slug" / "batch_probe_report.json").is_file())

    def test_get_failed_probes(self):
        ws_tmp = self._workspace_tempdir()
        runs_root = ws_tmp / "runs"
        run_dir = runs_root / "run-probe-1"
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text("[]", encoding="utf-8")

        out_dir = ws_tmp / "auto_batch"
        scripts_dir = out_dir / "scripts"
        scripts_dir.mkdir(parents=True)
        (scripts_dir / "probe_ok.py").write_text("print('ok')\n", encoding="utf-8")
        (scripts_dir / "probe_fail.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
        (scripts_dir / "probe_arm_fail.py").write_text("print('arm fail')\n", encoding="utf-8")

        rel_out = str(out_dir.relative_to(Path.cwd().resolve()))

        with patch.object(main, "PDF_RUNS_DIR", runs_root):
            resp_missing = self.client.get("/probes/failed", params={"run_id": "run-probe-1", "out_dir": rel_out})
            self.assertEqual(resp_missing.status_code, 200)
            self.assertEqual(resp_missing.json(), {
                "run_id": "run-probe-1",
                "report_path": None,
                "exists": False,
                "total_jobs": 0,
                "failed_jobs": [],
                "available_reports": [],
            })

            import_dir = run_dir / "kaggle_probe_imports" / "batch-slug"
            import_dir.mkdir(parents=True)
            report_path = import_dir / "batch_probe_report.json"
            report_path.write_text(json.dumps({
                "jobs": [
                    {
                        "job_id": "job_0_ok",
                        "script": "probe_ok.py",
                        "status": "ok",
                        "raw_report": {"arms": [{"status": "ok"}]},
                    },
                    {
                        "job_id": "job_1_fail",
                        "script": "probe_fail.py",
                        "status": "error",
                        "error": "ModuleNotFoundError: foo",
                        "stderr_tail": "Traceback line",
                        "raw_report": None,
                    },
                    {
                        "job_id": "job_2_arm_fail",
                        "script": "probe_arm_fail.py",
                        "status": "ok",
                        "raw_report": {"arms": [{"status": "error", "error": "CUDA OOM"}]},
                    },
                    {
                        "job_id": "job_3_missing",
                        "script": "probe_missing.py",
                        "status": "timeout",
                        "error": "Timed out",
                    },
                ]
            }), encoding="utf-8")

            resp = self.client.get("/probes/failed", params={"run_id": "run-probe-1", "out_dir": rel_out})
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertTrue(body["exists"])
            self.assertEqual(body["total_jobs"], 4)
            self.assertEqual(body["report_path"], str(report_path.relative_to(Path.cwd().resolve())))
            failed = body["failed_jobs"]
            self.assertEqual([j["script"] for j in failed], ["probe_fail.py", "probe_arm_fail.py", "probe_missing.py"])
            self.assertEqual(failed[0]["script_path"], str((scripts_dir / "probe_fail.py").relative_to(Path.cwd().resolve())))
            self.assertIn("ModuleNotFoundError: foo", failed[0]["error"])
            self.assertIn("Traceback line", failed[0]["error"])
            self.assertIn("CUDA OOM", failed[1]["error"])
            self.assertIsNone(failed[2]["script_path"])

    def test_repair_probes_selective_rebuilds_runner_and_repushes(self):
        ws_tmp = self._workspace_tempdir()
        runs_root = ws_tmp / "runs"
        run_dir = runs_root / "run-probe-2"
        run_dir.mkdir(parents=True)
        (run_dir / "manifest.json").write_text("[]", encoding="utf-8")
        (run_dir / "kaggle_sessions.json").write_text(json.dumps([{
            "ref": "u1/batch-slug",
            "user": "u1",
            "slug": "batch-slug",
            "url": "https://www.kaggle.com/code/u1/batch-slug",
            "kind": "probe_batch",
            "created_at": "2026-12-28T00:00:00+00:00",
            "imported": True,
        }]), encoding="utf-8")

        out_dir = ws_tmp / "auto_batch"
        scripts_dir = out_dir / "scripts"
        scripts_dir.mkdir(parents=True)
        (scripts_dir / "probe_ok.py").write_text("print('ok')\n", encoding="utf-8")
        (scripts_dir / "probe_fail_a.py").write_text("print('fail a')\n", encoding="utf-8")
        (scripts_dir / "probe_fail_b.py").write_text("print('fail b')\n", encoding="utf-8")
        rel_out = str(out_dir.relative_to(Path.cwd().resolve()))

        with patch.object(main, "PDF_RUNS_DIR", runs_root):
            resp_404 = self.client.post("/probes/repair", json={"run_id": "run-probe-2", "out_dir": rel_out})
            self.assertEqual(resp_404.status_code, 404)

            import_dir = run_dir / "kaggle_probe_imports" / "batch-slug"
            import_dir.mkdir(parents=True)
            (import_dir / "batch_probe_report.json").write_text(json.dumps({
                "jobs": [
                    {"job_id": "j0", "script": "probe_ok.py", "status": "ok", "raw_report": {"arms": [{"status": "ok"}]}},
                    {"job_id": "j1", "script": "probe_fail_a.py", "status": "error", "error": "err A"},
                    {"job_id": "j2", "script": "probe_fail_b.py", "status": "error", "error": "err B"},
                    {"job_id": "j3", "script": "probe_missing.py", "status": "error", "error": "err M"},
                ]
            }), encoding="utf-8")

            with patch("nodes.probe_codegen_node.repair_probe_script", return_value={"script_path": str(scripts_dir / "probe_fail_a.py")}) as m_repair, \
                 patch("tools.kaggle_mcp.save_notebook", return_value={"ref": "u1/batch-slug", "url": "https://www.kaggle.com/code/u1/batch-slug"}) as m_save:
                resp = self.client.post("/probes/repair", json={
                    "run_id": "run-probe-2",
                    "out_dir": rel_out,
                    "script_names": ["probe_fail_a.py", "probe_missing.py"],
                    "repush": True,
                })

            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["repaired_scripts"], [str((scripts_dir / "probe_fail_a.py").relative_to(Path.cwd().resolve()))])
            self.assertEqual(body["skipped"], [{"script": "probe_missing.py", "reason": "script file not found"}])
            self.assertEqual(body["runner_script"], str((out_dir / "run_batch_probe.py").relative_to(Path.cwd().resolve())))
            self.assertEqual(body["repush"]["source"], "u1/batch-slug")

            m_repair.assert_called_once_with(scripts_dir / "probe_fail_a.py", "err A", model_name=None)
            m_save.assert_called_once()
            self.assertEqual(m_save.call_args.args[0], "u1/batch-slug")
            self.assertEqual(m_save.call_args.args[1], "Run Batch Probe")

            runner_text = (out_dir / "run_batch_probe.py").read_text(encoding="utf-8")
            self.assertIn("probe_fail_a.py", runner_text)
            self.assertNotIn("probe_ok.py", runner_text)
            self.assertNotIn("probe_fail_b.py", runner_text)

            sessions_after = json.loads((run_dir / "kaggle_sessions.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sessions_after), 1)
            self.assertFalse(sessions_after[0]["imported"])

            # Verify no matching failed scripts returns empty without calling repair or save
            with patch("nodes.probe_codegen_node.repair_probe_script") as m_repair_none, \
                 patch("tools.kaggle_mcp.save_notebook") as m_save_none:
                resp_none = self.client.post("/probes/repair", json={
                    "run_id": "run-probe-2",
                    "out_dir": rel_out,
                    "script_names": ["probe_ok.py"],
                    "repush": True,
                })
            self.assertEqual(resp_none.status_code, 200)
            self.assertEqual(resp_none.json(), {"repaired_scripts": [], "skipped": [], "repush": None})
            m_repair_none.assert_not_called()
            m_save_none.assert_not_called()
