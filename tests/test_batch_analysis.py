import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import main
from nodes.analysis_node import PaperAnalysis
from nodes.batch_analysis_node import (
    check_analysis_batch,
    import_analysis_batch,
    list_analysis_batches,
    submit_analysis_batch,
)


def _sample_analysis_json() -> str:
    return PaperAnalysis(
        contributions=[],
        experiments=[],
        reproduction_proposals=[],
    ).model_dump_json()


def _fake_prepared() -> dict:
    return {
        "hardware_options": [],
        "hardware": [],
        "blocks": [],
        "context": "sample",
        "truncated": False,
        "human_payload": '{"paper_content": "sample"}',
    }


def _create_manifest(root: Path) -> Path:
    (root / "01-W1.json").write_text("{}", encoding="utf-8")
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps([{"id": "W1", "title": "Paper One", "status": "parsed", "json": "01-W1.json"}]),
        encoding="utf-8",
    )
    return manifest


class _FakeOpenAIClient:
    def __init__(self, output_text: str):
        self._output_text = output_text
        self.uploaded_bytes = b""
        self.files = SimpleNamespace(
            create=self._upload_file,
            content=self._file_content,
        )
        self.batches = SimpleNamespace(
            create=self._create_batch,
            retrieve=self._retrieve_batch,
        )

    def _upload_file(self, *, file, purpose):
        _, buf = file
        self.uploaded_bytes = buf.read()
        return SimpleNamespace(id="file_in_123")

    def _create_batch(self, *, input_file_id, endpoint, completion_window, metadata):
        return SimpleNamespace(id="batch_openai_1", status="validating", output_file_id=None)

    def _retrieve_batch(self, batch_id):
        return SimpleNamespace(
            id=batch_id,
            status="completed",
            output_file_id="file_out_456",
            error_file_id=None,
            request_counts=SimpleNamespace(total=1, completed=1, failed=0),
        )

    def _file_content(self, file_id):
        return SimpleNamespace(text=self._output_text)


class _FakeGeminiClient:
    def __init__(self, response_text: str):
        self._response_text = response_text
        self.created_src = None
        self.batches = SimpleNamespace(
            create=self._create_batch,
            get=self._get_batch,
        )

    def _create_batch(self, *, model, src, config):
        self.created_src = src
        return SimpleNamespace(name="batches/gem_999", state="JOB_STATE_PENDING")

    def _get_batch(self, *, name):
        return SimpleNamespace(
            name=name,
            state="JOB_STATE_SUCCEEDED",
            error=None,
            dest=SimpleNamespace(
                inlined_responses=[
                    SimpleNamespace(
                        error=None,
                        response=SimpleNamespace(text=self._response_text),
                    )
                ]
            ),
        )


class TestBatchAnalysis(unittest.TestCase):
    def test_openai_batch_submit_check_and_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _create_manifest(Path(tmp))
            out_line = json.dumps({
                "custom_id": "01-W1.json",
                "response": {
                    "body": {
                        "choices": [{"message": {"content": _sample_analysis_json()}}],
                    }
                },
                "error": None,
            })
            fake_client = _FakeOpenAIClient(out_line + "\n")

            with (
                patch("nodes.batch_analysis_node._get_openai_client", return_value=fake_client),
                patch("nodes.batch_analysis_node.prepare_paper_analysis_input", return_value=_fake_prepared()),
            ):
                submitted = submit_analysis_batch(manifest, model_name="gpt-4.1-mini")
                self.assertEqual(submitted["provider"], "openai")
                self.assertEqual(submitted["batch_id"], "batch_openai_1")
                self.assertEqual(submitted["status"], "pending")
                self.assertIn(b'"custom_id": "01-W1.json"', fake_client.uploaded_bytes)

                checked = check_analysis_batch(manifest, "batch_openai_1")
                self.assertEqual(checked["status"], "completed")

                imported = import_analysis_batch(
                    manifest,
                    "batch_openai_1",
                    verify_artifacts=False,
                    extract_resources_pass=False,
                )
                self.assertEqual(len(imported["outputs"]), 1)
                self.assertEqual(imported["failed_items"], [])
                saved = json.loads((Path(tmp) / "analysis" / "01-W1.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["paper_id"], "W1")
                self.assertEqual(len(list_analysis_batches(manifest)), 1)

    def test_gemini_batch_submit_check_and_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = _create_manifest(Path(tmp))
            fake_client = _FakeGeminiClient(_sample_analysis_json())

            with (
                patch("nodes.batch_analysis_node._get_gemini_client", return_value=fake_client),
                patch("nodes.batch_analysis_node.prepare_paper_analysis_input", return_value=_fake_prepared()),
            ):
                submitted = submit_analysis_batch(manifest, model_name="gemini-4-helium")
                self.assertEqual(submitted["provider"], "gemini")
                self.assertEqual(submitted["batch_id"], "batches/gem_999")
                self.assertEqual(submitted["status"], "pending")
                self.assertEqual(len(fake_client.created_src), 1)

                checked = check_analysis_batch(manifest, "batches/gem_999")
                self.assertEqual(checked["status"], "completed")

                imported = import_analysis_batch(
                    manifest,
                    "batches/gem_999",
                    verify_artifacts=False,
                    extract_resources_pass=False,
                )
                self.assertEqual(len(imported["outputs"]), 1)
                self.assertEqual(imported["failed_items"], [])
                saved = json.loads((Path(tmp) / "analysis" / "01-W1.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["paper_title"], "Paper One")

    def test_api_batch_analysis_endpoints_with_slash_batch_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "demo-run"
            run_dir.mkdir()
            _create_manifest(run_dir)
            fake_client = _FakeGeminiClient(_sample_analysis_json())

            with (
                patch.object(main, "PDF_RUNS_DIR", Path(tmp)),
                patch("nodes.batch_analysis_node._get_gemini_client", return_value=fake_client),
                patch("nodes.batch_analysis_node.prepare_paper_analysis_input", return_value=_fake_prepared()),
                patch("nodes.batch_analysis_node.load_chat_model", side_effect=RuntimeError("skip")),
            ):
                client = TestClient(main.app)
                r1 = client.post("/papers/runs/demo-run/analyze-batch", json={"model": "gemini-4-helium"})
                self.assertEqual(r1.status_code, 200)
                batch_id = r1.json()["batch"]["batch_id"]
                self.assertEqual(batch_id, "batches/gem_999")

                r2 = client.get("/papers/runs/demo-run/analysis-batches")
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(len(r2.json()["batches"]), 1)

                r3 = client.get(f"/papers/runs/demo-run/analysis-batches/{batch_id}")
                self.assertEqual(r3.status_code, 200)
                self.assertEqual(r3.json()["batch"]["status"], "completed")

                r4 = client.post(f"/papers/runs/demo-run/analysis-batches/{batch_id}/import")
                self.assertEqual(r4.status_code, 200)
                self.assertEqual(len(r4.json()["analyses"]), 1)

    def test_malformed_gpu_hours_coerced_to_none_on_resource_evidence(self):
        from nodes.analysis_node import PaperResources

        payload = {
            "reported_resources": [
                {
                    "hardware": "NVIDIA V100",
                    "device_count": 1,
                    "setup": "batch size 128",
                    "run_scope": "57 images per GPU-hour",
                    "peak_vram_gb_per_device": None,
                    "wall_clock_hours": None,
                    "gpu_hours": {"kind": "value", "value": None, "raw": "57 images per GPU-hour"},
                    "evidence": "Table 2",
                    "scope": "experiment",
                    "experiment_ids": ["experiment-1"],
                    "source_refs": ["#/texts/1"],
                    "source_quote": "57 images per GPU-hour",
                }
            ]
        }
        parsed = PaperResources.model_validate(payload)
        self.assertEqual(len(parsed.reported_resources), 1)
        self.assertIsNone(parsed.reported_resources[0].gpu_hours)

    def test_import_skips_existing_and_caches_artifact_verification(self):
        from nodes.analysis_node import Artifact, Experiment, ReproductionScope

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "01-W1.json").write_text("{}", encoding="utf-8")
            (root / "02-W2.json").write_text("{}", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps([
                    {"id": "W1", "title": "Paper One", "status": "parsed", "json": "01-W1.json"},
                    {"id": "W2", "title": "Paper Two", "status": "parsed", "json": "02-W2.json"},
                ]),
                encoding="utf-8",
            )
            # Pre-create analysis for Paper One so it should be skipped on import
            analysis_dir = root / "analysis"
            analysis_dir.mkdir()
            (analysis_dir / "01-W1.json").write_text('{"cached": true}\n', encoding="utf-8")

            dup_url = "https://github.com/example/repo"
            exp = Experiment(
                experiment="Main",
                claim="Claim",
                importance="main",
                required_runs=["run1"],
                artifacts=[Artifact(kind="code", location=dup_url), Artifact(kind="code", location=dup_url)],
                hardware_fit=[],
                estimated_runtime=[],
                reproduction_scope=ReproductionScope(original_setup="1 GPU", reduced_setup=None, claim_retained=None),
                evidence=[],
                missing_information=[],
            )
            sample_with_dups = PaperAnalysis(contributions=[], experiments=[exp], reproduction_proposals=[]).model_dump_json()
            out_lines = "\n".join([
                json.dumps({
                    "custom_id": "01-W1.json",
                    "response": {"body": {"choices": [{"message": {"content": sample_with_dups}}]}},
                    "error": None,
                }),
                json.dumps({
                    "custom_id": "02-W2.json",
                    "response": {"body": {"choices": [{"message": {"content": sample_with_dups}}]}},
                    "error": None,
                }),
            ]) + "\n"
            fake_client = _FakeOpenAIClient(out_lines)
            verify_calls = []

            def fake_verify(loc):
                verify_calls.append(loc)
                return {"access_verified": True, "access_status": "200"}

            with (
                patch("nodes.batch_analysis_node._get_openai_client", return_value=fake_client),
                patch("nodes.batch_analysis_node.prepare_paper_analysis_input", return_value=_fake_prepared()) as mock_prep,
                patch("nodes.analysis_node.verify_artifact_access", side_effect=fake_verify),
            ):
                submit_analysis_batch(manifest, resume=False, model_name="gpt-4.1-mini")
                mock_prep.reset_mock()

                imported = import_analysis_batch(
                    manifest,
                    "batch_openai_1",
                    verify_artifacts=True,
                    extract_resources_pass=False,
                    skip_existing=True,
                    max_workers=4,
                )
                # Paper 1 was skipped, only Paper 2 was finalized
                self.assertEqual(mock_prep.call_count, 1)
                self.assertEqual(len(imported["outputs"]), 2)
                self.assertEqual(imported["batch"]["skipped_existing_count"], 1)
                self.assertEqual(imported["batch"]["newly_imported_count"], 1)
                self.assertEqual(json.loads((analysis_dir / "01-W1.json").read_text(encoding="utf-8")), {"cached": True})
                # Duplicate URL in Paper 2 was verified only ONCE thanks to cache
                self.assertEqual(verify_calls, [dup_url])


if __name__ == "__main__":
    unittest.main()
