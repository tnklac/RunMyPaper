"""Unit tests for tools.llm_client and CLI --model forwarding."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from main import main
from tools.llm_client import is_openai_model, load_chat_model, resolve_model_name


class TestLLMClient(unittest.TestCase):
    def test_is_openai_model(self):
        for name in ("gpt-4.1", "gpt-5", "o4-mini", "o3", "openai:custom", "OpenAI:gpt-4.1"):
            with self.subTest(name=name):
                self.assertTrue(is_openai_model(name))

        for name in ("gemini-4-helium", "google:gemini-2.5-pro", "claude-3-opus", ""):
            with self.subTest(name=name):
                self.assertFalse(is_openai_model(name))

    def test_resolve_model_name_precedence(self):
        with patch("tools.llm_client.load_dotenv"):
            with patch.dict(os.environ, {"TEST_MODEL_ENV": "gpt-4.1"}, clear=False):
                self.assertEqual(resolve_model_name("o4-mini", "TEST_MODEL_ENV", "gemini-4-helium"), "o4-mini")
                self.assertEqual(resolve_model_name(None, "TEST_MODEL_ENV", "gemini-4-helium"), "gpt-4.1")
                self.assertEqual(resolve_model_name("  ", "TEST_MODEL_ENV", "gemini-4-helium"), "gpt-4.1")

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TEST_MODEL_ENV", None)
                self.assertEqual(resolve_model_name(None, "TEST_MODEL_ENV", "gemini-4-helium"), "gemini-4-helium")

    def test_load_chat_model_routes_openai_and_gemini(self):
        fake_openai_cls = MagicMock(name="ChatOpenAI")
        fake_gemini_cls = MagicMock(name="ChatGoogleGenerativeAI")

        with patch("tools.llm_client.load_dotenv"), \
             patch("langchain_openai.ChatOpenAI", fake_openai_cls), \
             patch("tools.llm_client.ChatGoogleGenerativeAI", fake_gemini_cls):
            load_chat_model("gpt-4.1", timeout=90.0, thinking_level="medium", max_retries=2)
            fake_openai_cls.assert_called_once_with(model="gpt-4.1", timeout=90.0, max_retries=2)
            self.assertNotIn("reasoning_effort", fake_openai_cls.call_args.kwargs)
            self.assertNotIn("temperature", fake_openai_cls.call_args.kwargs)

            fake_openai_cls.reset_mock()
            load_chat_model("o4-mini", timeout=60.0, thinking_level="high", max_retries=4)
            fake_openai_cls.assert_called_once_with(
                model="o4-mini",
                timeout=60.0,
                max_retries=4,
                reasoning_effort="high",
            )
            self.assertNotIn("temperature", fake_openai_cls.call_args.kwargs)

            load_chat_model("gemini-4-helium", timeout=120.0, thinking_level="medium", max_retries=3)
            fake_gemini_cls.assert_called_once_with(
                model="gemini-4-helium",
                thinking_level="medium",
                max_retries=3,
                timeout=120.0,
            )


class TestCLIModelFlag(unittest.TestCase):
    def test_cli_model_forwarded_to_generate_probe(self):
        expected = {"script_path": "probe_output/probe.py"}
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            report_path.write_text(json.dumps({"paper_id": "p1", "experiments": []}), encoding="utf-8")
            argv = [
                "main.py",
                "--generate-probe",
                str(report_path),
                "--probe-out",
                tmp,
                "--model",
                "gpt-4.1",
            ]
            with patch.object(sys, "argv", argv), \
                 patch("nodes.probe_codegen_node.generate_probe_script", return_value=expected) as mock_gen, \
                 redirect_stdout(buf):
                main()
        self.assertEqual(mock_gen.call_args.kwargs["model_name"], "gpt-4.1")
        self.assertEqual(json.loads(buf.getvalue()), expected)

    def test_cli_model_forwarded_to_build_experiments(self):
        expected_manifest = {"runner_script": "experiments_bundle/run_experiments.py", "jobs": []}
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            report_path.write_text(json.dumps({"paper_id": "p1", "experiments": []}), encoding="utf-8")
            argv = [
                "main.py",
                "--build-experiments",
                str(report_path),
                "--experiments-out",
                tmp,
                "--model",
                "o4-mini",
            ]
            with patch.object(sys, "argv", argv), \
                 patch("nodes.experiment_runner_node.build_paper_experiment_bundle", return_value=expected_manifest) as mock_build, \
                 redirect_stdout(buf):
                main()
        self.assertEqual(mock_build.call_args.kwargs["model_name"], "o4-mini")
        self.assertEqual(json.loads(buf.getvalue()), {"manifest": expected_manifest})


if __name__ == "__main__":
    unittest.main()
