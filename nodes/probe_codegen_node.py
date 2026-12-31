"""Pure-LLM probe script generator and repairer from saved analysis reports."""

import base64
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from nodes.analysis_node import DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT, _ssl_context
from nodes.reproduction_plan_node import reproduction_plan
from tools.llm_client import is_openai_model, load_chat_model, resolve_model_name

_DEFAULT_CHAT_GOOGLE_CLS = ChatGoogleGenerativeAI

TRAIN_FILE_PATTERN = re.compile(r"(train|run|finetune|glue|pissa|lora|main|eval|test)", re.IGNORECASE)
MODEL_FILE_PATTERN = re.compile(r"(model|backbone|net|builder|arch|module|__init__)", re.IGNORECASE)
CONFIG_FILE_EXTS = (".yaml", ".yml")
INSPECT_SUBDIRS = ("scripts", "tools", "models", "src", "configs", "config")
GITHUB_HOSTS = {"github.com", "www.github.com"}


class GeneratedProbeScript(BaseModel):
    script: str
    assumptions: list[str]
    upstream_risks: list[str]


def parse_github_repo(url: str) -> tuple[str, str] | None:
    """Extract (owner, repo) from a GitHub URL, stripping .git and trailing paths."""
    raw = (url or "").strip()
    if not raw:
        return None
    if not raw.lower().startswith(("http://", "https://")):
        if raw.lower().startswith(("github.com/", "www.github.com/")):
            raw = f"https://{raw}"
        else:
            return None
    parts = urlsplit(raw)
    if (parts.hostname or "").lower() not in GITHUB_HOSTS:
        return None
    segments = [seg for seg in parts.path.strip("/").split("/") if seg]
    if len(segments) < 2:
        return None
    owner, repo = segments[0], segments[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    return owner, repo


def _github_get(url: str, timeout: float, *, accept: str = "application/vnd.github+json") -> bytes:
    headers = {
        "User-Agent": "RunMyPaper/0.1",
        "Accept": accept,
    }
    if (urlsplit(url).hostname or "").lower() == "api.github.com":
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        token = (os.getenv("GITHUB_TOKEN") or os.getenv("PERSONAL_ACCESS_TOKEN") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        return response.read()


def _fetch_entry_text(entry: dict, timeout: float) -> str | None:
    download_url = entry.get("download_url")
    if download_url:
        try:
            return _github_get(download_url, timeout, accept="text/plain").decode("utf-8", errors="replace")
        except (HTTPError, URLError, TimeoutError, OSError):
            return None
    content = entry.get("content")
    if isinstance(content, str) and entry.get("encoding") == "base64":
        try:
            return base64.b64decode(content).decode("utf-8", errors="replace")
        except ValueError:
            return None
    return None


def fetch_github_repo_context(
    repo_url: str,
    *,
    max_chars: int = 35_000,
    timeout: float = 15.0,
) -> dict:
    """Fetch README, dependency manifests, repo tree, and relevant Python/config files from GitHub."""
    parsed = parse_github_repo(repo_url)
    if parsed is None:
        raise ValueError(f"Invalid GitHub repository URL: {repo_url!r}")
    owner, repo = parsed
    api_base = f"https://api.github.com/repos/{owner}/{repo}/contents"
    root_entries = json.loads(_github_get(api_base, timeout).decode("utf-8"))
    if not isinstance(root_entries, list):
        root_entries = []

    by_lower = {
        entry["name"].lower(): entry
        for entry in root_entries
        if isinstance(entry, dict) and entry.get("type") == "file" and entry.get("name")
    }
    root_dirs = {
        entry["name"].lower(): entry["name"]
        for entry in root_entries
        if isinstance(entry, dict) and entry.get("type") == "dir" and entry.get("name")
    }
    repo_tree: list[str] = [
        f"{entry['name']}/" if entry.get("type") == "dir" else entry["name"]
        for entry in root_entries
        if isinstance(entry, dict) and entry.get("name")
    ]

    selected: list[dict] = []
    for name in (
        "readme.md",
        "readme.rst",
        "readme.txt",
        "requirements.txt",
        "pyproject.toml",
        "setup.py",
        "environment.yml",
    ):
        if name in by_lower:
            selected.append(by_lower[name])

    train_candidates = [
        entry
        for entry in root_entries
        if isinstance(entry, dict)
        and entry.get("type") == "file"
        and entry.get("name", "").endswith(".py")
        and TRAIN_FILE_PATTERN.search(entry["name"])
    ]
    model_candidates: list[dict] = []
    config_candidates: list[dict] = []

    for sub in INSPECT_SUBDIRS:
        actual_dir = root_dirs.get(sub)
        if not actual_dir:
            continue
        try:
            sub_entries = json.loads(_github_get(f"{api_base}/{actual_dir}", timeout).decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
            continue
        if not isinstance(sub_entries, list):
            continue
        for entry in sub_entries:
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            rel = entry.get("path") or f"{actual_dir}/{entry['name']}"
            repo_tree.append(f"{rel}/" if entry.get("type") == "dir" else rel)
            if entry.get("type") != "file":
                continue
            name = entry["name"]
            if name.endswith(".py"):
                if TRAIN_FILE_PATTERN.search(name):
                    train_candidates.append(entry)
                elif sub in ("models", "src") and MODEL_FILE_PATTERN.search(name):
                    model_candidates.append(entry)
            elif sub in ("configs", "config") and name.lower().endswith(CONFIG_FILE_EXTS):
                config_candidates.append(entry)

    selected.extend(train_candidates[:3])
    selected.extend(model_candidates[:2])
    selected.extend(config_candidates[:1])

    files: dict[str, str] = {}
    remaining = max(0, max_chars)
    truncated = False
    seen_paths: set[str] = set()

    for entry in selected:
        path = entry.get("path") or entry.get("name")
        if not path or path in seen_paths:
            continue
        seen_paths.add(path)
        if remaining <= 0:
            truncated = True
            break
        text = _fetch_entry_text(entry, timeout)
        if text is None:
            continue
        if len(text) > remaining:
            files[path] = text[:remaining]
            remaining = 0
            truncated = True
        else:
            files[path] = text
            remaining -= len(text)

    return {
        "repo_url": f"https://github.com/{owner}/{repo}",
        "owner": owner,
        "repo": repo,
        "repo_tree": repo_tree[:80],
        "files": files,
        "truncated": truncated,
    }


def _first_github_code_url(candidate: dict) -> str | None:
    for artifact in candidate.get("artifacts", []):
        if artifact.get("kind") == "code":
            parsed = parse_github_repo(artifact.get("location", ""))
            if parsed is not None:
                return f"https://github.com/{parsed[0]}/{parsed[1]}"
    return None


def select_probe_target(report: dict, experiment_id: str | None = None) -> dict:
    """Select the target experiment, proposal, and GitHub code URL from an analysis report."""
    plan = reproduction_plan(report)
    candidates = plan.get("candidate_experiments", [])

    if experiment_id is not None:
        chosen = next((c for c in candidates if c.get("experiment_id") == experiment_id), None)
        if chosen is None:
            raise ValueError(f"Experiment {experiment_id!r} not found in reproduction plan.")
        code_url = _first_github_code_url(chosen)
    else:
        if not candidates:
            raise ValueError("No candidate experiments found in report.")
        suggested = plan.get("suggested_experiment_ids") or []
        order = {exp_id: idx for idx, exp_id in enumerate(suggested)}
        ordered = sorted(candidates, key=lambda c: order.get(c.get("experiment_id"), len(order)))

        with_proposal_code = [c for c in ordered if c.get("proposals") and _first_github_code_url(c)]
        with_code = [c for c in ordered if _first_github_code_url(c)]
        with_proposal = [c for c in ordered if c.get("proposals")]
        if with_proposal_code:
            chosen = with_proposal_code[0]
        elif with_code:
            chosen = with_code[0]
        elif with_proposal:
            chosen = with_proposal[0]
        else:
            chosen = ordered[0]
        code_url = _first_github_code_url(chosen)

    proposals = chosen.get("proposals") or []
    return {
        "paper_id": report.get("paper_id") or plan.get("paper_id"),
        "title": report.get("title") or plan.get("title"),
        "experiment_id": chosen["experiment_id"],
        "experiment": chosen.get("experiment"),
        "code_url": code_url,
        "proposal": proposals[0] if proposals else None,
        "reproduction_scope": chosen.get("reproduction_scope"),
        "missing_information": chosen.get("missing_information", []),
        "hardware_options": report.get("hardware_options", []),
    }


PROBE_SYSTEM_PROMPT = """\
You are an expert ML systems engineer generating a self-contained Python workload probe script for Kaggle T4x2 (16 GB VRAM per GPU, ~9-12 hour session cap).

Requirements for `script`:
1. Self-contained single Python file using `argparse` with `--output-dir` (Path, required or defaulted to `./probe_output`). Always `import torch` at the top level of the file (before defining any `torch.nn.Module` subclass).
2. Before importing `transformers`, `peft`, or `datasets`, guard against Kaggle's broken `torchvision.io.VideoReader` WITHOUT ever replacing `sys.modules["torchvision.io"]` (which breaks `torchvision.io.image` and `torchvision.datasets`): import `torchvision.io` normally and only attach a dummy `VideoReader` attribute if missing (`if not hasattr(torchvision.io, "VideoReader"): torchvision.io.VideoReader = object`). When importing `peft` without `torchao` quantization, disable incompatible `torchao` availability checks (`peft.import_utils.is_torchao_available = lambda: False` and `peft.tuners.lora.torchao.is_torchao_available = lambda: False`) to avoid Kaggle's preinstalled `torchao 0.10.0` `ImportError`.
3. Clone the upstream GitHub repo into a job-private directory (e.g. `Path(args.output_dir) / "repo"` or `tempfile.mkdtemp(prefix="repo_")`) instead of a shared `/tmp/<repo>` path to prevent race conditions when parallel jobs run concurrently on GPU 0 and GPU 1, and add it to `sys.path` BEFORE checking/importing repo modules.
4. Always use full Hugging Face dataset IDs with `namespace/name` (e.g. `load_dataset("nyu-mll/glue", "rte")`, never bare `"glue"`, which raises `HfUriError` on newer `huggingface_hub`). Probe real dataset access first and record `data_access` (`"ok"` if the real dataset is downloadable/accessible on Kaggle, `"missing"` if not bundled like ImageNet-1K/COCO/Kinetics, or `"restricted"` if gated/login required) and `dataset_used` (name of the dataset).
5. If an optional library not preinstalled on Kaggle (such as `bitsandbytes`) is needed, guard its import and auto-install via `subprocess.run([sys.executable, "-m", "pip", "install", "-q", ...], check=True)`. For native CUDA extensions that often fail to compile on Kaggle Python 3.13 (such as `mamba-ssm`, `causal-conv1d`, `natten`, `flash-attn`), catch `subprocess.CalledProcessError` / `ImportError` and fall back cleanly to an equivalent pure-PyTorch implementation so the VRAM/timing probe still runs. Record `model_fidelity` as `"official"` if using the paper's actual architecture/repo modules, or `"proxy"` if using a simplified proxy model.
6. Disable Weights & Biases (`os.environ["WANDB_DISABLED"] = "true"`, `os.environ["WANDB_MODE"] = "disabled"`).
7. Use `fp16` AMP (`torch.float16`), NEVER `bf16` (T4 Turing GPUs do not support native bf16). When using `fp16` AMP with PyTorch `GradScaler`, always keep model master weights and all `requires_grad=True` parameters in `torch.float32` (`model = model.float()` before PEFT/optimizer) to prevent `ValueError: Attempting to unscale FP16 gradients`. Ensure input tensor dimensions match the model's expected resolution (e.g. 224x224 for ImageNet classification backbones unless the model explicitly accepts dynamic resolution).
8. Track per-GPU VRAM for each arm using `torch.cuda.reset_peak_memory_stats()` (no string device arg), `torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`, and `nvidia-smi --query-gpu=memory.used --format=csv,nounits,noheader`.
9. Measure step/iteration timing and compute `mean_sec_per_step` and `estimated_full_minutes` for each arm using the REAL paper full-run scale (NEVER the 20-step pilot count!):
   - For training/fine-tuning: `estimated_full_minutes = mean_sec_per_step * (paper_train_samples / paper_batch_size) * paper_epochs / 60.0` (cap pilot execution at `epochs` and `max_steps` gradient steps).
   - For inference/RAG/evaluation: `estimated_full_minutes = mean_sec_per_step * (paper_eval_samples / eval_batch_size) / 60.0` (cap pilot at `max_steps` timed batches after 1-2 warmup iterations).
   - Record `paper_train_samples`, `paper_batch_size`, and `paper_epochs` inside `settings_provenance.reported_in_paper`. Always iterate GPU stats only over `range(torch.cuda.device_count())`.
10. Wrap each arm in `try ... except torch.cuda.OutOfMemoryError:` (record `status: "oom"`) and `except Exception as exc:` (record `status: "error"` and ALWAYS populate `"error": traceback.format_exc()[-2000:]` on the arm dict), call `torch.cuda.empty_cache()`, and continue.
11. Write `<output_dir>/probe_report.json` compatible with `normalize_probe()`:
   - Top-level keys: `experiment`, `paper_id`, `experiment_id`, `proposal_id` (if available), `dataset_used` (string), `data_access` (`"ok"` | `"missing"` | `"restricted"`), `model_fidelity` (`"official"` | `"proxy"`), `environment` (`gpu_count`, `gpus` list of `{name, total_vram_mb}`), `settings_provenance` (`reported_in_paper` dict vs `pilot_chosen` dict), `arms` (list of dicts with `name`, `status` in `{"ok", "oom", "error"}`, `error` string whenever `status != "ok"`, `peak_vram_allocated_mb_per_gpu`, `peak_vram_reserved_mb_per_gpu`, `nvidia_smi_peak_mb_per_gpu`, `mean_sec_per_step`, `estimated_full_minutes`).
12. Output valid, runnable Python 3.10+ code using standard ASCII identifiers only in `script` (no markdown fences).
"""


def _script_meta_path(script_path: Path | str) -> Path:
    dest = Path(script_path)
    return dest.with_suffix(".meta.json")


def load_script_meta(script_path: Path | str) -> dict:
    meta_file = _script_meta_path(script_path)
    if not meta_file.is_file():
        return {}
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_script_meta(
    script_path: Path | str,
    *,
    paper_id: str | None = None,
    experiment_id: str | None = None,
    code_url: str | None = None,
    repo_context: dict | None = None,
    run_mode: str | None = None,
    smoke_test_context: dict | None = None,
) -> Path:
    meta_file = _script_meta_path(script_path)
    meta = load_script_meta(script_path)
    if paper_id is not None:
        meta["paper_id"] = paper_id
    if experiment_id is not None:
        meta["experiment_id"] = experiment_id
    if code_url is not None:
        meta["code_url"] = code_url
    if repo_context is not None:
        meta["repo_context"] = repo_context
    if run_mode is not None:
        meta["run_mode"] = run_mode
    if smoke_test_context is not None:
        meta["smoke_test_context"] = smoke_test_context
    meta.setdefault("repair_history", [])
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_file


def append_repair_history(script_path: Path | str, error_log_tail: str, *, max_entries: int = 8) -> list[dict]:
    meta_file = _script_meta_path(script_path)
    meta = load_script_meta(script_path)
    history = meta.get("repair_history")
    if not isinstance(history, list):
        history = []
    history.append({
        "attempt": len(history) + 1,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "error": (error_log_tail or "")[-2000:],
    })
    history = history[-max_entries:]
    meta["repair_history"] = history
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return history


def build_repair_payload(script_path: Path | str, existing_script: str, error_log_tail: str) -> dict:
    meta = load_script_meta(script_path)
    payload: dict = {
        "existing_script": existing_script,
        "error_log_tail": error_log_tail,
    }
    history = meta.get("repair_history")
    if isinstance(history, list) and history:
        payload["previous_repair_attempts"] = history
    repo_context = meta.get("repo_context")
    if isinstance(repo_context, dict) and repo_context:
        payload["repo_context"] = repo_context
    smoke_ctx = meta.get("smoke_test_context")
    if isinstance(smoke_ctx, dict) and smoke_ctx:
        payload["smoke_test_context"] = smoke_ctx
    if meta.get("run_mode"):
        payload["run_mode"] = meta["run_mode"]
    return payload


REPAIR_GUIDANCE = (
    "\nFix the failing script based on the provided error log while preserving all required JSON output fields. "
    "Review `previous_repair_attempts` (if provided) so you do NOT reintroduce errors already fixed in prior rounds, "
    "and consult `repo_context` (if provided) to verify exact module paths, CLI flags, and dependencies."
)


def _validate_python_syntax(source: str, filename: str) -> None:
    try:
        compile(source, filename, "exec")
    except SyntaxError as exc:
        raise ValueError(f"Generated probe script has invalid Python syntax: {exc}") from exc


def _load_gemini_model(
    model_name: str | None,
    timeout: float,
    reasoning_effort: str | None = None,
):
    resolved = resolve_model_name(model_name, "CODEGEN_MODEL", DEFAULT_GEMINI_MODEL)
    effort = (reasoning_effort or "").strip().lower() or "medium"
    if not is_openai_model(resolved) and ChatGoogleGenerativeAI is not _DEFAULT_CHAT_GOOGLE_CLS:
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        clean_name = resolved[len("google:"):] if resolved.lower().startswith("google:") else resolved
        return ChatGoogleGenerativeAI(
            model=clean_name,
            thinking_level=effort,
            max_retries=3,
            timeout=timeout,
        )
    return load_chat_model(resolved, timeout=timeout, thinking_level=effort)


def generate_probe_script(
    report: dict,
    *,
    out_path: Path | str,
    experiment_id: str | None = None,
    repo_context: dict | None = None,
    epochs: int = 1,
    max_steps: int | None = 20,
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    timeout: float = DEFAULT_GEMINI_TIMEOUT,
) -> dict:
    """Generate and syntax-check a self-contained workload probe script from an analysis report."""
    target = select_probe_target(report, experiment_id=experiment_id)
    if repo_context is None and target.get("code_url"):
        repo_context = fetch_github_repo_context(target["code_url"])

    payload = {
        "target": target,
        "pilot_limits": {"epochs": epochs, "max_steps": max_steps},
        "repo_context": repo_context,
    }
    model = (
        _load_gemini_model(model_name, timeout, reasoning_effort=reasoning_effort)
        if reasoning_effort is not None
        else _load_gemini_model(model_name, timeout)
    )
    generated = model.with_structured_output(GeneratedProbeScript).invoke([
        ("system", PROBE_SYSTEM_PROMPT),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ])

    dest = Path(out_path)
    _validate_python_syntax(generated.script, str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(generated.script, encoding="utf-8")
    save_script_meta(
        dest,
        paper_id=target["paper_id"],
        experiment_id=target["experiment_id"],
        code_url=target["code_url"],
        repo_context=repo_context,
    )

    return {
        "script_path": str(dest),
        "paper_id": target["paper_id"],
        "experiment_id": target["experiment_id"],
        "code_url": target["code_url"],
        "assumptions": generated.assumptions,
        "upstream_risks": generated.upstream_risks,
    }


def repair_probe_script(
    script_path: Path | str,
    error_log: str,
    *,
    model_name: str | None = None,
    reasoning_effort: str | None = None,
    timeout: float = DEFAULT_GEMINI_TIMEOUT,
) -> dict:
    """Repair an existing probe script using the tail of an error log."""
    dest = Path(script_path)
    existing_script = dest.read_text(encoding="utf-8")
    tail_log = error_log[-4000:]
    repair_payload = build_repair_payload(dest, existing_script, tail_log)

    model = (
        _load_gemini_model(model_name, timeout, reasoning_effort=reasoning_effort)
        if reasoning_effort is not None
        else _load_gemini_model(model_name, timeout)
    )
    repaired = model.with_structured_output(GeneratedProbeScript).invoke([
        ("system", PROBE_SYSTEM_PROMPT + REPAIR_GUIDANCE),
        ("human", json.dumps(repair_payload, ensure_ascii=False)),
    ])

    _validate_python_syntax(repaired.script, str(dest))
    dest.write_text(repaired.script, encoding="utf-8")
    append_repair_history(dest, tail_log)

    return {
        "script_path": str(dest),
        "assumptions": repaired.assumptions,
        "upstream_risks": repaired.upstream_risks,
    }
