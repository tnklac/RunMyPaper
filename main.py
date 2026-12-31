"""CLI and HTTP API for the paper search workflow."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ValidationError

from nodes.paper_search_node import TOPIC_QUERIES, PaperSearchInput, Venue, paper_search_node
from tools.search_openalex import SearchArgumentError, VenueLookupError, openalex_error_message


app = FastAPI(title="RunMyPaper")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
PDF_RUNS_DIR = Path("parsed_papers")


def _resolve_workspace_path(raw: str) -> Path:
    """Resolve a path against the workspace root and reject traversal outside it."""
    if not raw or not raw.strip():
        raise HTTPException(status_code=400, detail="Path must not be empty.")
    root = Path.cwd().resolve()
    candidate = Path(raw)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Path escapes workspace root.")
    return resolved


def _to_workspace_relative(path: Path) -> str:
    root = Path.cwd().resolve()
    resolved = path.resolve()
    if resolved.is_relative_to(root):
        return str(resolved.relative_to(root))
    return str(path)


def _find_analysis_dir(run_dir: Path) -> Path | None:
    for name in ("analysis", "analysis-helium"):
        candidate = run_dir / name
        if candidate.is_dir():
            return candidate
    return None


def _read_json_file(path: Path) -> dict | list:
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in {path.name}: {exc}") from exc


def _raise_pipeline_http_error(exc: Exception) -> None:
    from nodes.analysis_node import GeminiUnavailableError
    from tools.kaggle_mcp import KaggleMCPError

    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, (FileNotFoundError, LookupError)):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if isinstance(exc, KaggleMCPError):
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if isinstance(exc, GeminiUnavailableError):
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    exc_name = type(exc).__name__
    msg = str(exc)
    if "RateLimit" in exc_name or "RESOURCE_EXHAUSTED" in msg or "429" in msg:
        raise HTTPException(status_code=429, detail=f"LLM rate limit / quota exceeded: {msg[:300]}") from exc
    raise exc


class CreatePaperRunRequest(BaseModel):
    papers: list[dict]
    run_label: str = "web-run"


class AnalyzeRunRequest(BaseModel):
    resume: bool = True
    model: str | None = None
    reasoning_effort: str | None = None


class GenerateProbeRequest(BaseModel):
    report_path: str
    out_dir: str = "probe_output"
    experiment_id: str | None = None
    epochs: int = 1
    max_steps: int = 20
    model: str | None = None
    reasoning_effort: str | None = None


class BatchProbeRequest(BaseModel):
    script_paths: list[str]
    backend: Literal["export_only", "local", "kaggle"] = "export_only"
    out_dir: str = "probe_output/batch"
    parallel_single_gpu: bool = True
    kaggle_user: str | None = None
    kaggle_slug: str | None = None
    kaggle_token: str | None = None


class AutoProbeRequest(BaseModel):
    report_paths: list[str]
    epochs: int = 1
    max_steps: int = 50
    backend: Literal["kaggle", "export_only", "local"] = "kaggle"
    parallel_single_gpu: bool = True
    model: str | None = None
    reasoning_effort: str | None = None
    kaggle_token: str | None = None
    out_dir: str = "experiments/probes/auto_batch"
    run_id: str | None = None
    wait: bool | None = None


class ImportKaggleSessionRequest(BaseModel):
    run_id: str
    token: str | None = None


class ImportProbeRequest(BaseModel):
    probe_path: str
    report_path: str


class BuildExperimentsRequest(BaseModel):
    report_path: str
    experiment_ids: list[str] | None = None
    out_dir: str = "experiments_bundle"
    optimize_order: bool = False
    max_parallel_gpus: int = 2
    run_mode: Literal["smoke", "real"] = "real"
    model: str | None = None
    reasoning_effort: str | None = None
    backend: Literal["export_only", "local", "kaggle"] = "export_only"
    kaggle_user: str | None = None
    kaggle_slug: str | None = None
    kaggle_token: str | None = None
    run_id: str | None = None
    wait: bool | None = None


class RepairExperimentsRequest(BaseModel):
    bundle_dir: str
    report_path: str
    only_failed: bool = True
    experiment_ids: list[str] | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    backend: Literal["export_only", "local", "kaggle"] = "export_only"
    kaggle_user: str | None = None
    kaggle_slug: str | None = None
    kaggle_token: str | None = None
    run_id: str | None = None
    wait: bool | None = None


@app.get("/papers/topics")
def list_topics() -> dict[str, list[str]]:
    return {field: list(topics) for field, topics in TOPIC_QUERIES.items()}


@app.post("/papers/search")
def search(request: PaperSearchInput) -> dict:
    try:
        return paper_search_node(request)
    except (SearchArgumentError, VenueLookupError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (URLError, TimeoutError) as exc:
        raise HTTPException(status_code=502, detail=openalex_error_message(exc)) from exc


def run_manifest(run_id: str) -> Path:
    root = PDF_RUNS_DIR.resolve()
    run = (root / run_id).resolve()
    manifest = run / "manifest.json"
    if run.parent != root or run.name != run_id or manifest.is_symlink() or not manifest.is_file():
        raise HTTPException(status_code=404, detail="PDF parsing run not found.")
    return manifest


def _run_kaggle_sessions_path(run_id: str) -> Path:
    return run_manifest(run_id).parent / "kaggle_sessions.json"


def _load_run_kaggle_sessions(run_id: str) -> list[dict]:
    path = _run_kaggle_sessions_path(run_id)
    if not path.is_file():
        return []
    data = _read_json_file(path)
    return data if isinstance(data, list) else []


def _save_run_kaggle_sessions(run_id: str, sessions: list[dict]) -> Path:
    path = _run_kaggle_sessions_path(run_id)
    path.write_text(json.dumps(sessions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


@app.get("/papers/runs/{run_id}")
def get_paper_run(run_id: str) -> dict:
    entries = json.loads(run_manifest(run_id).read_text(encoding="utf-8"))
    for entry in entries:
        if "pdf_links" not in entry:
            urls = [entry.get("pdf_url"), *(error.get("url") for error in entry.get("errors", []))]
            entry["pdf_links"] = list(dict.fromkeys(
                url for url in urls if url and urlsplit(url).scheme in ("http", "https")
                and urlsplit(url).hostname not in ("api.openalex.org", "api.crossref.org")
            ))
        entry.setdefault("landing_page_url", entry["id"])
    return {"run_id": run_id, "papers": entries}


@app.post("/papers/runs/{run_id}/{paper_id}/pdf")
def upload_pdf(run_id: str, paper_id: str, pdf: bytes = Body(media_type="application/pdf")) -> dict:
    manifest = run_manifest(run_id)
    from nodes.pdf_parse_node import upload_paper_pdf

    try:
        return upload_paper_pdf(manifest, paper_id, pdf)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/papers/runs")
def list_paper_runs() -> dict:
    root = PDF_RUNS_DIR.resolve()
    if not root.is_dir():
        return {"runs": []}

    run_items: list[tuple[float, dict]] = []
    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue
        manifest = run_dir / "manifest.json"
        if manifest.is_symlink() or not manifest.is_file():
            continue
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        analysis_dir = _find_analysis_dir(run_dir)
        analysis_files: list[str] = []
        if analysis_dir is not None:
            analysis_files = [
                _to_workspace_relative(path)
                for path in sorted(analysis_dir.glob("*.json"))
                if path.is_file() and path.name != "reproduction-plans.json"
            ]
        run_items.append((
            manifest.stat().st_mtime,
            {
                "run_id": run_dir.name,
                "paper_count": len(entries),
                "parsed_count": sum(1 for entry in entries if entry.get("status") == "parsed"),
                "analysis_dir": _to_workspace_relative(analysis_dir) if analysis_dir is not None else None,
                "analysis_count": len(analysis_files),
                "analysis_files": analysis_files,
            },
        ))

    run_items.sort(key=lambda item: item[0], reverse=True)
    return {"runs": [item for _, item in run_items]}


@app.post("/papers/runs")
def create_paper_run(request: CreatePaperRunRequest) -> dict:
    from nodes.pdf_parse_node import parse_paper_pdfs

    try:
        manifest_path = parse_paper_pdfs(request.papers, PDF_RUNS_DIR, run_label=request.run_label)
        papers = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": manifest_path.parent.name,
        "manifest": _to_workspace_relative(manifest_path),
        "papers": papers,
    }


@app.post("/papers/runs/{run_id}/analyze")
def analyze_paper_run(run_id: str, request: AnalyzeRunRequest = Body(default_factory=AnalyzeRunRequest)) -> dict:
    from nodes.analysis_node import analyze_manifest

    manifest = run_manifest(run_id)
    try:
        outputs = analyze_manifest(
            manifest,
            resume=request.resume,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": run_id,
        "analyses": [_to_workspace_relative(path) for path in outputs],
    }


@app.get("/papers/runs/{run_id}/analysis-batches")
def list_paper_run_analysis_batches(run_id: str) -> dict:
    from nodes.batch_analysis_node import list_analysis_batches

    manifest = run_manifest(run_id)
    return {
        "run_id": run_id,
        "batches": list_analysis_batches(manifest),
    }


@app.post("/papers/runs/{run_id}/analyze-batch")
def submit_paper_run_analysis_batch(
    run_id: str,
    request: AnalyzeRunRequest = Body(default_factory=AnalyzeRunRequest),
) -> dict:
    from nodes.batch_analysis_node import submit_analysis_batch

    manifest = run_manifest(run_id)
    try:
        batch = submit_analysis_batch(
            manifest,
            resume=request.resume,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": run_id,
        "batch": batch,
    }


@app.get("/papers/runs/{run_id}/analysis-batches/{batch_id:path}")
def check_paper_run_analysis_batch(run_id: str, batch_id: str) -> dict:
    from nodes.batch_analysis_node import check_analysis_batch

    manifest = run_manifest(run_id)
    try:
        batch = check_analysis_batch(manifest, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": run_id,
        "batch": batch,
    }


@app.delete("/papers/runs/{run_id}/analysis-batches/{batch_id:path}")
def delete_paper_run_analysis_batch(run_id: str, batch_id: str) -> dict:
    from nodes.batch_analysis_node import delete_analysis_batch

    manifest = run_manifest(run_id)
    try:
        deleted = delete_analysis_batch(manifest, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"run_id": run_id, "deleted": deleted}


@app.post("/papers/runs/{run_id}/analysis-batches/{batch_id:path}/import")
def import_paper_run_analysis_batch(run_id: str, batch_id: str) -> dict:
    from nodes.batch_analysis_node import import_analysis_batch

    manifest = run_manifest(run_id)
    try:
        result = import_analysis_batch(manifest, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": run_id,
        "batch": result["batch"],
        "analyses": [_to_workspace_relative(path) for path in result["outputs"]],
        "failed_items": result["failed_items"],
    }


@app.get("/papers/runs/{run_id}/plan")
def plan_paper_run(run_id: str) -> dict:
    from nodes.reproduction_plan_node import reproduction_plan, rerank_plans

    manifest = run_manifest(run_id)
    analysis_dir = _find_analysis_dir(manifest.parent)
    if analysis_dir is None:
        raise HTTPException(status_code=404, detail="No analysis directory found for this run.")

    plans: list[dict] = []
    report_paths: dict[str, str] = {}
    for path in sorted(analysis_dir.glob("*.json")):
        if not path.is_file() or path.name == "reproduction-plans.json":
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            plan = reproduction_plan(report)
        except (ValueError, json.JSONDecodeError):
            continue
        plans.append(plan)
        paper_id = plan.get("paper_id") or report.get("paper_id") or path.stem
        report_paths[paper_id] = _to_workspace_relative(path)

    return {
        "run_id": run_id,
        "report_paths": report_paths,
        "ranked_papers": rerank_plans(plans),
        "plans": plans,
    }


@app.get("/reports")
def get_report(path: str) -> dict | list:
    resolved = _resolve_workspace_path(path)
    return _read_json_file(resolved)


@app.post("/probes/generate")
def generate_probe(request: GenerateProbeRequest) -> dict:
    from nodes.probe_codegen_node import generate_probe_script

    report_file = _resolve_workspace_path(request.report_path)
    report = _read_json_file(report_file)
    out_path = _resolve_workspace_path(request.out_dir)
    if out_path.suffix != ".py":
        out_path = out_path / f"probe_{report_file.stem}.py"

    try:
        result = generate_probe_script(
            report,
            out_path=out_path,
            experiment_id=request.experiment_id,
            epochs=request.epochs,
            max_steps=request.max_steps,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    result["script_path"] = _to_workspace_relative(Path(result["script_path"]))
    return result


@app.post("/probes/batch")
def run_probes_batch(request: BatchProbeRequest) -> dict:
    from nodes.workload_probe_node import run_batch_probe

    script_paths = [_resolve_workspace_path(raw) for raw in request.script_paths]
    out_dir = _resolve_workspace_path(request.out_dir)
    try:
        return run_batch_probe(
            script_paths,
            request.backend,
            out_dir=out_dir,
            parallel_single_gpu=request.parallel_single_gpu,
            kaggle_user=request.kaggle_user,
            slug=request.kaggle_slug,
            token=request.kaggle_token,
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)


@app.post("/probes/run-auto")
def run_probes_auto(request: AutoProbeRequest) -> dict:
    from nodes.probe_codegen_node import generate_probe_script
    from nodes.workload_probe_node import run_batch_probe

    out_path = _resolve_workspace_path(request.out_dir)
    generated: list[dict] = []
    generated_scripts: list[Path] = []
    skipped: list[dict] = []

    for idx, raw_path in enumerate(request.report_paths):
        report_file = _resolve_workspace_path(raw_path)
        report = _read_json_file(report_file)
        script_out = out_path / "scripts" / f"probe_{idx}_{report_file.stem}.py"
        try:
            result = generate_probe_script(
                report,
                out_path=script_out,
                epochs=request.epochs,
                max_steps=request.max_steps,
                model_name=request.model,
                **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
            )
        except ValueError as exc:
            skipped.append({"report_path": raw_path, "reason": str(exc)})
            continue
        except Exception as exc:
            _raise_pipeline_http_error(exc)

        generated_scripts.append(Path(result["script_path"]))
        result["script_path"] = _to_workspace_relative(Path(result["script_path"]))
        generated.append(result)

    if not generated_scripts:
        raise HTTPException(
            status_code=422,
            detail="No probe scripts were generated from the provided reports.",
        )

    effective_wait = (
        False
        if (request.wait is None and request.backend == "kaggle")
        else bool(True if request.wait is None else request.wait)
    )

    try:
        batch_result = run_batch_probe(
            generated_scripts,
            request.backend,
            out_dir=out_path,
            parallel_single_gpu=request.parallel_single_gpu,
            token=request.kaggle_token,
            wait=effective_wait,
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    if request.backend == "kaggle" and request.run_id and "/" in str(batch_result.get("source") or ""):
        source = str(batch_result["source"]).strip().strip("/")
        user, slug = source.split("/", 1)
        sessions = [s for s in _load_run_kaggle_sessions(request.run_id) if s.get("ref") != source]
        sessions.insert(0, {
            "ref": source,
            "user": user,
            "slug": slug,
            "url": batch_result.get("url"),
            "kind": "probe_batch",
            "source_kind": "run_now",
            "source_model": request.model,
            "report_paths": request.report_paths,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "imported": False,
        })
        _save_run_kaggle_sessions(request.run_id, sessions)

    return {
        "generated": generated,
        "skipped": skipped,
        "batch": batch_result,
    }


class ImportProbeBatchRequest(BaseModel):
    run_id: str | None = None
    out_dir: str = "experiments/probes/auto_batch"
    backend: Literal["local", "kaggle", "export_only"] | None = None
    kaggle_token: str | None = None
    wait: bool | None = None
    run_after_import: bool = True


def _resolve_probe_batch_state_dir(run_id: str | None, out_dir: str = "experiments/probes/auto_batch") -> Path:
    if run_id:
        return run_manifest(run_id).parent
    return _resolve_workspace_path(out_dir)


@app.get("/probes/batches")
def list_probe_batches(run_id: str | None = None, out_dir: str = "experiments/probes/auto_batch") -> dict:
    from nodes.batch_probe_node import list_probe_codegen_batches

    state_dir = _resolve_probe_batch_state_dir(run_id, out_dir)
    return {
        "run_id": run_id,
        "batches": list_probe_codegen_batches(state_dir),
    }


@app.post("/probes/run-auto-batch")
def run_probes_auto_batch(request: AutoProbeRequest) -> dict:
    from nodes.batch_probe_node import submit_probe_codegen_batch

    out_path = _resolve_workspace_path(request.out_dir)
    state_dir = _resolve_probe_batch_state_dir(request.run_id, request.out_dir)
    report_files = [_resolve_workspace_path(raw_path) for raw_path in request.report_paths]
    try:
        batch = submit_probe_codegen_batch(
            report_files,
            out_dir=out_path,
            state_dir=state_dir,
            run_id=request.run_id,
            epochs=request.epochs,
            max_steps=request.max_steps,
            backend=request.backend,
            parallel_single_gpu=request.parallel_single_gpu,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": request.run_id,
        "batch": batch,
    }


@app.get("/probes/batches/{batch_id:path}")
def check_probe_batch(
    batch_id: str,
    run_id: str | None = None,
    out_dir: str = "experiments/probes/auto_batch",
) -> dict:
    from nodes.batch_probe_node import check_probe_codegen_batch

    state_dir = _resolve_probe_batch_state_dir(run_id, out_dir)
    try:
        batch = check_probe_codegen_batch(state_dir, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": run_id,
        "batch": batch,
    }


@app.delete("/probes/batches/{batch_id:path}")
def delete_probe_batch(
    batch_id: str,
    run_id: str | None = None,
    out_dir: str = "experiments/probes/auto_batch",
) -> dict:
    from nodes.batch_probe_node import delete_probe_codegen_batch

    if run_id:
        linked = [
            s.get("ref")
            for s in _load_run_kaggle_sessions(run_id)
            if isinstance(s, dict) and s.get("source_batch_id") == batch_id
        ]
        if linked:
            raise HTTPException(
                status_code=409,
                detail="Cannot delete batch job while linked Kaggle runs exist. Delete linked Kaggle runs first.",
            )

    state_dir = _resolve_probe_batch_state_dir(run_id, out_dir)
    try:
        deleted = delete_probe_codegen_batch(state_dir, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"run_id": run_id, "deleted": deleted}


@app.post("/probes/batches/{batch_id:path}/import")
def import_probe_batch(
    batch_id: str,
    request: ImportProbeBatchRequest = Body(default_factory=ImportProbeBatchRequest),
) -> dict:
    from nodes.batch_probe_node import import_probe_codegen_batch
    from nodes.workload_probe_node import run_batch_probe

    state_dir = _resolve_probe_batch_state_dir(request.run_id, request.out_dir)
    try:
        imported = import_probe_codegen_batch(state_dir, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    script_paths: list[Path] = imported["script_paths"]
    batch_record = imported["batch"]
    batch_run_result = None

    if request.run_after_import and script_paths:
        effective_backend = request.backend or batch_record.get("backend") or "kaggle"
        out_path = Path(batch_record.get("out_dir") or _resolve_workspace_path(request.out_dir))
        effective_wait = (
            False
            if (request.wait is None and effective_backend == "kaggle")
            else bool(True if request.wait is None else request.wait)
        )
        try:
            batch_run_result = run_batch_probe(
                script_paths,
                effective_backend,
                out_dir=out_path,
                parallel_single_gpu=bool(batch_record.get("parallel_single_gpu", True)),
                token=request.kaggle_token,
                wait=effective_wait,
            )
        except Exception as exc:
            _raise_pipeline_http_error(exc)

        run_id = request.run_id or batch_record.get("run_id")
        if effective_backend == "kaggle" and run_id and "/" in str(batch_run_result.get("source") or ""):
            source = str(batch_run_result["source"]).strip().strip("/")
            user, slug = source.split("/", 1)
            report_paths = [
                _to_workspace_relative(Path(t["report_path"]))
                for t in (batch_record.get("targets") or [])
                if t.get("report_path")
            ]
            sessions = [s for s in _load_run_kaggle_sessions(run_id) if s.get("ref") != source]
            sessions.insert(0, {
                "ref": source,
                "user": user,
                "slug": slug,
                "url": batch_run_result.get("url"),
                "kind": "probe_batch",
                "source_batch_id": batch_id,
                "source_model": batch_record.get("model"),
                "source_kind": batch_record.get("kind") or "probe_codegen",
                "report_paths": report_paths,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "imported": False,
            })
            _save_run_kaggle_sessions(run_id, sessions)

    generated = [
        {**item, "script_path": _to_workspace_relative(Path(item["script_path"]))}
        for item in imported["generated"]
    ]
    return {
        "batch": batch_record,
        "generated": generated,
        "failed_items": imported["failed_items"],
        "probe_run": batch_run_result,
    }


class RepushProbeRequest(BaseModel):
    out_dir: str = "experiments/probes/auto_batch"
    run_id: str | None = None
    kaggle_token: str | None = None


class RepairProbesRequest(BaseModel):
    run_id: str | None = None
    report_path: str | None = None
    out_dir: str = "experiments/probes/auto_batch"
    script_names: list[str] | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    repush: bool = True
    kaggle_token: str | None = None


def _list_probe_batch_reports(run_id: str | None, out_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    if run_id:
        run_dir = run_manifest(run_id).parent
        imports_dir = run_dir / "kaggle_probe_imports"
        sessions_path = run_dir / "kaggle_sessions.json"
        active_slugs: set[str] | None = None
        if sessions_path.is_file():
            active_slugs = {
                str(s.get("slug") or "").strip()
                for s in _load_run_kaggle_sessions(run_id)
                if isinstance(s, dict) and s.get("slug")
            }
        if imports_dir.is_dir():
            candidates = sorted(
                (p for p in imports_dir.rglob("batch_probe_report.json") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in candidates:
                if active_slugs is not None and p.parent.name not in active_slugs:
                    continue
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(p)
    fallback = out_dir / "batch_probe_report.json"
    if fallback.is_file() and fallback.resolve() not in seen:
        found.append(fallback)
    return found


def _find_latest_probe_batch_report(run_id: str | None, out_dir: Path) -> Path | None:
    reports = _list_probe_batch_reports(run_id, out_dir)
    return reports[0] if reports else None


def _extract_failed_probe_jobs(raw_batch: dict, out_dir: Path) -> list[dict]:
    failed: list[dict] = []
    for job in raw_batch.get("jobs") or []:
        if not isinstance(job, dict):
            continue
        raw_report = job.get("raw_report")
        arms = raw_report.get("arms") if isinstance(raw_report, dict) else None
        has_failed_arm = isinstance(arms, list) and any(
            isinstance(arm, dict) and str(arm.get("status") or "").lower() not in ("ok", "fits")
            for arm in arms
        )
        is_failed = (
            str(job.get("status") or "").lower() != "ok"
            or raw_report is None
            or not arms
            or has_failed_arm
        )
        if not is_failed:
            continue

        error_parts: list[str] = []
        for field in ("error", "stderr_tail"):
            val = job.get(field)
            if val:
                error_parts.append(str(val).strip())
        if isinstance(arms, list):
            for arm in arms:
                if not isinstance(arm, dict):
                    continue
                arm_err = arm.get("error") or arm.get("error_message") or arm.get("traceback")
                if arm_err:
                    arm_name = arm.get("name") or "arm"
                    error_parts.append(f"[{arm_name}] {str(arm_err).strip()}")
        error_text = "\n".join(part for part in error_parts if part)

        script_name = str(job.get("script") or "").strip()
        script_file = (out_dir / "scripts" / script_name) if script_name else None
        script_rel = _to_workspace_relative(script_file) if script_file and script_file.is_file() else None

        failed.append({
            "job_id": job.get("job_id"),
            "script": job.get("script"),
            "script_path": script_rel,
            "status": job.get("status") or "error",
            "error": error_text[:3000],
        })
    return failed


def _push_probe_runner_to_kaggle(
    runner_path: Path,
    run_id: str | None,
    kaggle_token: str | None,
    *,
    source_kind: str = "repush",
    source_model: str | None = None,
) -> dict:
    from nodes.workload_probe_node import _resolve_saved_ref
    from tools import kaggle_mcp

    existing_ref = None
    if run_id:
        for sess in _load_run_kaggle_sessions(run_id):
            if sess.get("kind") == "probe_batch" and "/" in str(sess.get("ref") or ""):
                existing_ref = str(sess["ref"]).strip().strip("/")
                break

    ts = datetime.now(timezone.utc).strftime("%m%d-%H%M%S")
    title = "Run Batch Probe" if existing_ref else f"Run Batch Probe {ts}"
    runner_source = runner_path.read_text(encoding="utf-8")
    try:
        save_resp = kaggle_mcp.save_notebook(existing_ref, title, runner_source, token=kaggle_token)
        default_user, default_slug = existing_ref.split("/", 1) if existing_ref else ("", "run-batch-probe")
        user, slug, full_slug, _ = _resolve_saved_ref(save_resp, default_user, default_slug)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    url = save_resp.get("url") if isinstance(save_resp, dict) else None
    if run_id:
        sessions = [s for s in _load_run_kaggle_sessions(run_id) if s.get("ref") != full_slug]
        sessions.insert(0, {
            "ref": full_slug,
            "user": user,
            "slug": slug,
            "url": url,
            "kind": "probe_batch",
            "source_kind": source_kind,
            "source_model": source_model,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "imported": False,
        })
        _save_run_kaggle_sessions(run_id, sessions)

    return {
        "status": "submitted",
        "source": full_slug,
        "user": user,
        "slug": slug,
        "url": url,
    }


@app.post("/probes/repush")
def repush_probe_bundle(request: RepushProbeRequest) -> dict:
    out_path = _resolve_workspace_path(request.out_dir)
    runner_path = out_path / "run_batch_probe.py"
    if not runner_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"No saved batch probe script found at {_to_workspace_relative(runner_path)}. Run Workload Probe once first.",
        )

    return _push_probe_runner_to_kaggle(runner_path, request.run_id, request.kaggle_token)


@app.get("/probes/failed")
def get_failed_probes(
    run_id: str | None = None,
    out_dir: str = "experiments/probes/auto_batch",
    report_path: str | None = None,
) -> dict:
    out_path = _resolve_workspace_path(out_dir)
    all_reports = _list_probe_batch_reports(run_id, out_path)
    available_reports = [
        {
            "report_path": _to_workspace_relative(p),
            "label": p.parent.name,
        }
        for p in all_reports
    ]

    if report_path:
        report_file = _resolve_workspace_path(report_path)
        if not report_file.is_file():
            raise HTTPException(status_code=404, detail=f"Batch probe report not found: {report_path}")
    else:
        report_file = all_reports[0] if all_reports else None

    if report_file is None:
        return {
            "run_id": run_id,
            "report_path": None,
            "exists": False,
            "total_jobs": 0,
            "failed_jobs": [],
            "available_reports": available_reports,
        }

    raw_batch = _read_json_file(report_file)
    jobs = raw_batch.get("jobs") or [] if isinstance(raw_batch, dict) else []
    failed_jobs = _extract_failed_probe_jobs(raw_batch, out_path) if isinstance(raw_batch, dict) else []
    return {
        "run_id": run_id,
        "report_path": _to_workspace_relative(report_file),
        "exists": True,
        "total_jobs": len(jobs),
        "failed_jobs": failed_jobs,
        "available_reports": available_reports,
    }


@app.post("/probes/repair-batch")
def repair_probes_batch(request: RepairProbesRequest) -> dict:
    from nodes.batch_probe_node import submit_probe_repair_batch

    out_path = _resolve_workspace_path(request.out_dir)
    state_dir = _resolve_probe_batch_state_dir(request.run_id, request.out_dir)
    if request.report_path:
        report_file = _resolve_workspace_path(request.report_path)
        if not report_file.is_file():
            raise HTTPException(status_code=404, detail=f"Batch probe report not found: {report_file}")
    else:
        report_file = _find_latest_probe_batch_report(request.run_id, out_path)
        if report_file is None:
            raise HTTPException(status_code=404, detail="No batch_probe_report.json found.")

    raw_batch = _read_json_file(report_file)
    failed_jobs = _extract_failed_probe_jobs(raw_batch, out_path) if isinstance(raw_batch, dict) else []
    if request.script_names is not None:
        wanted = set(request.script_names)
        failed_jobs = [job for job in failed_jobs if job.get("script") in wanted]

    resolved_failed = []
    for job in failed_jobs:
        sname = str(job.get("script") or "").strip()
        script_file = (out_path / "scripts" / sname) if sname else None
        resolved_failed.append({
            **job,
            "script_path": str(script_file) if script_file else job.get("script_path"),
        })

    try:
        batch = submit_probe_repair_batch(
            resolved_failed,
            out_dir=out_path,
            state_dir=state_dir,
            run_id=request.run_id,
            backend="kaggle" if request.repush else "export_only",
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "run_id": request.run_id,
        "batch": batch,
    }


@app.post("/probes/repair")
def repair_probes(request: RepairProbesRequest) -> dict:
    from nodes.probe_codegen_node import repair_probe_script
    from nodes.workload_probe_node import build_batch_runner_script

    out_path = _resolve_workspace_path(request.out_dir)
    if request.report_path:
        report_file = _resolve_workspace_path(request.report_path)
        if not report_file.is_file():
            raise HTTPException(status_code=404, detail=f"Batch probe report not found: {report_file}")
    else:
        report_file = _find_latest_probe_batch_report(request.run_id, out_path)
        if report_file is None:
            raise HTTPException(status_code=404, detail="No batch_probe_report.json found.")

    raw_batch = _read_json_file(report_file)
    failed_jobs = _extract_failed_probe_jobs(raw_batch, out_path) if isinstance(raw_batch, dict) else []
    if request.script_names is not None:
        wanted = set(request.script_names)
        failed_jobs = [job for job in failed_jobs if job.get("script") in wanted]

    if not failed_jobs:
        return {"repaired_scripts": [], "skipped": [], "repush": None}

    repaired_scripts: list[str] = []
    repaired_script_paths: list[Path] = []
    skipped: list[dict] = []

    for job in failed_jobs:
        script_name = str(job.get("script") or "").strip()
        script_file = (out_path / "scripts" / script_name) if script_name else None
        if script_file is None or not script_file.is_file():
            skipped.append({"script": job.get("script"), "reason": "script file not found"})
            continue
        try:
            repair_probe_script(
                script_file,
                job.get("error") or "",
                model_name=request.model,
                **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
            )
        except Exception as exc:
            _raise_pipeline_http_error(exc)
        repaired_script_paths.append(script_file)
        repaired_scripts.append(_to_workspace_relative(script_file))

    runner_script: str | None = None
    repush_info: dict | None = None
    if repaired_script_paths:
        out_path.mkdir(parents=True, exist_ok=True)
        runner_path = out_path / "run_batch_probe.py"
        runner_path.write_text(
            build_batch_runner_script(repaired_script_paths, parallel_single_gpu=True),
            encoding="utf-8",
        )
        runner_script = _to_workspace_relative(runner_path)
        if request.repush:
            repush_info = _push_probe_runner_to_kaggle(
                runner_path,
                request.run_id,
                request.kaggle_token,
                source_kind="fix_now",
                source_model=request.model,
            )

    return {
        "repaired_scripts": repaired_scripts,
        "skipped": skipped,
        "runner_script": runner_script,
        "repush": repush_info,
    }


@app.post("/probes/import")
def import_probe(request: ImportProbeRequest) -> dict:
    from nodes.workload_probe_node import apply_probe_to_report

    probe_file = _resolve_workspace_path(request.probe_path)
    report_file = _resolve_workspace_path(request.report_path)
    probe = _read_json_file(probe_file)
    report = _read_json_file(report_file)

    try:
        updated = apply_probe_to_report(report, probe)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    report_file.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "updated_report": _to_workspace_relative(report_file),
        "probe_status": probe.get("status"),
    }


@app.get("/kaggle/sessions/recent")
def list_recent_kaggle_sessions(limit: int = 10, token: str | None = None) -> dict:
    from tools import kaggle_mcp

    try:
        kernels = kaggle_mcp.list_my_notebooks(limit=max(1, min(limit, 25)), token=token)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    sessions = []
    for item in kernels:
        ref = str(item.get("ref") or "").strip().strip("/")
        if "/" not in ref:
            continue
        user, slug = ref.split("/", 1)
        sessions.append({
            "ref": ref,
            "user": user,
            "slug": slug,
            "title": item.get("title") or slug,
            "last_run_time": item.get("last_run_time") or item.get("lastRunTime"),
        })
    return {"sessions": sessions}


@app.get("/papers/runs/{run_id}/kaggle-sessions")
def list_run_kaggle_sessions(run_id: str) -> dict:
    return {"run_id": run_id, "sessions": _load_run_kaggle_sessions(run_id)}


@app.delete("/papers/runs/{run_id}/kaggle-sessions/{user}/{slug}")
def delete_run_kaggle_session(run_id: str, user: str, slug: str) -> dict:
    ref = f"{user}/{slug}"
    sessions = _load_run_kaggle_sessions(run_id)
    target = next((s for s in sessions if isinstance(s, dict) and s.get("ref") == ref), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Kaggle run not found: {ref}")

    status = str(target.get("status") or ("completed" if target.get("imported") else "queued")).lower().strip()
    if status in {"queued", "queue", "pending", "waiting", "running", "in_progress", "validating", "finalizing", "submitted"}:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete active Kaggle run {ref} (status={status}). Check status or wait until finished/cancelled.",
        )

    remaining = [s for s in sessions if not (isinstance(s, dict) and s.get("ref") == ref)]
    _save_run_kaggle_sessions(run_id, remaining)

    import shutil
    for sub in ("kaggle_probe_imports", "kaggle_experiment_imports"):
        imports_root = (run_manifest(run_id).parent / sub).resolve()
        import_dir = (imports_root / slug).resolve()
        if import_dir.parent == imports_root and import_dir.is_dir():
            shutil.rmtree(import_dir, ignore_errors=True)

    return {"run_id": run_id, "deleted": target}


@app.get("/kaggle/sessions/{user}/{slug}")
def get_kaggle_session(
    user: str,
    slug: str,
    token: str | None = None,
    run_id: str | None = None,
) -> dict:
    from tools import kaggle_mcp

    try:
        status_resp = kaggle_mcp.session_status(user, slug, token=token)
        output_resp = kaggle_mcp.session_output(user, slug, token=token)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    if run_id:
        ref = f"{user}/{slug}"
        raw_status = (
            status_resp.get("status")
            if isinstance(status_resp, dict)
            else str(status_resp)
        )
        if raw_status:
            try:
                sessions = _load_run_kaggle_sessions(run_id)
                updated = False
                for entry in sessions:
                    if isinstance(entry, dict) and entry.get("ref") == ref:
                        entry["status"] = str(raw_status).lower()
                        entry["status_updated_at"] = datetime.now(timezone.utc).isoformat()
                        updated = True
                if updated:
                    _save_run_kaggle_sessions(run_id, sessions)
            except HTTPException:
                pass

    log_text = output_resp.get("log") or ""
    log_tail = "\n".join(log_text.splitlines()[-40:])
    return {
        "user": user,
        "slug": slug,
        "status": status_resp,
        "files": output_resp.get("files") or [],
        "log_tail": log_tail,
    }


@app.post("/kaggle/sessions/{user}/{slug}/import")
def import_kaggle_session(user: str, slug: str, request: ImportKaggleSessionRequest) -> dict:
    from nodes.workload_probe_node import apply_probe_to_report, normalize_batch_probe, normalize_probe
    from tools import kaggle_mcp

    run_dir = run_manifest(request.run_id).parent

    try:
        status_resp = kaggle_mcp.session_status(user, slug, token=request.token)
        output_resp = kaggle_mcp.session_output(user, slug, token=request.token)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    files = output_resp.get("files") or []
    target_entry = None
    target_name = ""
    for candidate_name in ("batch_probe_report.json", "probe_report.json"):
        for entry in files:
            if not isinstance(entry, dict):
                continue
            entry_name = Path(str(entry.get("file_name") or entry.get("fileName") or "")).name
            if entry_name == candidate_name and entry.get("url"):
                target_entry = entry
                target_name = entry_name
                break
        if target_entry is not None:
            break

    if target_entry is None:
        raise HTTPException(
            status_code=409,
            detail=f"Session {user}/{slug} has no probe report JSON yet (status={status_resp.get('status') or 'QUEUED/RUNNING'}).",
        )

    dest_dir = run_dir / "kaggle_probe_imports" / slug
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / target_name

    try:
        kaggle_mcp.download(target_entry["url"], dest_path)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    raw = _read_json_file(dest_path)
    source = f"{user}/{slug}"
    if target_name == "batch_probe_report.json" or (isinstance(raw, dict) and isinstance(raw.get("jobs"), list)):
        normalized_results = normalize_batch_probe(raw, backend="kaggle", source=source).get("results") or []
    else:
        normalized_results = [normalize_probe(raw, backend="kaggle", source=source)]

    analysis_dir = _find_analysis_dir(run_dir)
    reports_by_paper_id: dict[str, tuple[Path, dict]] = {}
    if analysis_dir is not None:
        for report_path in sorted(analysis_dir.glob("*.json")):
            if not report_path.is_file() or report_path.name == "reproduction-plans.json":
                continue
            report_data = _read_json_file(report_path)
            if isinstance(report_data, dict) and report_data.get("paper_id"):
                reports_by_paper_id[str(report_data["paper_id"])] = (report_path, report_data)

    updated_paths: dict[Path, dict] = {}
    for probe in normalized_results:
        paper_id = probe.get("paper_id")
        if not paper_id or str(paper_id) not in reports_by_paper_id:
            continue
        report_path, current_report = reports_by_paper_id[str(paper_id)]
        try:
            updated_report = apply_probe_to_report(current_report, probe)
        except Exception as exc:
            _raise_pipeline_http_error(exc)
        reports_by_paper_id[str(paper_id)] = (report_path, updated_report)
        updated_paths[report_path] = updated_report

    updated_reports: list[str] = []
    for report_path, updated_report in updated_paths.items():
        report_path.write_text(json.dumps(updated_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        updated_reports.append(_to_workspace_relative(report_path))

    sessions = _load_run_kaggle_sessions(request.run_id)
    changed = False
    for session in sessions:
        if session.get("ref") == source or (session.get("user") == user and session.get("slug") == slug):
            session["imported"] = True
            changed = True
    if changed:
        _save_run_kaggle_sessions(request.run_id, sessions)

    return {
        "run_id": request.run_id,
        "source": source,
        "imported_count": len(updated_reports),
        "updated_reports": updated_reports,
        "results": normalized_results,
    }


@app.get("/experiments/list")
def list_experiments_endpoint(report_path: str) -> dict:
    from nodes.experiment_runner_node import list_paper_experiments

    report_file = _resolve_workspace_path(report_path)
    report = _read_json_file(report_file)
    try:
        experiments = list_paper_experiments(report)
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {
        "report_path": _to_workspace_relative(report_file),
        "paper_id": report.get("paper_id"),
        "title": report.get("title"),
        "experiments": experiments,
    }


def _record_experiment_kaggle_session(
    run_id: str | None,
    run_result: dict | None,
    *,
    bundle_dir: Path,
    source_batch_id: str | None = None,
    source_model: str | None = None,
    source_kind: str = "build_now",
    run_mode: str = "real",
) -> None:
    if not run_id or not isinstance(run_result, dict):
        return
    source = str(run_result.get("source") or "").strip().strip("/")
    if "/" not in source:
        return
    user, slug = source.split("/", 1)
    sessions = [s for s in _load_run_kaggle_sessions(run_id) if s.get("ref") != source]
    entry: dict = {
        "ref": source,
        "user": user,
        "slug": slug,
        "url": run_result.get("url"),
        "kind": "experiment_bundle",
        "bundle_dir": _to_workspace_relative(bundle_dir),
        "run_mode": run_mode,
        "source_kind": source_kind,
        "source_model": source_model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "imported": False,
    }
    if source_batch_id:
        entry["source_batch_id"] = source_batch_id
    sessions.insert(0, entry)
    _save_run_kaggle_sessions(run_id, sessions)


def _list_experiment_reports(run_id: str | None, bundle_path: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    if run_id:
        run_dir = run_manifest(run_id).parent
        imports_dir = run_dir / "kaggle_experiment_imports"
        sessions_path = run_dir / "kaggle_sessions.json"
        active_slugs: set[str] | None = None
        if sessions_path.is_file():
            active_slugs = {
                str(s.get("slug") or "").strip()
                for s in _load_run_kaggle_sessions(run_id)
                if isinstance(s, dict) and s.get("kind") == "experiment_bundle" and s.get("slug")
            }
        if imports_dir.is_dir():
            candidates = sorted(
                (p for p in imports_dir.rglob("experiments_report.json") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in candidates:
                if active_slugs is not None and p.parent.name not in active_slugs:
                    continue
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(p)
    direct = bundle_path / "experiments_report.json"
    if direct.is_file() and direct.resolve() not in seen:
        seen.add(direct.resolve())
        found.append(direct)
    if bundle_path.is_dir():
        for p in sorted(
            (q for q in bundle_path.glob("kaggle_output*/experiments_report.json") if q.is_file()),
            key=lambda q: q.stat().st_mtime,
            reverse=True,
        ):
            if p.resolve() not in seen:
                seen.add(p.resolve())
                found.append(p)
    return found


@app.post("/experiments/build")
def build_experiments_endpoint(request: BuildExperimentsRequest) -> dict:
    from nodes.experiment_runner_node import build_paper_experiment_bundle, run_experiment_bundle

    report_file = _resolve_workspace_path(request.report_path)
    report = _read_json_file(report_file)
    out_dir = _resolve_workspace_path(request.out_dir)

    try:
        manifest = build_paper_experiment_bundle(
            report,
            experiment_ids=request.experiment_ids,
            out_dir=out_dir,
            max_parallel_gpus=request.max_parallel_gpus,
            optimize_order=request.optimize_order,
            **({"run_mode": request.run_mode} if request.run_mode != "real" else {}),
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
        payload: dict = {"manifest": manifest}
        if request.backend != "export_only":
            effective_wait = (
                False
                if (request.wait is None and request.backend == "kaggle")
                else bool(True if request.wait is None else request.wait)
            )
            run_kwargs: dict = {
                "out_dir": out_dir,
                "kaggle_user": request.kaggle_user,
                "slug": request.kaggle_slug,
                "token": request.kaggle_token,
            }
            if request.backend == "kaggle":
                run_kwargs["wait"] = effective_wait
            run_result = run_experiment_bundle(
                manifest["runner_script"],
                request.backend,
                **run_kwargs,
            )
            payload["run"] = run_result
            if request.backend == "kaggle":
                _record_experiment_kaggle_session(
                    request.run_id,
                    run_result,
                    bundle_dir=out_dir,
                    source_model=request.model,
                    source_kind="build_now",
                    run_mode=request.run_mode,
                )
        return payload
    except Exception as exc:
        _raise_pipeline_http_error(exc)


@app.get("/experiments/bundle-status")
def get_experiment_bundle_status(
    bundle_dir: str,
    run_id: str | None = None,
    report_path: str | None = None,
) -> dict:
    bundle_path = _resolve_workspace_path(bundle_dir)
    all_reports = _list_experiment_reports(run_id, bundle_path)
    available_reports = [
        {
            "report_path": _to_workspace_relative(p),
            "label": p.parent.name,
        }
        for p in all_reports
    ]

    if report_path:
        report_file = _resolve_workspace_path(report_path)
        if not report_file.is_file():
            raise HTTPException(status_code=404, detail=f"Experiments report not found: {report_path}")
    else:
        report_file = all_reports[0] if all_reports else None

    if report_file is None:
        return {
            "bundle_dir": _to_workspace_relative(bundle_path),
            "report_path": None,
            "exists": False,
            "jobs": [],
            "failed_jobs": [],
            "available_reports": available_reports,
        }

    report = _read_json_file(report_file)
    jobs = report.get("jobs") or [] if isinstance(report, dict) else []
    failed_jobs = [j for j in jobs if isinstance(j, dict) and j.get("status") != "ok"]
    return {
        "bundle_dir": _to_workspace_relative(bundle_path),
        "report_path": _to_workspace_relative(report_file),
        "exists": True,
        "total_elapsed_sec": report.get("total_elapsed_sec") if isinstance(report, dict) else None,
        "jobs": jobs,
        "failed_jobs": failed_jobs,
        "available_reports": available_reports,
    }


@app.post("/experiments/repair")
def repair_experiments_endpoint(request: RepairExperimentsRequest) -> dict:
    from nodes.experiment_runner_node import repair_experiment_bundle, run_experiment_bundle

    bundle_dir = _resolve_workspace_path(request.bundle_dir)
    if not bundle_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Bundle directory not found: {bundle_dir}")
    report_file = _resolve_workspace_path(request.report_path)
    if not report_file.is_file():
        raise HTTPException(status_code=404, detail=f"Report file not found: {report_file}")

    try:
        repair = repair_experiment_bundle(
            bundle_dir,
            report_file,
            only_failed=request.only_failed,
            target_experiment_ids=request.experiment_ids,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
        payload: dict = {"repair": repair}
        if request.backend != "export_only" and repair.get("repaired_experiment_ids"):
            effective_wait = (
                False
                if (request.wait is None and request.backend == "kaggle")
                else bool(True if request.wait is None else request.wait)
            )
            run_kwargs: dict = {
                "out_dir": bundle_dir,
                "kaggle_user": request.kaggle_user,
                "slug": request.kaggle_slug,
                "token": request.kaggle_token,
            }
            if request.backend == "kaggle":
                run_kwargs["wait"] = effective_wait
            run_result = run_experiment_bundle(
                repair["runner_script"],
                request.backend,
                **run_kwargs,
            )
            payload["run"] = run_result
            if request.backend == "kaggle":
                _record_experiment_kaggle_session(
                    request.run_id,
                    run_result,
                    bundle_dir=bundle_dir,
                    source_model=request.model,
                    source_kind="fix_now",
                )
        return payload
    except Exception as exc:
        _raise_pipeline_http_error(exc)


class RepushExperimentRequest(BaseModel):
    bundle_dir: str = "experiments/runner_bundle"
    run_id: str | None = None
    kaggle_token: str | None = None


@app.post("/experiments/repush")
def repush_experiment_bundle(request: RepushExperimentRequest) -> dict:
    from nodes.experiment_runner_node import run_experiment_bundle

    bundle_path = _resolve_workspace_path(request.bundle_dir)
    runner_path = bundle_path / "run_experiments.py"
    if not runner_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"No saved run_experiments.py found at {_to_workspace_relative(runner_path)}. Build experiments once first.",
        )
    try:
        run_result = run_experiment_bundle(
            runner_path,
            "kaggle",
            out_dir=bundle_path,
            token=request.kaggle_token,
            wait=False,
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    _record_experiment_kaggle_session(
        request.run_id,
        run_result,
        bundle_dir=bundle_path,
        source_kind="repush",
    )
    return run_result


@app.post("/experiments/kaggle-sessions/{user}/{slug}/import")
def import_experiment_kaggle_session(
    user: str,
    slug: str,
    request: ImportKaggleSessionRequest,
) -> dict:
    from tools import kaggle_mcp

    run_dir = run_manifest(request.run_id).parent
    try:
        status_resp = kaggle_mcp.session_status(user, slug, token=request.token)
        output_resp = kaggle_mcp.session_output(user, slug, token=request.token)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    files = output_resp.get("files") or []
    target_entry = None
    for entry in files:
        if not isinstance(entry, dict):
            continue
        entry_name = Path(str(entry.get("file_name") or entry.get("fileName") or "")).name
        if entry_name == "experiments_report.json" and entry.get("url"):
            target_entry = entry
            break

    if target_entry is None:
        raise HTTPException(
            status_code=409,
            detail=f"Session {user}/{slug} has no experiments_report.json yet (status={status_resp.get('status') or 'QUEUED/RUNNING'}).",
        )

    dest_dir = run_dir / "kaggle_experiment_imports" / slug
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / "experiments_report.json"
    try:
        kaggle_mcp.download(target_entry["url"], dest_path)
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    raw = _read_json_file(dest_path)
    jobs = raw.get("jobs") or [] if isinstance(raw, dict) else []
    failed_jobs = [j for j in jobs if isinstance(j, dict) and j.get("status") != "ok"]

    source = f"{user}/{slug}"
    sessions = _load_run_kaggle_sessions(request.run_id)
    updated_sessions = False
    session_bundle_dir = None
    for entry in sessions:
        if isinstance(entry, dict) and entry.get("ref") == source:
            entry["imported"] = True
            entry["status"] = "completed"
            entry["imported_at"] = datetime.now(timezone.utc).isoformat()
            entry["report_path"] = _to_workspace_relative(dest_path)
            session_bundle_dir = entry.get("bundle_dir")
            updated_sessions = True
    if updated_sessions:
        _save_run_kaggle_sessions(request.run_id, sessions)

    # Persist smoke/error findings into bundle_dir/smoke_context.json so Full Run learns from them
    from nodes.experiment_runner_node import record_smoke_results
    resolved_bundle = (
        _resolve_workspace_path(session_bundle_dir)
        if session_bundle_dir
        else _resolve_workspace_path(f"experiments/runs/{request.run_id}")
    )
    if isinstance(raw, dict):
        record_smoke_results(resolved_bundle, raw)

    return {
        "run_id": request.run_id,
        "source": source,
        "report_path": _to_workspace_relative(dest_path),
        "total_jobs": len(jobs),
        "failed_count": len(failed_jobs),
        "jobs": jobs,
    }


class ImportExperimentBatchRequest(BaseModel):
    bundle_dir: str = "experiments/runner_bundle"
    run_id: str | None = None
    backend: Literal["export_only", "local", "kaggle"] | None = None
    kaggle_user: str | None = None
    kaggle_slug: str | None = None
    kaggle_token: str | None = None
    wait: bool | None = None
    run_after_import: bool = True


@app.get("/experiments/batches")
def list_experiment_batches_endpoint(bundle_dir: str = "experiments/runner_bundle") -> dict:
    from nodes.batch_experiment_node import list_experiment_batches

    bundle_path = _resolve_workspace_path(bundle_dir)
    return {
        "bundle_dir": _to_workspace_relative(bundle_path),
        "batches": list_experiment_batches(bundle_path),
    }


@app.post("/experiments/build-batch")
def build_experiments_batch_endpoint(request: BuildExperimentsRequest) -> dict:
    from nodes.batch_experiment_node import submit_experiment_build_batch

    report_file = _resolve_workspace_path(request.report_path)
    report = _read_json_file(report_file)
    out_dir = _resolve_workspace_path(request.out_dir)
    try:
        batch = submit_experiment_build_batch(
            report,
            experiment_ids=request.experiment_ids,
            out_dir=out_dir,
            backend=request.backend,
            max_parallel_gpus=request.max_parallel_gpus,
            optimize_order=request.optimize_order,
            run_mode=request.run_mode,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {"batch": batch}


@app.post("/experiments/repair-batch")
def repair_experiments_batch_endpoint(request: RepairExperimentsRequest) -> dict:
    from nodes.batch_experiment_node import submit_experiment_repair_batch

    bundle_dir = _resolve_workspace_path(request.bundle_dir)
    if not bundle_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Bundle directory not found: {bundle_dir}")
    report_file = _resolve_workspace_path(request.report_path)
    if not report_file.is_file():
        raise HTTPException(status_code=404, detail=f"Report file not found: {report_file}")

    try:
        batch = submit_experiment_repair_batch(
            bundle_dir,
            report_file,
            experiment_ids=request.experiment_ids,
            only_failed=request.only_failed,
            backend=request.backend,
            model_name=request.model,
            **({"reasoning_effort": request.reasoning_effort} if request.reasoning_effort else {}),
        )
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {"batch": batch}


@app.get("/experiments/batches/{batch_id:path}")
def check_experiment_batch_endpoint(
    batch_id: str,
    bundle_dir: str = "experiments/runner_bundle",
) -> dict:
    from nodes.batch_experiment_node import check_experiment_batch

    bundle_path = _resolve_workspace_path(bundle_dir)
    try:
        batch = check_experiment_batch(bundle_path, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        _raise_pipeline_http_error(exc)
    return {"batch": batch}


@app.delete("/experiments/batches/{batch_id:path}")
def delete_experiment_batch_endpoint(
    batch_id: str,
    bundle_dir: str = "experiments/runner_bundle",
    run_id: str | None = None,
) -> dict:
    from nodes.batch_experiment_node import delete_experiment_batch

    if run_id:
        linked = [
            s.get("ref")
            for s in _load_run_kaggle_sessions(run_id)
            if isinstance(s, dict) and s.get("source_batch_id") == batch_id
        ]
        if linked:
            raise HTTPException(
                status_code=409,
                detail="Cannot delete batch job while linked Kaggle runs exist. Delete linked Kaggle runs first.",
            )

    bundle_path = _resolve_workspace_path(bundle_dir)
    try:
        deleted = delete_experiment_batch(bundle_path, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"deleted": deleted}


@app.post("/experiments/batches/{batch_id:path}/import")
def import_experiment_batch_endpoint(
    batch_id: str,
    request: ImportExperimentBatchRequest = Body(default_factory=ImportExperimentBatchRequest),
) -> dict:
    from nodes.batch_experiment_node import import_experiment_batch
    from nodes.experiment_runner_node import run_experiment_bundle

    bundle_path = _resolve_workspace_path(request.bundle_dir)
    try:
        imported = import_experiment_batch(bundle_path, batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        _raise_pipeline_http_error(exc)

    batch_record = imported["batch"]
    run_result = None
    effective_backend = request.backend or batch_record.get("backend") or "export_only"
    if request.run_after_import and imported["jobs"] and effective_backend != "export_only":
        effective_wait = (
            False
            if (request.wait is None and effective_backend == "kaggle")
            else bool(True if request.wait is None else request.wait)
        )
        run_kwargs: dict = {
            "out_dir": bundle_path,
            "kaggle_user": request.kaggle_user,
            "slug": request.kaggle_slug,
            "token": request.kaggle_token,
        }
        if effective_backend == "kaggle":
            run_kwargs["wait"] = effective_wait
        try:
            run_result = run_experiment_bundle(
                imported["runner_script"],
                effective_backend,
                **run_kwargs,
            )
        except Exception as exc:
            _raise_pipeline_http_error(exc)
        if effective_backend == "kaggle":
            _record_experiment_kaggle_session(
                request.run_id,
                run_result,
                bundle_dir=bundle_path,
                source_batch_id=batch_id,
                source_model=batch_record.get("model"),
                source_kind=batch_record.get("kind") or "experiment_build",
                run_mode=str(batch_record.get("run_mode") or "real"),
            )

    return {
        "batch": batch_record,
        "runner_script": _to_workspace_relative(Path(imported["runner_script"])),
        "jobs": imported["jobs"],
        "failed_items": imported["failed_items"],
        "run": run_result,
    }


def main():
    parser = argparse.ArgumentParser(description="Search OpenAlex with explicit paper filters.")
    parser.add_argument("query", nargs="?", help="Topic keywords.")
    parser.add_argument("--field", choices=TOPIC_QUERIES, help="Research field.")
    parser.add_argument("--topic", help="Task or method to search within the selected field.")
    venue_filter = parser.add_mutually_exclusive_group()
    venue_filter.add_argument("--conference", help="Conference name or acronym.")
    venue_filter.add_argument("--journal", help="Full journal name or OpenAlex source ID.")
    parser.add_argument(
        "--start-year", type=int,
        help="First publication year to include (defaults to the last 5 years when no year bound is given).",
    )
    parser.add_argument("--end-year", type=int, help="Last publication year to include.")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum number of papers to return (default: 10).")
    parser.add_argument("--parse-pdfs", action="store_true", help="Save Docling outputs for the selected papers.")
    analysis_mode = parser.add_mutually_exclusive_group()
    analysis_mode.add_argument("--analyze-manifest", type=Path, help="Analyze the papers in an existing Docling manifest.")
    analysis_mode.add_argument(
        "--plan-analysis", type=Path, nargs="+", metavar="REPORT",
        help="Shortlist experiments from saved analysis reports with contribution links.",
    )
    analysis_mode.add_argument(
        "--probe", type=Path, metavar="SCRIPT",
        help="Run or export a workload probe script.",
    )
    analysis_mode.add_argument(
        "--probe-batch", type=Path, nargs="+", metavar="SCRIPT",
        help="Run or export multiple workload probe scripts in a single batch.",
    )
    analysis_mode.add_argument(
        "--import-probe", type=Path, metavar="PROBE_JSON",
        help="Merge a saved workload probe JSON into an analysis report (requires --into).",
    )
    analysis_mode.add_argument(
        "--generate-probe", type=Path, metavar="REPORT_JSON",
        help="Generate a workload probe script from a saved analysis report.",
    )
    analysis_mode.add_argument(
        "--list-experiments", type=Path, metavar="REPORT_JSON",
        help="List candidate experiments from a saved analysis report.",
    )
    analysis_mode.add_argument(
        "--build-experiments", type=Path, metavar="REPORT_JSON",
        help="Build (and optionally run) a subset of experiments from a saved analysis report.",
    )
    analysis_mode.add_argument(
        "--repair-experiments", type=Path, metavar="BUNDLE_DIR",
        help="Repair failed experiment scripts in an existing bundle from an experiments_report.json.",
    )
    parser.add_argument(
        "--probe-backend", choices=("kaggle", "local", "export_only"), default="export_only",
        help="Workload probe backend (default: export_only).",
    )
    parser.add_argument("--kaggle-user", help="Kaggle username for the kaggle probe backend.")
    parser.add_argument("--kaggle-slug", help="Kaggle kernel slug (or user/slug) for the kaggle probe backend.")
    parser.add_argument("--kaggle-token", help="Optional Kaggle API token (prefer KAGGLE_API_TOKEN or KAGGLE_API_KEY env).")
    parser.add_argument(
        "--probe-out", type=Path, default=Path("probe_output"), metavar="DIR",
        help="Output directory for workload probe artifacts (default: probe_output).",
    )
    parser.add_argument(
        "--parallel-single-gpu", action="store_true",
        help="With --probe-batch, run up to 2 single-GPU jobs concurrently when >= 2 GPUs are available.",
    )
    parser.add_argument("--into", type=Path, metavar="REPORT_JSON", help="Target analysis report JSON for --import-probe.")
    parser.add_argument("--experiment-id", help="Target experiment ID for --generate-probe.")
    parser.add_argument(
        "--experiment-ids", nargs="+", metavar="EXP_ID",
        help="Ordered subset of experiment IDs to build and run.",
    )
    parser.add_argument(
        "--optimize-order", action="store_true",
        help="Optimize parallel job order by estimated duration (LPT) instead of strict input order.",
    )
    parser.add_argument(
        "--max-parallel-gpus", type=int, default=2,
        help="Max GPUs to use in parallel in run_experiments.py (default: 2).",
    )
    parser.add_argument(
        "--experiments-out", type=Path, default=Path("experiments_bundle"), metavar="DIR",
        help="Output directory for experiment scripts and unified runner.",
    )
    parser.add_argument(
        "--from-report", type=Path, metavar="REPORT_JSON",
        help="Path to experiments_report.json for --repair-experiments.",
    )
    parser.add_argument(
        "--repair-all-in-runner", action="store_true",
        help="With --repair-experiments, include all manifest jobs in rebuilt run_experiments.py (not only failed ones).",
    )
    parser.add_argument("--probe-epochs", type=int, default=1, help="Epochs for --generate-probe (default: 1).")
    parser.add_argument("--probe-max-steps", type=int, default=20, help="Max steps per arm for --generate-probe (default: 20).")
    parser.add_argument(
        "--resume", action="store_true",
        help="With --analyze-manifest, skip papers whose analysis JSON already exists.",
    )
    parser.add_argument(
        "--model",
        help="Override LLM model name (e.g. gemini-4-helium, gpt-4.1, o4-mini). Defaults to ANALYSIS_MODEL / CODEGEN_MODEL env or gemini-4-helium.",
    )
    parser.add_argument("--output-dir", type=Path, default=PDF_RUNS_DIR, help="Directory for Docling outputs.")
    args = parser.parse_args()

    if args.probe is not None:
        from nodes.workload_probe_node import run_probe
        from tools.kaggle_mcp import KaggleMCPError

        try:
            probe = run_probe(
                args.probe,
                args.probe_backend,
                out_dir=args.probe_out,
                kaggle_user=args.kaggle_user,
                slug=args.kaggle_slug,
                token=args.kaggle_token,
            )
        except (OSError, ValueError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(probe, ensure_ascii=False, indent=2))
        return

    if args.probe_batch is not None:
        from nodes.workload_probe_node import run_batch_probe
        from tools.kaggle_mcp import KaggleMCPError

        try:
            batch_probe = run_batch_probe(
                args.probe_batch,
                args.probe_backend,
                out_dir=args.probe_out,
                parallel_single_gpu=args.parallel_single_gpu,
                kaggle_user=args.kaggle_user,
                slug=args.kaggle_slug,
                token=args.kaggle_token,
            )
        except (OSError, ValueError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(batch_probe, ensure_ascii=False, indent=2))
        return

    if args.import_probe is not None:
        if args.into is None:
            parser.error("--import-probe requires --into REPORT_JSON")
        from nodes.workload_probe_node import apply_probe_to_report

        try:
            probe = json.loads(args.import_probe.read_text(encoding="utf-8"))
            report = json.loads(args.into.read_text(encoding="utf-8"))
            updated = apply_probe_to_report(report, probe)
            args.into.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({"updated_report": str(args.into), "probe_status": probe.get("status")}, indent=2))
        return

    if args.generate_probe is not None:
        from nodes.probe_codegen_node import generate_probe_script

        try:
            report = json.loads(args.generate_probe.read_text(encoding="utf-8"))
            out_path = args.probe_out
            if out_path.suffix != ".py":
                out_path = out_path / f"probe_{args.generate_probe.stem}.py"
            result = generate_probe_script(
                report,
                out_path=out_path,
                experiment_id=args.experiment_id,
                epochs=args.probe_epochs,
                max_steps=args.probe_max_steps,
                model_name=args.model,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.list_experiments is not None:
        from nodes.experiment_runner_node import list_paper_experiments

        try:
            report = json.loads(args.list_experiments.read_text(encoding="utf-8"))
            experiments = list_paper_experiments(report)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(experiments, ensure_ascii=False, indent=2))
        return

    if args.build_experiments is not None:
        from nodes.experiment_runner_node import build_paper_experiment_bundle, run_experiment_bundle
        from tools.kaggle_mcp import KaggleMCPError

        try:
            report = json.loads(args.build_experiments.read_text(encoding="utf-8"))
            manifest = build_paper_experiment_bundle(
                report,
                experiment_ids=args.experiment_ids,
                out_dir=args.experiments_out,
                max_parallel_gpus=args.max_parallel_gpus,
                optimize_order=args.optimize_order,
                model_name=args.model,
            )
            payload = {"manifest": manifest}
            if args.probe_backend in ("local", "kaggle"):
                payload["execution"] = run_experiment_bundle(
                    manifest["runner_script"],
                    args.probe_backend,
                    out_dir=args.experiments_out,
                    kaggle_user=args.kaggle_user,
                    slug=args.kaggle_slug,
                    token=args.kaggle_token,
                )
        except (OSError, ValueError, json.JSONDecodeError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if args.repair_experiments is not None:
        if args.from_report is None:
            parser.error("--repair-experiments requires --from-report REPORT_JSON")
        from nodes.experiment_runner_node import repair_experiment_bundle, run_experiment_bundle
        from tools.kaggle_mcp import KaggleMCPError

        try:
            repair_summary = repair_experiment_bundle(
                args.repair_experiments,
                args.from_report,
                only_failed=not args.repair_all_in_runner,
                model_name=args.model,
            )
            payload = {"repair": repair_summary}
            if args.probe_backend in ("local", "kaggle") and repair_summary["repaired_experiment_ids"]:
                payload["run"] = run_experiment_bundle(
                    repair_summary["runner_script"],
                    args.probe_backend,
                    out_dir=args.repair_experiments,
                    kaggle_user=args.kaggle_user,
                    slug=args.kaggle_slug,
                    token=args.kaggle_token,
                )
        except (OSError, ValueError, json.JSONDecodeError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if args.plan_analysis is not None:
        from nodes.reproduction_plan_node import reproduction_plan, rerank_plans

        plans = []
        for path in args.plan_analysis:
            try:
                plans.append(reproduction_plan(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError) as exc:
                parser.error(f"{path}: {exc}")
        print(json.dumps({"ranked_papers": rerank_plans(plans), "plans": plans}, ensure_ascii=False, indent=2))
        return

    if args.analyze_manifest is not None:
        from nodes.analysis_node import GeminiUnavailableError, analyze_manifest

        try:
            outputs = analyze_manifest(args.analyze_manifest, resume=args.resume, model_name=args.model)
        except GeminiUnavailableError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({"analyses": [str(path) for path in outputs]}, indent=2))
        return

    try:
        venue = None
        if args.conference is not None:
            venue = Venue(type="conference", name=args.conference)
        elif args.journal is not None:
            venue = Venue(type="journal", name=args.journal)
        request = PaperSearchInput(
            query=args.query, field=args.field, topic=args.topic, venue=venue, start_year=args.start_year,
            end_year=args.end_year, top_k=args.top_k,
        )
        result = paper_search_node(request)
    except (ValidationError, SearchArgumentError, VenueLookupError) as exc:
        parser.error(str(exc))
    except (URLError, TimeoutError) as exc:
        parser.exit(1, openalex_error_message(exc) + "\n")
    if args.parse_pdfs:
        from nodes.pdf_parse_node import parse_paper_pdfs

        run_label = request.query or (venue.name if venue else "run")
        if request.field is not None and request.topic is not None:
            run_label = f"{request.field}-{request.topic}"
        manifest = parse_paper_pdfs(result["papers"], args.output_dir, run_label=run_label)
        result = {**result, "pdf_parse_manifest": str(manifest)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
