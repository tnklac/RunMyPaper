"""Async Batch API experiment script generation & repair for OpenAI and Google Gemini."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path

from nodes.analysis_node import DEFAULT_GEMINI_MODEL
from nodes.batch_analysis_node import (
    _OPENAI_STATUS_MAP,
    _extract_gemini_text,
    _get_gemini_client,
    _get_openai_client,
    _normalize_gemini_state,
)
from nodes.experiment_runner_node import (
    EXPERIMENT_SYSTEM_PROMPT,
    GeneratedExperimentScript,
    _collect_job_error_log,
    build_optimized_experiment_runner,
    experiment_system_prompt,
    load_smoke_context,
    select_experiment_subset,
)
from nodes.probe_codegen_node import (
    REPAIR_GUIDANCE,
    _first_github_code_url,
    _validate_python_syntax,
    append_repair_history,
    build_repair_payload,
    fetch_github_repo_context,
    save_script_meta,
)
from nodes.reproduction_plan_node import reproduction_plan
from tools.llm_client import is_openai_model, is_openai_reasoning_model, resolve_model_name

EXPERIMENT_BATCH_STATE_FILENAME = "experiment_batches.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _batches_file(bundle_dir: Path) -> Path:
    return bundle_dir / EXPERIMENT_BATCH_STATE_FILENAME


def list_experiment_batches(bundle_dir: Path) -> list[dict]:
    path = _batches_file(bundle_dir)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _save_experiment_batches(bundle_dir: Path, records: list[dict]) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    _batches_file(bundle_dir).write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _upsert_experiment_batch_record(bundle_dir: Path, record: dict) -> dict:
    records = list_experiment_batches(bundle_dir)
    batch_id = record["batch_id"]
    updated = [item for item in records if item.get("batch_id") != batch_id]
    updated.insert(0, record)
    _save_experiment_batches(bundle_dir, updated)
    return record


def _find_experiment_batch_record(bundle_dir: Path, batch_id: str) -> dict:
    for item in list_experiment_batches(bundle_dir):
        if item.get("batch_id") == batch_id:
            return item
    raise ValueError(f"Experiment batch not found: {batch_id}")


_ACTIVE_BATCH_STATUSES = {
    "queued", "queue", "pending", "waiting", "running",
    "in_progress", "validating", "finalizing", "submitted",
}


def delete_experiment_batch(bundle_dir: Path, batch_id: str) -> dict:
    bundle_path = Path(bundle_dir)
    record = _find_experiment_batch_record(bundle_path, batch_id)
    status = str(record.get("status") or "").lower().strip()
    if status in _ACTIVE_BATCH_STATUSES:
        raise RuntimeError(f"Cannot delete active experiment batch {batch_id} (status={status}).")
    remaining = [item for item in list_experiment_batches(bundle_path) if item.get("batch_id") != batch_id]
    _save_experiment_batches(bundle_path, remaining)
    return record


def _submit_structured_batch(
    *,
    items: list[dict],
    system_prompt: str,
    resolved_model: str,
    display_name: str,
    metadata: dict,
    reasoning_effort: str | None = None,
) -> tuple[str, str, str, str, dict]:
    provider = "openai" if is_openai_model(resolved_model) else "gemini"
    if provider == "openai":
        from openai.lib._pydantic import to_strict_json_schema

        client = _get_openai_client()
        strict_schema = to_strict_json_schema(GeneratedExperimentScript)
        lines = []
        for item in items:
            body: dict = {
                "model": resolved_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": item["human_payload"]},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "GeneratedExperimentScript",
                        "strict": True,
                        "schema": strict_schema,
                    },
                },
            }
            if is_openai_reasoning_model(resolved_model):
                if reasoning_effort:
                    body["reasoning_effort"] = reasoning_effort
            else:
                body["temperature"] = 0
            lines.append(json.dumps({
                "custom_id": item["custom_id"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }, ensure_ascii=False))

        jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        uploaded = client.files.create(
            file=(f"{display_name}.jsonl", io.BytesIO(jsonl_bytes)),
            purpose="batch",
        )
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata=metadata,
        )
        raw_status = getattr(batch, "status", "validating")
        status = _OPENAI_STATUS_MAP.get(raw_status, str(raw_status))
        return provider, batch.id, status, str(raw_status), {
            "input_file_id": uploaded.id,
            "output_file_id": getattr(batch, "output_file_id", None),
        }

    from google.genai import types

    client = _get_gemini_client()
    inlined_requests = [
        types.InlinedRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=item["human_payload"])],
                )
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                response_mime_type="application/json",
                response_schema=GeneratedExperimentScript,
            ),
        )
        for item in items
    ]
    batch = client.batches.create(
        model=resolved_model,
        src=inlined_requests,
        config=types.CreateBatchJobConfig(display_name=display_name),
    )
    raw_status = getattr(batch, "state", None)
    status = _normalize_gemini_state(raw_status)
    return provider, batch.name, status, str(raw_status), {}


def submit_experiment_build_batch(
    report: dict,
    *,
    experiment_ids: list[str] | None = None,
    out_dir: Path | str,
    backend: str = "export_only",
    max_parallel_gpus: int = 2,
    per_job_timeout_sec: int = 3600,
    optimize_order: bool = False,
    run_mode: str = "real",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Submit experiment script generation for selected experiments to OpenAI or Gemini Batch API."""
    selected = select_experiment_subset(report, experiment_ids)
    plan = reproduction_plan(report)
    candidates_by_id = {c.get("experiment_id"): c for c in (plan.get("candidate_experiments") or [])}

    first_code_url = next((exp.get("code_url") for exp in selected if exp.get("code_url")), None)
    repo_context = fetch_github_repo_context(first_code_url) if first_code_url else None

    out_path = Path(out_dir)
    scripts_dir = out_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    items: list[dict] = []
    targets_meta: list[dict] = []
    for exp in selected:
        idx = exp["priority"]
        exp_id = exp["experiment_id"]
        chosen = candidates_by_id.get(exp_id) or {}
        code_url = _first_github_code_url(chosen) or exp.get("code_url")
        proposals = chosen.get("proposals") or []
        smoke_ctx = load_smoke_context(out_path, exp_id) if run_mode == "real" else None
        payload: dict = {
            "paper_id": report.get("paper_id") or plan.get("paper_id"),
            "title": report.get("title") or plan.get("title"),
            "experiment_id": exp_id,
            "experiment": chosen.get("experiment"),
            "run_mode": run_mode,
            "code_url": code_url,
            "proposal": proposals[0] if proposals else None,
            "required_runs": chosen.get("required_runs", []),
            "reproduction_scope": chosen.get("reproduction_scope"),
            "missing_information": chosen.get("missing_information", []),
            "repo_context": repo_context,
        }
        if smoke_ctx:
            payload["smoke_test_context"] = smoke_ctx
        script_name = f"{idx}_{exp_id}.py"
        save_script_meta(
            scripts_dir / script_name,
            paper_id=payload["paper_id"],
            experiment_id=exp_id,
            code_url=code_url,
            repo_context=repo_context,
            run_mode=run_mode,
            smoke_test_context=smoke_ctx,
        )
        items.append({
            "custom_id": exp_id,
            "human_payload": json.dumps(payload, ensure_ascii=False),
        })
        targets_meta.append({
            "experiment_id": exp_id,
            "script_name": script_name,
            "script_path": str(scripts_dir / script_name),
            "priority": idx,
            "gpu_requirement": int(exp.get("gpu_requirement", 1)),
            "estimated_minutes": exp.get("estimated_minutes"),
            "code_url": code_url,
        })

    resolved_model = resolve_model_name(model_name, "CODEGEN_MODEL", DEFAULT_GEMINI_MODEL)
    provider, batch_id, status, raw_status, extra = _submit_structured_batch(
        items=items,
        system_prompt=experiment_system_prompt(run_mode),
        resolved_model=resolved_model,
        display_name=f"runmypaper-exp-{run_mode}-{out_path.name}",
        metadata={"kind": "experiment_build", "run_mode": run_mode, "out_dir": out_path.name},
        reasoning_effort=reasoning_effort,
    )

    record = {
        "batch_id": batch_id,
        "kind": "experiment_build",
        "run_mode": run_mode,
        "provider": provider,
        "model": resolved_model,
        "status": status,
        "raw_status": raw_status,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "paper_id": report.get("paper_id") or plan.get("paper_id"),
        "title": report.get("title") or plan.get("title"),
        "out_dir": str(out_path),
        "backend": backend,
        "optimize_order": optimize_order,
        "max_parallel_gpus": max_parallel_gpus,
        "per_job_timeout_sec": per_job_timeout_sec,
        "script_count": len(targets_meta),
        "targets": targets_meta,
        "imported": False,
        "imported_count": 0,
        "error": None,
        **extra,
    }
    return _upsert_experiment_batch_record(out_path, record)


def submit_experiment_repair_batch(
    bundle_dir: Path | str,
    report_path: Path | str,
    *,
    experiment_ids: list[str] | None = None,
    only_failed: bool = True,
    backend: str = "export_only",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Submit repair requests for failed experiment jobs to OpenAI or Gemini Batch API."""
    bundle_path = Path(bundle_dir)
    manifest = json.loads((bundle_path / "bundle_manifest.json").read_text(encoding="utf-8"))
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))

    report_jobs = report.get("jobs") or []
    failed_jobs = [j for j in report_jobs if j.get("status") != "ok"]
    if experiment_ids:
        target_set = set(experiment_ids)
        failed_jobs = [j for j in failed_jobs if j.get("experiment_id") in target_set]
    if not failed_jobs:
        raise ValueError("No failed experiment jobs selected to repair.")

    manifest_by_id = {
        m["experiment_id"]: m
        for m in (manifest.get("jobs") or [])
        if isinstance(m, dict) and m.get("experiment_id")
    }

    items: list[dict] = []
    targets_meta: list[dict] = []
    for idx, job in enumerate(failed_jobs, start=1):
        exp_id = job.get("experiment_id")
        m_entry = manifest_by_id.get(exp_id) if exp_id else None
        if m_entry and m_entry.get("script_path"):
            script_path = Path(m_entry["script_path"])
        elif job.get("script"):
            script_path = bundle_path / "scripts" / job["script"]
        else:
            raise ValueError(f"Cannot locate script for failed job {exp_id!r}")
        existing_script = script_path.read_text(encoding="utf-8")
        tail_log = _collect_job_error_log(job)[-6000:]
        repair_payload = build_repair_payload(script_path, existing_script, tail_log)
        append_repair_history(script_path, tail_log)
        items.append({
            "custom_id": exp_id,
            "human_payload": json.dumps(repair_payload, ensure_ascii=False),
        })
        targets_meta.append({
            "experiment_id": exp_id,
            "script_name": script_path.name,
            "script_path": str(script_path),
            "priority": int(m_entry.get("priority", idx)) if m_entry else idx,
            "gpu_requirement": int(m_entry.get("gpu_requirement", 1)) if m_entry else 1,
            "estimated_minutes": m_entry.get("estimated_minutes") if m_entry else None,
            "code_url": m_entry.get("code_url") if m_entry else None,
        })

    resolved_model = resolve_model_name(model_name, "CODEGEN_MODEL", DEFAULT_GEMINI_MODEL)
    run_mode = str(manifest.get("run_mode") or "real")
    system_prompt = experiment_system_prompt(run_mode) + REPAIR_GUIDANCE
    provider, batch_id, status, raw_status, extra = _submit_structured_batch(
        items=items,
        system_prompt=system_prompt,
        resolved_model=resolved_model,
        display_name=f"runmypaper-exp-repair-{bundle_path.name}",
        metadata={"kind": "experiment_repair", "run_mode": run_mode, "out_dir": bundle_path.name},
        reasoning_effort=reasoning_effort,
    )

    record = {
        "batch_id": batch_id,
        "kind": "experiment_repair",
        "run_mode": run_mode,
        "provider": provider,
        "model": resolved_model,
        "status": status,
        "raw_status": raw_status,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "paper_id": manifest.get("paper_id"),
        "title": manifest.get("title"),
        "out_dir": str(bundle_path),
        "backend": backend,
        "only_failed": only_failed,
        "optimize_order": bool(manifest.get("optimize_order", False)),
        "max_parallel_gpus": int(manifest.get("max_parallel_gpus", 2)),
        "per_job_timeout_sec": 3600,
        "script_count": len(targets_meta),
        "targets": targets_meta,
        "imported": False,
        "imported_count": 0,
        "error": None,
        **extra,
    }
    return _upsert_experiment_batch_record(bundle_path, record)


def check_experiment_batch(bundle_dir: Path | str, batch_id: str) -> dict:
    """Refresh live status of an experiment codegen/repair batch job."""
    bundle_path = Path(bundle_dir)
    record = _find_experiment_batch_record(bundle_path, batch_id)
    provider = record["provider"]

    if provider == "openai":
        client = _get_openai_client()
        batch = client.batches.retrieve(batch_id)
        raw_status = getattr(batch, "status", "unknown")
        status = _OPENAI_STATUS_MAP.get(raw_status, str(raw_status))
        counts = getattr(batch, "request_counts", None)
        record.update({
            "status": status,
            "raw_status": str(raw_status),
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "request_counts": {
                "total": getattr(counts, "total", record.get("script_count", 0)) if counts else record.get("script_count", 0),
                "completed": getattr(counts, "completed", 0) if counts else 0,
                "failed": getattr(counts, "failed", 0) if counts else 0,
            },
            "updated_at": _now_iso(),
        })
    else:
        client = _get_gemini_client()
        batch = client.batches.get(name=batch_id)
        raw_status = getattr(batch, "state", None)
        status = _normalize_gemini_state(raw_status)
        err = getattr(batch, "error", None)
        record.update({
            "status": status,
            "raw_status": str(raw_status),
            "error": str(err) if err else None,
            "updated_at": _now_iso(),
        })

    return _upsert_experiment_batch_record(bundle_path, record)


def import_experiment_batch(bundle_dir: Path | str, batch_id: str) -> dict:
    """Download completed experiment scripts, syntax-check them, and rebuild run_experiments.py."""
    bundle_path = Path(bundle_dir)
    record = check_experiment_batch(bundle_path, batch_id)
    if record["status"] != "completed":
        raise RuntimeError(
            f"Experiment batch {batch_id} is not completed yet (status={record['status']})."
        )

    provider = record["provider"]
    targets = record.get("targets") or []
    raw_outputs: dict[str, str] = {}
    failed_items: list[dict] = []

    if provider == "openai":
        output_file_id = record.get("output_file_id")
        if not output_file_id:
            raise RuntimeError(f"OpenAI batch {batch_id} completed without an output_file_id.")
        client = _get_openai_client()
        content_resp = client.files.content(output_file_id)
        text = content_resp.text if hasattr(content_resp, "text") else content_resp.read().decode("utf-8")
        for line in text.splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cid = item.get("custom_id")
            err = item.get("error")
            body = (item.get("response") or {}).get("body") or {}
            choices = body.get("choices") or []
            if err or not choices:
                failed_items.append({"experiment_id": cid, "error": str(err or "Missing response choices")})
                continue
            content_str = (choices[0].get("message") or {}).get("content")
            if not content_str:
                failed_items.append({"experiment_id": cid, "error": "Empty message content"})
                continue
            raw_outputs[cid] = content_str
    else:
        client = _get_gemini_client()
        batch = client.batches.get(name=batch_id)
        dest = getattr(batch, "dest", None)
        inlined_responses = getattr(dest, "inlined_responses", None) or []
        for idx, target in enumerate(targets):
            exp_id = target["experiment_id"]
            if idx >= len(inlined_responses):
                failed_items.append({"experiment_id": exp_id, "error": "Missing response in batch output"})
                continue
            item = inlined_responses[idx]
            item_err = getattr(item, "error", None)
            if item_err:
                failed_items.append({"experiment_id": exp_id, "error": str(item_err)})
                continue
            text = _extract_gemini_text(item)
            if not text:
                failed_items.append({"experiment_id": exp_id, "error": "Empty response text"})
                continue
            raw_outputs[exp_id] = text

    runner_jobs: list[dict] = []
    manifest_jobs: list[dict] = []

    for target in targets:
        exp_id = target["experiment_id"]
        raw_json = raw_outputs.get(exp_id)
        if not raw_json:
            continue
        dest = Path(target["script_path"])
        try:
            generated = GeneratedExperimentScript.model_validate_json(raw_json)
            _validate_python_syntax(generated.script, str(dest))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(generated.script, encoding="utf-8")
            gpu_req = max(int(target.get("gpu_requirement", 1)), int(generated.gpu_requirement or 1))
            runner_jobs.append({
                "experiment_id": exp_id,
                "script_path": dest,
                "gpu_requirement": gpu_req,
                "estimated_minutes": target.get("estimated_minutes"),
                "priority": int(target.get("priority", 1)),
            })
            manifest_jobs.append({
                "experiment_id": exp_id,
                "script_path": str(dest),
                "priority": int(target.get("priority", 1)),
                "gpu_requirement": gpu_req,
                "estimated_minutes": target.get("estimated_minutes"),
                "code_url": target.get("code_url"),
                "assumptions": generated.assumptions,
                "upstream_risks": generated.upstream_risks,
            })
        except Exception as exc:
            failed_items.append({"experiment_id": exp_id, "error": str(exc)})

    runner_path = bundle_path / "run_experiments.py"
    if runner_jobs:
        runner_source = build_optimized_experiment_runner(
            runner_jobs,
            max_parallel_gpus=int(record.get("max_parallel_gpus", 2)),
            per_job_timeout_sec=int(record.get("per_job_timeout_sec", 3600)),
            optimize_order=bool(record.get("optimize_order", False)),
            paper_id=record.get("paper_id"),
        )
        _validate_python_syntax(runner_source, str(runner_path))
        runner_path.write_text(runner_source, encoding="utf-8")

        manifest_path = bundle_path / "bundle_manifest.json"
        if record.get("kind") == "experiment_repair" and manifest_path.is_file():
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            by_id = {m["experiment_id"]: m for m in (existing_manifest.get("jobs") or []) if isinstance(m, dict) and m.get("experiment_id")}
            for mj in manifest_jobs:
                by_id[mj["experiment_id"]] = mj
            existing_manifest["jobs"] = list(by_id.values())
            existing_manifest["runner_script"] = str(runner_path)
            manifest_data = existing_manifest
        else:
            manifest_data = {
                "paper_id": record.get("paper_id"),
                "title": record.get("title"),
                "runner_script": str(runner_path),
                "out_dir": str(bundle_path),
                "run_mode": record.get("run_mode", "real"),
                "optimize_order": bool(record.get("optimize_order", False)),
                "max_parallel_gpus": int(record.get("max_parallel_gpus", 2)),
                "selected_experiments": [j["experiment_id"] for j in manifest_jobs],
                "jobs": manifest_jobs,
            }
        manifest_path.write_text(json.dumps(manifest_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    record.update({
        "imported": True,
        "imported_count": len(manifest_jobs),
        "failed_items": failed_items,
        "updated_at": _now_iso(),
    })
    _upsert_experiment_batch_record(bundle_path, record)
    return {
        "batch": record,
        "runner_script": str(runner_path),
        "jobs": manifest_jobs,
        "failed_items": failed_items,
    }
