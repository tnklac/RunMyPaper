"""Async Batch API probe script generation for OpenAI and Google Gemini."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path

from nodes.analysis_node import DEFAULT_GEMINI_MODEL
from nodes.batch_analysis_node import (
    _GEMINI_STATUS_MAP,
    _OPENAI_STATUS_MAP,
    _extract_gemini_text,
    _get_gemini_client,
    _get_openai_client,
    _normalize_gemini_state,
)
from nodes.probe_codegen_node import (
    PROBE_SYSTEM_PROMPT,
    REPAIR_GUIDANCE,
    GeneratedProbeScript,
    _validate_python_syntax,
    append_repair_history,
    build_repair_payload,
    fetch_github_repo_context,
    save_script_meta,
    select_probe_target,
)
from tools.llm_client import is_openai_model, is_openai_reasoning_model, resolve_model_name

PROBE_BATCH_STATE_FILENAME = "probe_batches.json"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _batches_file(state_dir: Path) -> Path:
    return state_dir / PROBE_BATCH_STATE_FILENAME


def list_probe_codegen_batches(state_dir: Path) -> list[dict]:
    path = _batches_file(state_dir)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _save_probe_codegen_batches(state_dir: Path, records: list[dict]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    _batches_file(state_dir).write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _upsert_probe_batch_record(state_dir: Path, record: dict) -> dict:
    records = list_probe_codegen_batches(state_dir)
    batch_id = record["batch_id"]
    updated = [item for item in records if item.get("batch_id") != batch_id]
    updated.insert(0, record)
    _save_probe_codegen_batches(state_dir, updated)
    return record


def _find_probe_batch_record(state_dir: Path, batch_id: str) -> dict:
    for item in list_probe_codegen_batches(state_dir):
        if item.get("batch_id") == batch_id:
            return item
    raise ValueError(f"Probe batch not found: {batch_id}")


_ACTIVE_BATCH_STATUSES = {
    "queued", "queue", "pending", "waiting", "running",
    "in_progress", "validating", "finalizing", "submitted",
}


def delete_probe_codegen_batch(state_dir: Path, batch_id: str) -> dict:
    record = _find_probe_batch_record(state_dir, batch_id)
    status = str(record.get("status") or "").lower().strip()
    if status in _ACTIVE_BATCH_STATUSES:
        raise RuntimeError(f"Cannot delete active probe batch {batch_id} (status={status}).")
    remaining = [item for item in list_probe_codegen_batches(state_dir) if item.get("batch_id") != batch_id]
    _save_probe_codegen_batches(state_dir, remaining)
    return record


def submit_probe_codegen_batch(
    report_files: list[Path],
    *,
    out_dir: Path,
    state_dir: Path,
    run_id: str | None = None,
    epochs: int = 1,
    max_steps: int | None = 50,
    backend: str = "kaggle",
    parallel_single_gpu: bool = True,
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Submit probe script generation for multiple analysis reports to OpenAI or Gemini Batch API."""
    if not report_files:
        raise ValueError("No analysis reports provided.")

    prepared_items: list[dict] = []
    skipped: list[dict] = []
    repo_cache: dict[str, dict | None] = {}

    for idx, report_file in enumerate(report_files):
        try:
            report = json.loads(report_file.read_text(encoding="utf-8"))
            target = select_probe_target(report)
            code_url = target.get("code_url")
            repo_context = None
            if code_url:
                if code_url not in repo_cache:
                    repo_cache[code_url] = fetch_github_repo_context(code_url)
                repo_context = repo_cache[code_url]

            script_name = f"probe_{idx}_{report_file.stem}.py"
            save_script_meta(
                out_dir / "scripts" / script_name,
                paper_id=target.get("paper_id"),
                experiment_id=target.get("experiment_id"),
                code_url=code_url,
                repo_context=repo_context,
            )
            payload = {
                "target": target,
                "pilot_limits": {"epochs": epochs, "max_steps": max_steps},
                "repo_context": repo_context,
            }
            prepared_items.append({
                "script_name": script_name,
                "report_path": str(report_file),
                "paper_id": target.get("paper_id"),
                "experiment_id": target.get("experiment_id"),
                "code_url": code_url,
                "human_payload": json.dumps(payload, ensure_ascii=False),
            })
        except Exception as exc:
            skipped.append({"report_path": str(report_file), "reason": str(exc)})

    if not prepared_items:
        reasons = "; ".join(f"{s['report_path']}: {s['reason']}" for s in skipped)
        raise ValueError(f"Could not prepare any probe script targets ({reasons}).")

    resolved_model = resolve_model_name(model_name, "CODEGEN_MODEL", DEFAULT_GEMINI_MODEL)
    provider = "openai" if is_openai_model(resolved_model) else "gemini"

    if provider == "openai":
        from openai.lib._pydantic import to_strict_json_schema

        client = _get_openai_client()
        strict_schema = to_strict_json_schema(GeneratedProbeScript)
        lines = []
        for item in prepared_items:
            body: dict = {
                "model": resolved_model,
                "messages": [
                    {"role": "system", "content": PROBE_SYSTEM_PROMPT},
                    {"role": "user", "content": item["human_payload"]},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "GeneratedProbeScript",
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
                "custom_id": item["script_name"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }, ensure_ascii=False))

        jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        uploaded = client.files.create(
            file=("probe_codegen_batch.jsonl", io.BytesIO(jsonl_bytes)),
            purpose="batch",
        )
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"run_id": run_id or out_dir.name, "kind": "probe_codegen"},
        )
        batch_id = batch.id
        raw_status = getattr(batch, "status", "validating")
        status = _OPENAI_STATUS_MAP.get(raw_status, str(raw_status))
        extra = {"input_file_id": uploaded.id, "output_file_id": getattr(batch, "output_file_id", None)}
    else:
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
                    system_instruction=PROBE_SYSTEM_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=GeneratedProbeScript,
                ),
            )
            for item in prepared_items
        ]
        batch = client.batches.create(
            model=resolved_model,
            src=inlined_requests,
            config=types.CreateBatchJobConfig(display_name=f"runmypaper-probe-{run_id or out_dir.name}"),
        )
        batch_id = batch.name
        raw_status = getattr(batch, "state", None)
        status = _normalize_gemini_state(raw_status)
        extra = {}

    targets_meta = [
        {
            "script_name": item["script_name"],
            "report_path": item["report_path"],
            "paper_id": item["paper_id"],
            "experiment_id": item["experiment_id"],
            "code_url": item["code_url"],
        }
        for item in prepared_items
    ]

    record = {
        "batch_id": batch_id,
        "provider": provider,
        "model": resolved_model,
        "status": status,
        "raw_status": str(raw_status),
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "run_id": run_id,
        "out_dir": str(out_dir),
        "backend": backend,
        "epochs": epochs,
        "max_steps": max_steps,
        "parallel_single_gpu": parallel_single_gpu,
        "script_count": len(targets_meta),
        "skipped": skipped,
        "targets": targets_meta,
        "kind": "probe_codegen",
        "imported": False,
        "imported_count": 0,
        "error": None,
        **extra,
    }
    return _upsert_probe_batch_record(state_dir, record)


def submit_probe_repair_batch(
    failed_jobs: list[dict],
    *,
    out_dir: Path,
    state_dir: Path,
    run_id: str | None = None,
    backend: str = "kaggle",
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Submit repair requests for failed probe scripts to OpenAI or Gemini Batch API."""
    if not failed_jobs:
        raise ValueError("No failed probe jobs to repair.")

    prepared_items: list[dict] = []
    skipped: list[dict] = []
    for job in failed_jobs:
        sname = job.get("script")
        raw_path = job.get("script_path")
        if not sname or not raw_path:
            skipped.append({"script": sname, "reason": "Missing script path"})
            continue
        script_file = Path(raw_path)
        if not script_file.is_file():
            skipped.append({"script": sname, "reason": f"Script file not found: {script_file}"})
            continue
        existing_script = script_file.read_text(encoding="utf-8")
        tail_log = str(job.get("error") or "")[-4000:]
        repair_payload = build_repair_payload(script_file, existing_script, tail_log)
        append_repair_history(script_file, tail_log)
        prepared_items.append({
            "script_name": sname,
            "script_path": str(script_file),
            "job_id": job.get("job_id"),
            "human_payload": json.dumps(repair_payload, ensure_ascii=False),
        })

    if not prepared_items:
        reasons = "; ".join(f"{s.get('script')}: {s.get('reason')}" for s in skipped)
        raise ValueError(f"Could not prepare any failed probe scripts ({reasons}).")

    resolved_model = resolve_model_name(model_name, "CODEGEN_MODEL", DEFAULT_GEMINI_MODEL)
    provider = "openai" if is_openai_model(resolved_model) else "gemini"
    system_prompt = PROBE_SYSTEM_PROMPT + REPAIR_GUIDANCE

    if provider == "openai":
        from openai.lib._pydantic import to_strict_json_schema

        client = _get_openai_client()
        strict_schema = to_strict_json_schema(GeneratedProbeScript)
        lines = []
        for item in prepared_items:
            body: dict = {
                "model": resolved_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": item["human_payload"]},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "GeneratedProbeScript",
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
                "custom_id": item["script_name"],
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }, ensure_ascii=False))

        jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        uploaded = client.files.create(
            file=("probe_repair_batch.jsonl", io.BytesIO(jsonl_bytes)),
            purpose="batch",
        )
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"run_id": run_id or out_dir.name, "kind": "probe_repair"},
        )
        batch_id = batch.id
        raw_status = getattr(batch, "status", "validating")
        status = _OPENAI_STATUS_MAP.get(raw_status, str(raw_status))
        extra = {"input_file_id": uploaded.id, "output_file_id": getattr(batch, "output_file_id", None)}
    else:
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
                    response_schema=GeneratedProbeScript,
                ),
            )
            for item in prepared_items
        ]
        batch = client.batches.create(
            model=resolved_model,
            src=inlined_requests,
            config=types.CreateBatchJobConfig(display_name=f"runmypaper-probe-repair-{run_id or out_dir.name}"),
        )
        batch_id = batch.name
        raw_status = getattr(batch, "state", None)
        status = _normalize_gemini_state(raw_status)
        extra = {}

    targets_meta = [
        {
            "script_name": item["script_name"],
            "script_path": item["script_path"],
            "job_id": item["job_id"],
        }
        for item in prepared_items
    ]
    record = {
        "batch_id": batch_id,
        "provider": provider,
        "model": resolved_model,
        "status": status,
        "raw_status": str(raw_status),
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "run_id": run_id,
        "out_dir": str(out_dir),
        "backend": backend,
        "parallel_single_gpu": True,
        "script_count": len(targets_meta),
        "skipped": skipped,
        "targets": targets_meta,
        "kind": "probe_repair",
        "imported": False,
        "imported_count": 0,
        "error": None,
        **extra,
    }
    return _upsert_probe_batch_record(state_dir, record)


def check_probe_codegen_batch(state_dir: Path, batch_id: str) -> dict:
    """Refresh live status of a probe codegen batch job."""
    record = _find_probe_batch_record(state_dir, batch_id)
    provider = record["provider"]

    if provider == "openai":
        client = _get_openai_client()
        batch = client.batches.retrieve(batch_id)
        raw_status = getattr(batch, "status", "unknown")
        status = _OPENAI_STATUS_MAP.get(raw_status, str(raw_status))
        counts = getattr(batch, "request_counts", None)
        request_counts = {
            "total": getattr(counts, "total", record.get("script_count", 0)) if counts else record.get("script_count", 0),
            "completed": getattr(counts, "completed", 0) if counts else 0,
            "failed": getattr(counts, "failed", 0) if counts else 0,
        }
        record.update({
            "status": status,
            "raw_status": str(raw_status),
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "request_counts": request_counts,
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

    return _upsert_probe_batch_record(state_dir, record)


def import_probe_codegen_batch(state_dir: Path, batch_id: str) -> dict:
    """Download completed probe scripts, syntax-check them, and save to <out_dir>/scripts/."""
    record = check_probe_codegen_batch(state_dir, batch_id)
    if record["status"] != "completed":
        raise RuntimeError(
            f"Probe batch {batch_id} is not completed yet (status={record['status']})."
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
                failed_items.append({"script_name": cid, "error": str(err or "Missing response choices")})
                continue
            content_str = (choices[0].get("message") or {}).get("content")
            if not content_str:
                failed_items.append({"script_name": cid, "error": "Empty message content"})
                continue
            raw_outputs[cid] = content_str
    else:
        client = _get_gemini_client()
        batch = client.batches.get(name=batch_id)
        dest = getattr(batch, "dest", None)
        inlined_responses = getattr(dest, "inlined_responses", None) or []
        for idx, target in enumerate(targets):
            sname = target["script_name"]
            if idx >= len(inlined_responses):
                failed_items.append({"script_name": sname, "error": "Missing response in batch output"})
                continue
            item = inlined_responses[idx]
            item_err = getattr(item, "error", None)
            if item_err:
                failed_items.append({"script_name": sname, "error": str(item_err)})
                continue
            text = _extract_gemini_text(item)
            if not text:
                failed_items.append({"script_name": sname, "error": "Empty response text"})
                continue
            raw_outputs[sname] = text

    out_dir = Path(record["out_dir"])
    scripts_dir = out_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    generated_meta: list[dict] = []
    for target in targets:
        sname = target["script_name"]
        raw_json = raw_outputs.get(sname)
        if not raw_json:
            continue
        dest = scripts_dir / sname
        try:
            generated = GeneratedProbeScript.model_validate_json(raw_json)
            _validate_python_syntax(generated.script, str(dest))
            dest.write_text(generated.script, encoding="utf-8")
            written.append(dest)
            generated_meta.append({
                "script_path": str(dest),
                "paper_id": target.get("paper_id"),
                "experiment_id": target.get("experiment_id"),
                "code_url": target.get("code_url"),
                "assumptions": generated.assumptions,
                "upstream_risks": generated.upstream_risks,
            })
        except Exception as exc:
            failed_items.append({"script_name": sname, "error": str(exc)})

    record.update({
        "imported": True,
        "imported_count": len(written),
        "failed_items": failed_items,
        "updated_at": _now_iso(),
    })
    _upsert_probe_batch_record(state_dir, record)
    return {
        "batch": record,
        "script_paths": written,
        "generated": generated_meta,
        "failed_items": failed_items,
    }
