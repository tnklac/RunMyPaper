"""Async Batch API analysis for OpenAI and Google Gemini."""

from __future__ import annotations

import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from nodes.analysis_node import (
    ANALYSIS_SYSTEM_PROMPT,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_TIMEOUT,
    PaperAnalysis,
    finalize_paper_analysis,
    prepare_paper_analysis_input,
)
from tools.llm_client import is_openai_model, is_openai_reasoning_model, load_chat_model, resolve_model_name

BATCH_STATE_FILENAME = "analysis_batches.json"

_OPENAI_STATUS_MAP = {
    "validating": "pending",
    "in_progress": "running",
    "finalizing": "running",
    "completed": "completed",
    "failed": "failed",
    "expired": "expired",
    "cancelling": "running",
    "cancelled": "cancelled",
}

_GEMINI_STATUS_MAP = {
    "JOB_STATE_UNSPECIFIED": "pending",
    "JOB_STATE_QUEUED": "pending",
    "JOB_STATE_PENDING": "pending",
    "JOB_STATE_RUNNING": "running",
    "JOB_STATE_SUCCEEDED": "completed",
    "JOB_STATE_FAILED": "failed",
    "JOB_STATE_CANCELLING": "running",
    "JOB_STATE_CANCELLED": "cancelled",
    "JOB_STATE_EXPIRED": "expired",
    "JOB_STATE_PAUSED": "pending",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _batches_file(manifest_path: Path) -> Path:
    return manifest_path.parent / BATCH_STATE_FILENAME


def list_analysis_batches(manifest_path: Path) -> list[dict]:
    path = _batches_file(manifest_path)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _save_analysis_batches(manifest_path: Path, records: list[dict]) -> None:
    _batches_file(manifest_path).write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _upsert_batch_record(manifest_path: Path, record: dict) -> dict:
    records = list_analysis_batches(manifest_path)
    batch_id = record["batch_id"]
    updated = [item for item in records if item.get("batch_id") != batch_id]
    updated.insert(0, record)
    _save_analysis_batches(manifest_path, updated)
    return record


def _find_batch_record(manifest_path: Path, batch_id: str) -> dict:
    for item in list_analysis_batches(manifest_path):
        if item.get("batch_id") == batch_id:
            return item
    raise ValueError(f"Analysis batch not found: {batch_id}")


_ACTIVE_BATCH_STATUSES = {
    "queued", "queue", "pending", "waiting", "running",
    "in_progress", "validating", "finalizing", "submitted",
}


def delete_analysis_batch(manifest_path: Path, batch_id: str) -> dict:
    record = _find_batch_record(manifest_path, batch_id)
    status = str(record.get("status") or "").lower().strip()
    if status in _ACTIVE_BATCH_STATUSES:
        raise RuntimeError(f"Cannot delete active analysis batch {batch_id} (status={status}).")
    remaining = [item for item in list_analysis_batches(manifest_path) if item.get("batch_id") != batch_id]
    _save_analysis_batches(manifest_path, remaining)
    return record


def _get_openai_client():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for OpenAI Batch API.")
    import openai

    return openai.OpenAI(api_key=api_key)


def _get_gemini_client():
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY (or GEMINI_API_KEY) is required for Gemini Batch API.")
    from google import genai

    return genai.Client(api_key=api_key)


def _normalize_gemini_state(raw_state) -> str:
    if raw_state is None:
        return "pending"
    text = getattr(raw_state, "name", None) or str(raw_state)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return _GEMINI_STATUS_MAP.get(text, text.lower())


def _extract_gemini_text(inlined_response) -> str | None:
    resp = getattr(inlined_response, "response", None)
    if resp is None and isinstance(inlined_response, dict):
        resp = inlined_response.get("response")
    if resp is None:
        return None
    text = getattr(resp, "text", None)
    if isinstance(text, str) and text.strip():
        return text
    candidates = getattr(resp, "candidates", None)
    if candidates is None and isinstance(resp, dict):
        candidates = resp.get("candidates")
    if not candidates:
        return None
    first = candidates[0]
    content = getattr(first, "content", None) or (first.get("content") if isinstance(first, dict) else None)
    parts = getattr(content, "parts", None) or (content.get("parts") if isinstance(content, dict) else None) or []
    chunks = []
    for part in parts:
        part_text = getattr(part, "text", None) or (part.get("text") if isinstance(part, dict) else None)
        if part_text:
            chunks.append(part_text)
    joined = "".join(chunks).strip()
    return joined or None


def submit_analysis_batch(
    manifest_path: Path,
    *,
    resume: bool = False,
    model_name: str | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Submit all un-analyzed parsed papers in a manifest to OpenAI or Gemini Batch API."""
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    parsed_entries = [entry for entry in entries if entry.get("status") == "parsed"]
    if not parsed_entries:
        raise ValueError("No parsed papers found in manifest.")

    output_dir = manifest_path.parent / "analysis"
    output_dir.mkdir(exist_ok=True)

    target_items: list[tuple[dict, Path, dict]] = []
    skipped: list[str] = []
    for entry in parsed_entries:
        source = manifest_path.parent / entry["json"]
        output = output_dir / source.name
        if resume and output.is_file():
            skipped.append(source.name)
            continue
        prepared = prepare_paper_analysis_input(source)
        target_items.append((entry, source, prepared))

    if not target_items:
        raise ValueError("All parsed papers already have analysis reports (uncheck resume to re-run).")

    resolved_model = resolve_model_name(model_name, "ANALYSIS_MODEL", DEFAULT_GEMINI_MODEL)
    provider = "openai" if is_openai_model(resolved_model) else "gemini"

    paper_files = [
        {
            "id": entry.get("id"),
            "title": entry.get("title"),
            "json": entry["json"],
            "output_name": source.name,
        }
        for entry, source, _ in target_items
    ]

    if provider == "openai":
        from openai.lib._pydantic import to_strict_json_schema

        client = _get_openai_client()
        strict_schema = to_strict_json_schema(PaperAnalysis)
        lines = []
        for _, source, prepared in target_items:
            body: dict = {
                "model": resolved_model,
                "messages": [
                    {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
                    {"role": "user", "content": prepared["human_payload"]},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "PaperAnalysis",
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
                "custom_id": source.name,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }, ensure_ascii=False))

        jsonl_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        uploaded = client.files.create(
            file=("analysis_batch.jsonl", io.BytesIO(jsonl_bytes)),
            purpose="batch",
        )
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={"run_id": manifest_path.parent.name},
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
                        parts=[types.Part.from_text(text=prepared["human_payload"])],
                    )
                ],
                config=types.GenerateContentConfig(
                    system_instruction=ANALYSIS_SYSTEM_PROMPT,
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=PaperAnalysis,
                ),
            )
            for _, _, prepared in target_items
        ]
        batch = client.batches.create(
            model=resolved_model,
            src=inlined_requests,
            config=types.CreateBatchJobConfig(display_name=f"runmypaper-{manifest_path.parent.name}"),
        )
        batch_id = batch.name
        raw_status = getattr(batch, "state", None)
        status = _normalize_gemini_state(raw_status)
        extra = {}

    record = {
        "batch_id": batch_id,
        "provider": provider,
        "model": resolved_model,
        "status": status,
        "raw_status": str(raw_status),
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "paper_count": len(paper_files),
        "skipped_count": len(skipped),
        "paper_files": paper_files,
        "imported": False,
        "imported_count": 0,
        "error": None,
        **extra,
    }
    return _upsert_batch_record(manifest_path, record)


def check_analysis_batch(manifest_path: Path, batch_id: str) -> dict:
    """Refresh live status of a previously submitted OpenAI or Gemini batch job."""
    record = _find_batch_record(manifest_path, batch_id)
    provider = record["provider"]

    if provider == "openai":
        client = _get_openai_client()
        batch = client.batches.retrieve(batch_id)
        raw_status = getattr(batch, "status", "unknown")
        status = _OPENAI_STATUS_MAP.get(raw_status, str(raw_status))
        counts = getattr(batch, "request_counts", None)
        request_counts = {
            "total": getattr(counts, "total", record.get("paper_count", 0)) if counts else record.get("paper_count", 0),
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

    return _upsert_batch_record(manifest_path, record)


def import_analysis_batch(
    manifest_path: Path,
    batch_id: str,
    *,
    verify_artifacts: bool = True,
    extract_resources_pass: bool = True,
    skip_existing: bool = True,
    max_workers: int = 5,
) -> dict:
    """Download completed batch outputs and write finalized analysis JSON files."""
    record = check_analysis_batch(manifest_path, batch_id)
    if record["status"] != "completed":
        raise RuntimeError(
            f"Batch {batch_id} is not completed yet (status={record['status']})."
        )

    provider = record["provider"]
    paper_files = record.get("paper_files") or []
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
                failed_items.append({"output_name": cid, "error": str(err or "Missing response choices")})
                continue
            content_str = (choices[0].get("message") or {}).get("content")
            if not content_str:
                failed_items.append({"output_name": cid, "error": "Empty message content"})
                continue
            raw_outputs[cid] = content_str
    else:
        client = _get_gemini_client()
        batch = client.batches.get(name=batch_id)
        dest = getattr(batch, "dest", None)
        inlined_responses = getattr(dest, "inlined_responses", None) or []
        for idx, pf in enumerate(paper_files):
            out_name = pf["output_name"]
            if idx >= len(inlined_responses):
                failed_items.append({"output_name": out_name, "error": "Missing response in batch output"})
                continue
            item = inlined_responses[idx]
            item_err = getattr(item, "error", None)
            if item_err:
                failed_items.append({"output_name": out_name, "error": str(item_err)})
                continue
            text = _extract_gemini_text(item)
            if not text:
                failed_items.append({"output_name": out_name, "error": "Empty response text"})
                continue
            raw_outputs[out_name] = text

    output_dir = manifest_path.parent / "analysis"
    output_dir.mkdir(exist_ok=True)

    skipped_existing: list[Path] = []
    pending_files: list[dict] = []
    for pf in paper_files:
        out_name = pf["output_name"]
        dest_path = output_dir / out_name
        if skip_existing and dest_path.is_file():
            skipped_existing.append(dest_path)
            continue
        if out_name not in raw_outputs:
            continue
        pending_files.append(pf)

    model = None
    if extract_resources_pass and pending_files:
        try:
            model = load_chat_model(record["model"], timeout=DEFAULT_GEMINI_TIMEOUT, thinking_level="low")
        except Exception:
            model = None

    artifact_cache: dict[str, dict] = {}
    artifact_cache_lock = threading.Lock()
    written_map: dict[str, Path] = {}

    def _finalize_one(pf: dict) -> tuple[str, Path | None, str | None]:
        out_name = pf["output_name"]
        raw_json = raw_outputs[out_name]
        source = manifest_path.parent / pf["json"]
        try:
            analysis = PaperAnalysis.model_validate_json(raw_json)
            prepared = prepare_paper_analysis_input(source)
            report = finalize_paper_analysis(
                analysis,
                prepared,
                model=model,
                verify_artifacts=verify_artifacts,
                artifact_cache=artifact_cache,
                artifact_cache_lock=artifact_cache_lock,
            )
            report["paper_id"] = pf.get("id")
            report["title"] = pf.get("title")
            report["paper_title"] = pf.get("title")
            report["source_json"] = pf.get("json")
            dest_path = output_dir / out_name
            dest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return out_name, dest_path, None
        except Exception as exc:
            return out_name, None, str(exc)

    if pending_files:
        workers = max(1, min(max_workers, len(pending_files)))
        if workers == 1:
            results = [_finalize_one(pf) for pf in pending_files]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_finalize_one, pf) for pf in pending_files]
                for future in as_completed(futures):
                    results.append(future.result())
        for out_name, dest_path, err in results:
            if err is not None:
                failed_items.append({"output_name": out_name, "error": err})
            elif dest_path is not None:
                written_map[out_name] = dest_path

    # Preserve manifest order across both skipped-existing and newly written reports
    all_outputs: list[Path] = []
    skipped_set = {p.name for p in skipped_existing}
    for pf in paper_files:
        out_name = pf["output_name"]
        if out_name in skipped_set:
            all_outputs.append(output_dir / out_name)
        elif out_name in written_map:
            all_outputs.append(written_map[out_name])

    record.update({
        "imported": True,
        "imported_count": len(all_outputs),
        "newly_imported_count": len(written_map),
        "skipped_existing_count": len(skipped_existing),
        "failed_items": failed_items,
        "updated_at": _now_iso(),
    })
    _upsert_batch_record(manifest_path, record)
    return {
        "batch": record,
        "outputs": all_outputs,
        "failed_items": failed_items,
    }
