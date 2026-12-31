import React from 'react';

const STATUS_CLASS_MAP = {
  fits: 'pill-green',
  parsed: 'pill-green',
  complete: 'pill-green',
  completed: 'pill-green',
  success: 'pill-green',
  passed: 'pill-green',
  ok: 'pill-green',
  yes: 'pill-green',
  true: 'pill-green',
  likely_fits: 'pill-amber',
  partial: 'pill-amber',
  running: 'pill-amber',
  queued: 'pill-amber',
  pending: 'pill-amber',
  timeout: 'pill-amber',
  unknown: 'pill-slate',
  export_only: 'pill-slate',
  skipped: 'pill-slate',
  cancelled: 'pill-slate',
  canceled: 'pill-slate',
  cancel_acknowledged: 'pill-slate',
  no: 'pill-slate',
  false: 'pill-slate',
  does_not_fit: 'pill-red',
  error: 'pill-red',
  env_error: 'pill-red',
  oom: 'pill-red',
  failed: 'pill-red',
};

export function extractStatusString(val, fallback = 'queued') {
  if (!val) return fallback;
  if (typeof val === 'string') return val;
  if (typeof val === 'object') {
    return extractStatusString(
      val.status || val.state || val.session?.status || val.session?.state,
      fallback
    );
  }
  return String(val);
}

const ACTIVE_JOB_STATUSES = new Set([
  'queued',
  'queue',
  'pending',
  'waiting',
  'running',
  'in_progress',
  'validating',
  'finalizing',
  'submitted',
]);

export function isActiveJobStatus(status) {
  const clean = extractStatusString(status, '').toLowerCase().trim();
  return ACTIVE_JOB_STATUSES.has(clean);
}

const KAGGLE_STATUS_STORAGE_KEY = 'rmp-kaggle-statuses';

export function loadKaggleStatusCache(runId) {
  if (!runId) return {};
  try {
    const raw = JSON.parse(localStorage.getItem(KAGGLE_STATUS_STORAGE_KEY) || '{}');
    return raw && typeof raw[runId] === 'object' ? raw[runId] : {};
  } catch {
    return {};
  }
}

export function saveKaggleStatusCache(runId, updates) {
  if (!runId || !updates || typeof updates !== 'object') return;
  try {
    const raw = JSON.parse(localStorage.getItem(KAGGLE_STATUS_STORAGE_KEY) || '{}');
    const prev = raw && typeof raw[runId] === 'object' ? raw[runId] : {};
    raw[runId] = { ...prev, ...updates };
    localStorage.setItem(KAGGLE_STATUS_STORAGE_KEY, JSON.stringify(raw));
  } catch {
    // ignore storage quota errors
  }
}

export function removeKaggleStatusCache(runId, ref) {
  if (!runId || !ref) return;
  try {
    const raw = JSON.parse(localStorage.getItem(KAGGLE_STATUS_STORAGE_KEY) || '{}');
    if (raw && typeof raw[runId] === 'object' && ref in raw[runId]) {
      delete raw[runId][ref];
      localStorage.setItem(KAGGLE_STATUS_STORAGE_KEY, JSON.stringify(raw));
    }
  } catch {
    // ignore
  }
}

export function StatusPill({ status, label }) {
  const clean = extractStatusString(status, 'unknown');
  const normalized = clean.toLowerCase().trim();
  const variant = STATUS_CLASS_MAP[normalized] || 'pill-slate';
  const text = label ?? clean;
  return <span className={`pill ${variant}`}>{text}</span>;
}

export const PRESET_MODELS = [
  { value: '', label: 'Default' },
  { value: 'gemini-4-helium', label: 'gemini-4-helium' },
  { value: 'gemini-4-hydrogen', label: 'gemini-4-hydrogen' },
  { value: 'gpt-5.4-mini', label: 'gpt-5.4-mini' },
  { value: 'gpt-4.1-mini', label: 'gpt-4.1-mini' },
  { value: 'gpt-4.1', label: 'gpt-4.1' },
  { value: 'gpt-6-luna', label: 'gpt-6-luna' },
  { value: '__custom__', label: 'Custom model...' },
];

export const REASONING_EFFORT_OPTIONS = [
  { value: '', label: 'Default' },
  { value: 'none', label: 'None' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
];

export function supportsReasoningEffort(modelName) {
  const clean = String(modelName || '')
    .trim()
    .toLowerCase()
    .replace(/^(openai:|google:)/, '');
  if (!clean) return false;
  return (
    clean.startsWith('gpt-5') ||
    clean.startsWith('gpt-6') ||
    clean.startsWith('o1') ||
    clean.startsWith('o3') ||
    clean.startsWith('o4') ||
    clean.startsWith('gemini-2.5') ||
    clean.startsWith('gemini-3') ||
    clean.startsWith('gemini-4')
  );
}

export function ModelSelector({
  value,
  customValue,
  onChange,
  onCustomChange,
  reasoningValue = '',
  onReasoningChange,
  id = 'model-select',
  label = 'AI Model',
}) {
  const resolved = resolveModelValue(value, customValue);
  const showReasoning = Boolean(onReasoningChange) && supportsReasoningEffort(resolved);
  return (
    <div className="field-group">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
        {PRESET_MODELS.map((opt) => (
          <option key={opt.value || 'default'} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
      {value === '__custom__' && (
        <input
          type="text"
          className="mt-xs"
          placeholder="e.g. gpt-5.2 or gemini-2.5-pro"
          value={customValue}
          onChange={(e) => onCustomChange(e.target.value)}
        />
      )}
      {showReasoning && (
        <div className="field-group mt-xs">
          <label htmlFor={`${id}-reasoning`}>Reasoning</label>
          <select
            id={`${id}-reasoning`}
            value={reasoningValue}
            onChange={(e) => onReasoningChange(e.target.value)}
          >
            {REASONING_EFFORT_OPTIONS.map((opt) => (
              <option key={opt.value || 'default'} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      )}
    </div>
  );
}

export function resolveModelValue(value, customValue) {
  if (value === '__custom__') {
    const trimmed = customValue.trim();
    return trimmed || undefined;
  }
  return value || undefined;
}
