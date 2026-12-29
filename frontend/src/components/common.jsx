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
  no: 'pill-slate',
  false: 'pill-slate',
  does_not_fit: 'pill-red',
  error: 'pill-red',
  env_error: 'pill-red',
  oom: 'pill-red',
  failed: 'pill-red',
};

export function StatusPill({ status, label }) {
  const normalized = String(status ?? 'unknown').toLowerCase().trim();
  const variant = STATUS_CLASS_MAP[normalized] || 'pill-slate';
  const text = label ?? String(status ?? 'unknown');
  return <span className={`pill ${variant}`}>{text}</span>;
}

export const PRESET_MODELS = [
  { value: '', label: 'Default' },
  { value: 'gemini-4-helium', label: 'gemini-4-helium' },
  { value: 'gemini-4-hydrogen', label: 'gemini-4-hydrogen' },
  { value: 'gpt-4.1-mini', label: 'gpt-4.1-mini' },
  { value: 'gpt-4.1', label: 'gpt-4.1' },
  { value: 'o4-mini', label: 'o4-mini' },
  { value: '__custom__', label: 'Custom model...' },
];

export function ModelSelector({
  value,
  customValue,
  onChange,
  onCustomChange,
  id = 'model-select',
  label = 'AI Model',
}) {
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
          placeholder="e.g. gemini-2.5-pro or claude-sonnet-4"
          value={customValue}
          onChange={(e) => onCustomChange(e.target.value)}
        />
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

export function KaggleFields({ backend, token, onTokenChange }) {
  if (backend !== 'kaggle') return null;
  return (
    <div className="subpanel">
      <div className="field-group">
        <label>Kaggle API Key</label>
        <input
          type="password"
          placeholder="KGAT_... (optional, uses .env)"
          value={token}
          onChange={(e) => onTokenChange(e.target.value)}
        />
      </div>
    </div>
  );
}

export function JsonPreview({ title, data }) {
  if (!data) return null;
  return (
    <div className="code-block-shell mt-sm">
      <div className="code-header">
        <div className="code-dots" aria-hidden="true">
          <span className="code-dot code-dot-red" />
          <span className="code-dot code-dot-amber" />
          <span className="code-dot code-dot-green" />
        </div>
        <span className="code-title">{title || 'output.json'}</span>
      </div>
      <pre className="code-block">{JSON.stringify(data, null, 2)}</pre>
    </div>
  );
}
