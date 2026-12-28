import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { JsonPreview, ModelSelector, StatusPill, resolveModelValue } from './common.jsx';

export default function ProbePanel({
  activeRunId = '',
  activeReportPath,
  availableReports = [],
  rankedPapers = [],
  kaggleToken = '',
  onKaggleTokenChange,
  onProbesImported,
}) {
  const [selectedReports, setSelectedReports] = useState(() => new Set(availableReports));
  const [backend, setBackend] = useState('kaggle');
  const [probeBudget, setProbeBudget] = useState('standard'); // 'quick' (20) | 'standard' (50)
  const [model, setModel] = useState('');
  const [customModel, setCustomModel] = useState('');
  const [runningProbe, setRunningProbe] = useState(false);
  const [repushing, setRepushing] = useState(false);
  const [probeResult, setProbeResult] = useState(null);

  // Check Kaggle Sessions
  const [sessionsOpen, setSessionsOpen] = useState(false);
  const [runSessions, setRunSessions] = useState([]);
  const [recentSessions, setRecentSessions] = useState([]);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [checkingKaggle, setCheckingKaggle] = useState(false);
  const [importingSessionRef, setImportingSessionRef] = useState('');
  const [kaggleSession, setKaggleSession] = useState(null);

  // Advanced: Import Probe JSON
  const [probeJsonPath, setProbeJsonPath] = useState('');
  const [importReportPath, setImportReportPath] = useState(activeReportPath || '');
  const [importing, setImporting] = useState(false);
  const [importResult, setImportResult] = useState(null);

  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  // Pre-check all analyzed reports when availableReports updates
  useEffect(() => {
    if (availableReports.length > 0) {
      setSelectedReports(new Set(availableReports));
    } else {
      setSelectedReports(new Set());
    }
  }, [availableReports]);

  const fetchRunSessions = async (runId) => {
    if (!runId) {
      setRunSessions([]);
      return;
    }
    try {
      const res = await api.getRunKaggleSessions(runId);
      const list = Array.isArray(res?.sessions) ? res.sessions : [];
      setRunSessions(list);
      if (list.length > 0) {
        setSessionsOpen(true);
      }
    } catch {
      // keep existing UI quiet on background session lookup
    }
  };

  useEffect(() => {
    setKaggleSession(null);
    fetchRunSessions(activeRunId);
  }, [activeRunId]);

  useEffect(() => {
    if (activeReportPath) {
      setImportReportPath((prev) => prev || activeReportPath);
    }
  }, [activeReportPath]);

  const toggleReport = (rp) => {
    setSelectedReports((prev) => {
      const next = new Set(prev);
      if (next.has(rp)) next.delete(rp);
      else next.add(rp);
      return next;
    });
  };

  const getPaperLabel = (rp) => {
    const match = rankedPapers.find((p) => p.report_path === rp);
    if (match?.title) return match.title;
    return rp.split('/').pop();
  };

  const handleRunAutoProbe = async (e) => {
    e.preventDefault();
    const reportPaths = availableReports.filter((rp) => selectedReports.has(rp));
    if (reportPaths.length === 0) {
      setError('Select at least one analyzed paper to probe.');
      return;
    }
    setError('');
    setStatusMsg('');
    setRunningProbe(true);
    try {
      const payload = {
        report_paths: reportPaths,
        epochs: 1,
        max_steps: probeBudget === 'quick' ? 20 : 50,
        backend,
        parallel_single_gpu: true,
        wait: backend === 'kaggle' ? false : true,
      };
      if (activeRunId) payload.run_id = activeRunId;
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      if (kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.runAutoProbe(payload);
      setProbeResult(res);
      const genCount = Array.isArray(res?.generated) ? res.generated.length : reportPaths.length;
      const skipCount = Array.isArray(res?.skipped) ? res.skipped.length : 0;
      setStatusMsg(
        `Workload probe submitted (${genCount} script${genCount === 1 ? '' : 's'} bundled${
          skipCount > 0 ? `, ${skipCount} skipped` : ''
        }).`
      );
      if (activeRunId) {
        await fetchRunSessions(activeRunId);
        setSessionsOpen(true);
      }
    } catch (err) {
      setError(`Workload probe failed: ${err.message}`);
    } finally {
      setRunningProbe(false);
    }
  };

  const handleRepushLastBundle = async () => {
    setError('');
    setStatusMsg('');
    setRepushing(true);
    try {
      const payload = {};
      if (activeRunId) payload.run_id = activeRunId;
      if (kaggleToken && kaggleToken.trim()) payload.kaggle_token = kaggleToken.trim();
      const res = await api.repushProbeBundle(payload);
      setProbeResult({ repush: res });
      setStatusMsg(`Re-pushed saved bundle to Kaggle (${res.source || 'submitted'}) without re-running LLM.`);
      if (activeRunId) {
        const refreshed = await api.getRunKaggleSessions(activeRunId);
        setRunSessions(Array.isArray(refreshed?.sessions) ? refreshed.sessions : []);
      }
      setSessionsOpen(true);
    } catch (err) {
      setError(`Re-push failed: ${err.message}`);
    } finally {
      setRepushing(false);
    }
  };

  const handleLoadMySessions = async (e) => {
    if (e) e.preventDefault();
    setError('');
    setLoadingSessions(true);
    setSessionsOpen(true);
    try {
      const res = await api.listRecentKaggleSessions(kaggleToken);
      const list = Array.isArray(res?.sessions) ? res.sessions : [];
      setRecentSessions(list);
      if (list.length > 0) {
        await handleCheckSessionItem(list[0]);
      }
    } catch (err) {
      setError(`Failed to load Kaggle sessions: ${err.message}`);
    } finally {
      setLoadingSessions(false);
    }
  };

  const handleCheckSessionItem = async (item) => {
    setError('');
    setCheckingKaggle(true);
    try {
      const res = await api.getKaggleSession(item.user, item.slug, kaggleToken);
      setKaggleSession(res);
    } catch (err) {
      setError(`Kaggle session check failed: ${err.message}`);
    } finally {
      setCheckingKaggle(false);
    }
  };

  const handleImportSession = async (user, slug) => {
    if (!activeRunId) {
      setError('Select an active run before importing Kaggle session results.');
      return;
    }
    const ref = `${user}/${slug}`;
    setError('');
    setStatusMsg('');
    setImportingSessionRef(ref);
    try {
      const res = await api.importKaggleSession(user, slug, {
        run_id: activeRunId,
        token: kaggleToken && kaggleToken.trim() ? kaggleToken.trim() : undefined,
      });
      const count = res?.imported_count ?? 0;
      setStatusMsg(
        `Imported ${count} probe result${count === 1 ? '' : 's'} and updated Ranked Papers.`
      );
      await fetchRunSessions(activeRunId);
      if (onProbesImported) {
        onProbesImported();
      }
    } catch (err) {
      setError(`Import Kaggle session failed: ${err.message}`);
    } finally {
      setImportingSessionRef('');
    }
  };

  const handleImportProbe = async (e) => {
    e.preventDefault();
    setError('');
    setStatusMsg('');
    setImporting(true);
    try {
      const res = await api.importProbe({
        probe_path: probeJsonPath.trim(),
        report_path: importReportPath.trim(),
      });
      setImportResult(res);
      setStatusMsg('Imported probe metrics into analysis report.');
    } catch (err) {
      setError(`Import probe failed: ${err.message}`);
    } finally {
      setImporting(false);
    }
  };

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 04</div>
            <h2>Workload Prober</h2>
            <p className="muted">
              Automatically build 1 lightweight probe script per analyzed paper and run them together in 1 parallel GPU job.
            </p>
          </div>
        </div>

        {error && <div className="alert alert-error">{error}</div>}
        {statusMsg && <div className="alert alert-success">{statusMsg}</div>}

        <form onSubmit={handleRunAutoProbe} className="form-stack">
          <div>
            <div className="row-between mb-xs">
              <label className="field-label-inline">
                Analyzed Papers ({selectedReports.size}/{availableReports.length} selected)
              </label>
              <div className="row-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setSelectedReports(new Set(availableReports))}
                >
                  All
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setSelectedReports(new Set())}
                >
                  None
                </button>
              </div>
            </div>

            {availableReports.length === 0 ? (
              <p className="muted">No analyzed reports available yet.</p>
            ) : (
              <div className="probe-chip-grid">
                {availableReports.map((rp) => {
                  const checked = selectedReports.has(rp);
                  return (
                    <label key={rp} className={`probe-chip ${checked ? 'selected' : ''}`}>
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleReport(rp)}
                      />
                      <span className="probe-chip-text" title={rp}>
                        {getPaperLabel(rp)}
                      </span>
                    </label>
                  );
                })}
              </div>
            )}
          </div>

          <div className="form-grid-3 align-end">
            <div className="field-group">
              <label htmlFor="probe-backend">Backend</label>
              <select
                id="probe-backend"
                value={backend}
                onChange={(e) => setBackend(e.target.value)}
              >
                <option value="kaggle">Kaggle 2&times;T4</option>
                <option value="export_only">Export Only</option>
                <option value="local">Local</option>
              </select>
            </div>
            <div className="field-group">
              <label htmlFor="probe-budget">Probe Budget</label>
              <select
                id="probe-budget"
                value={probeBudget}
                onChange={(e) => setProbeBudget(e.target.value)}
              >
                <option value="quick">Quick (~20 steps / batches)</option>
                <option value="standard">Standard (~50 steps / batches)</option>
              </select>
            </div>
            <ModelSelector
              id="probe-model-select"
              value={model}
              customValue={customModel}
              onChange={setModel}
              onCustomChange={setCustomModel}
            />
          </div>

          <div className="form-grid-2 align-end">
            <div className="field-group">
              <label htmlFor="probe-kaggle-key">Kaggle API Key</label>
              <input
                id="probe-kaggle-key"
                type="password"
                placeholder="KGAT_... (uses .env if blank)"
                value={kaggleToken}
                onChange={(e) => onKaggleTokenChange && onKaggleTokenChange(e.target.value)}
              />
            </div>
            <div className="row-actions">
              <button
                type="submit"
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={runningProbe || repushing || selectedReports.size === 0}
              >
                {runningProbe ? 'Running Workload Probe...' : 'Run Workload Probe'}
              </button>
              {backend === 'kaggle' && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={runningProbe || repushing}
                  onClick={handleRepushLastBundle}
                  title="Re-push the already generated run_batch_probe.py to Kaggle without calling LLM again"
                >
                  {repushing ? 'Re-pushing...' : 'Re-push Last Bundle'}
                </button>
              )}
            </div>
          </div>
        </form>

        {probeResult && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Workload Probe Output</div>
            {Array.isArray(probeResult.skipped) && probeResult.skipped.length > 0 && (
              <div className="mb-sm">
                <strong>Skipped:</strong>
                <ul className="plain-list">
                  {probeResult.skipped.map((s, i) => (
                    <li key={i}>
                      <span className="mono">{s.report_path?.split('/').pop()}</span>: {s.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            <JsonPreview title="Probe & Batch Details" data={probeResult} />
          </div>
        )}

        <div className="subpanel mt-md">
          <div className="row-between">
            <div>
              <div className="subpanel-title" style={{ marginBottom: 2 }}>
                Check Kaggle Sessions
              </div>
              <span className="muted-sm">
                Inspect recent Kaggle kernel runs &amp; logs using your Kaggle API Key above.
              </span>
            </div>
            {(sessionsOpen || runSessions.length > 0 || recentSessions.length > 0) && (
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSessionsOpen((v) => !v)}
              >
                {sessionsOpen ? 'Hide' : 'Show'}
              </button>
            )}
          </div>

          {sessionsOpen && runSessions.length > 0 && (
            <div className="mt-sm">
              <div className="subpanel-title" style={{ fontSize: '0.85rem' }}>
                Saved Sessions for This Run
              </div>
              <div className="panel-stack" style={{ gap: 10 }}>
                {runSessions.map((item) => {
                  const itemRef = item.ref || `${item.user}/${item.slug}`;
                  const isImportingThis = importingSessionRef === itemRef;
                  return (
                    <div key={itemRef} className="row-between">
                      <div>
                        <div className="row-actions" style={{ alignItems: 'center' }}>
                          <span className="mono">{itemRef}</span>
                          {item.imported && <StatusPill status="ok" label="imported" />}
                        </div>
                        {item.created_at && (
                          <div className="muted-sm">{item.created_at}</div>
                        )}
                      </div>
                      <div className="row-actions">
                        <button
                          type="button"
                          className="btn btn-sm btn-ghost"
                          disabled={checkingKaggle || Boolean(importingSessionRef)}
                          onClick={() => handleCheckSessionItem(item)}
                        >
                          Check
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-secondary"
                          disabled={!activeRunId || checkingKaggle || Boolean(importingSessionRef)}
                          onClick={() => handleImportSession(item.user, item.slug)}
                        >
                          {isImportingThis ? 'Importing...' : 'Download & Import'}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="mt-sm">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={loadingSessions || checkingKaggle}
              onClick={handleLoadMySessions}
            >
              {loadingSessions ? 'Loading...' : 'Load All My Kaggle Sessions'}
            </button>
          </div>

          {sessionsOpen && (
            <div className="mt-sm">
              {recentSessions.length > 0 && (
                <div className="panel-stack" style={{ gap: 10 }}>
                  {recentSessions.map((item) => (
                    <div key={item.ref} className="row-between">
                      <div>
                        <div>{item.title}</div>
                        <div className="muted-sm mono">{item.ref}</div>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        disabled={checkingKaggle}
                        onClick={() => handleCheckSessionItem(item)}
                      >
                        Inspect
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {kaggleSession && (
                <div className="subpanel mt-sm" style={{ background: 'var(--bg-input)' }}>
                  <div className="row-between mb-xs">
                    <span className="mono">
                      {kaggleSession.user}/{kaggleSession.slug}
                    </span>
                    <div className="row-actions" style={{ alignItems: 'center' }}>
                      <StatusPill
                        status={
                          typeof kaggleSession.status === 'string'
                            ? kaggleSession.status
                            : kaggleSession.status?.status || 'queued'
                        }
                      />
                      {activeRunId && (
                        <button
                          type="button"
                          className="btn btn-sm btn-secondary"
                          disabled={Boolean(importingSessionRef)}
                          onClick={() =>
                            handleImportSession(kaggleSession.user, kaggleSession.slug)
                          }
                        >
                          {importingSessionRef === `${kaggleSession.user}/${kaggleSession.slug}`
                            ? 'Importing...'
                            : 'Download & Import into Run'}
                        </button>
                      )}
                    </div>
                  </div>
                  {Array.isArray(kaggleSession.files) && kaggleSession.files.length > 0 && (
                    <div className="muted-sm mb-xs">
                      Files:{' '}
                      <span className="mono">
                        {kaggleSession.files
                          .map((f) => (typeof f === 'string' ? f : f?.fileName || f?.file_name))
                          .filter(Boolean)
                          .join(', ')}
                      </span>
                    </div>
                  )}
                  {kaggleSession.log_tail && <pre className="code-block">{kaggleSession.log_tail}</pre>}
                </div>
              )}
            </div>
          )}
        </div>

        <details className="advanced-details mt-md">
          <summary>Advanced: Import Probe JSON</summary>
          <form onSubmit={handleImportProbe} className="form-stack mt-sm">
            <div className="form-grid-2">
              <div className="field-group">
                <label>Probe Output JSON Path</label>
                <input
                  type="text"
                  placeholder="experiments/probes/auto_batch/probe_result.json"
                  value={probeJsonPath}
                  onChange={(e) => setProbeJsonPath(e.target.value)}
                  required
                />
              </div>
              <div className="field-group">
                <label>Target Analysis Report Path</label>
                <input
                  type="text"
                  list="probe-reports-datalist"
                  placeholder="parsed_papers/.../analysis/report.json"
                  value={importReportPath}
                  onChange={(e) => setImportReportPath(e.target.value)}
                  required
                />
                <datalist id="probe-reports-datalist">
                  {availableReports.map((rp) => (
                    <option key={rp} value={rp} />
                  ))}
                </datalist>
              </div>
            </div>
            <div className="form-actions">
              <button type="submit" className="btn btn-secondary btn-sm" disabled={importing}>
                {importing ? 'Importing...' : 'Import Probe'}
              </button>
            </div>
            <JsonPreview title="Import Result" data={importResult} />
          </form>
        </details>
      </div>
    </div>
  );
}
