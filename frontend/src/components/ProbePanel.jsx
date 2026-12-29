import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { JsonPreview, ModelSelector, StatusPill, resolveModelValue } from './common.jsx';

export default function ProbePanel({
  activeRunId = '',
  activeReportPath,
  availableReports = [],
  rankedPapers = [],
  model = '',
  customModel = '',
  onModelChange,
  onCustomModelChange,
  kaggleToken = '',
  onKaggleTokenChange,
  onProbesImported,
}) {
  const [selectedReports, setSelectedReports] = useState(() => new Set(availableReports));
  const [backend, setBackend] = useState('kaggle');
  const [probeBudget, setProbeBudget] = useState('standard'); // 'quick' (20) | 'standard' (50)
  const [runningProbe, setRunningProbe] = useState(false);
  const [submittingBatch, setSubmittingBatch] = useState(false);
  const [probeBatches, setProbeBatches] = useState([]);
  const [busyBatchId, setBusyBatchId] = useState('');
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

  // Fix Failed Probes
  const [failedProbesData, setFailedProbesData] = useState(null);
  const [loadingFailedProbes, setLoadingFailedProbes] = useState(false);
  const [selectedFailedScripts, setSelectedFailedScripts] = useState(() => new Set());
  const [repairingProbes, setRepairingProbes] = useState(false);
  const [repairProbesResult, setRepairProbesResult] = useState(null);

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

  const fetchFailedProbes = async (runId = activeRunId, { quiet = false } = {}) => {
    setLoadingFailedProbes(true);
    try {
      const data = await api.getFailedProbes(runId || undefined);
      setFailedProbesData(data);
      const failed = Array.isArray(data?.failed_jobs) ? data.failed_jobs : [];
      setSelectedFailedScripts(new Set(failed.map((j) => j.script).filter(Boolean)));
    } catch (err) {
      if (!quiet) {
        setError(`Failed to load failed probes: ${err.message}`);
      }
    } finally {
      setLoadingFailedProbes(false);
    }
  };

  const fetchProbeBatches = async (runId = activeRunId) => {
    try {
      const res = await api.listProbeBatches(runId);
      setProbeBatches(Array.isArray(res?.batches) ? res.batches : []);
    } catch {
      // keep quiet if no probe batch file yet
    }
  };

  useEffect(() => {
    setKaggleSession(null);
    setRepairProbesResult(null);
    fetchRunSessions(activeRunId);
    fetchFailedProbes(activeRunId, { quiet: true });
    fetchProbeBatches(activeRunId);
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
      setError('Select at least one paper to test.');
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
        `GPU test submitted (${genCount} paper${genCount === 1 ? '' : 's'}${
          skipCount > 0 ? `, ${skipCount} skipped` : ''
        }).`
      );
      if (activeRunId) {
        await fetchRunSessions(activeRunId);
        setSessionsOpen(true);
      }
    } catch (err) {
      setError(`GPU test failed: ${err.message}`);
    } finally {
      setRunningProbe(false);
    }
  };

  const handleRunAutoProbeBatch = async () => {
    const reportPaths = availableReports.filter((rp) => selectedReports.has(rp));
    if (reportPaths.length === 0) {
      setError('Select at least one paper to test.');
      return;
    }
    setError('');
    setStatusMsg('');
    setSubmittingBatch(true);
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
      const res = await api.runAutoProbeBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} codegen job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? 0
        } paper(s).`
      );
      await fetchProbeBatches(activeRunId);
    } catch (err) {
      setError(`Batch codegen submit failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleCheckProbeBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      const res = await api.checkProbeBatch(batchId, activeRunId);
      setStatusMsg(`Probe batch ${batchId}: ${res?.batch?.status || 'unknown'}`);
      await fetchProbeBatches(activeRunId);
    } catch (err) {
      setError(`Batch status check failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  const handleImportProbeBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      const payload = {
        backend,
        run_after_import: true,
        wait: backend === 'kaggle' ? false : true,
      };
      if (activeRunId) payload.run_id = activeRunId;
      if (kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.importProbeBatch(batchId, payload);
      setProbeResult(res);
      const count = Array.isArray(res?.generated) ? res.generated.length : 0;
      setStatusMsg(
        `Imported ${count} probe script${count === 1 ? '' : 's'}${
          res?.probe_run ? ` and submitted to ${backend}.` : '.'
        }`
      );
      await fetchProbeBatches(activeRunId);
      if (activeRunId) {
        await fetchRunSessions(activeRunId);
        setSessionsOpen(true);
      }
    } catch (err) {
      setError(`Batch import failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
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
      setStatusMsg(`Re-ran saved test on Kaggle (${res.source || 'submitted'}).`);
      if (activeRunId) {
        const refreshed = await api.getRunKaggleSessions(activeRunId);
        setRunSessions(Array.isArray(refreshed?.sessions) ? refreshed.sessions : []);
      }
      setSessionsOpen(true);
    } catch (err) {
      setError(`Re-run failed: ${err.message}`);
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
      setError(`Failed to load Kaggle runs: ${err.message}`);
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
      setError(`Kaggle check failed: ${err.message}`);
    } finally {
      setCheckingKaggle(false);
    }
  };

  const handleImportSession = async (user, slug) => {
    if (!activeRunId) {
      setError('Select a session before importing results.');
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
        `Imported ${count} test result${count === 1 ? '' : 's'} and updated Ranked Papers.`
      );
      await fetchRunSessions(activeRunId);
      await fetchFailedProbes(activeRunId, { quiet: true });
      if (onProbesImported) {
        onProbesImported();
      }
    } catch (err) {
      setError(`Import failed: ${err.message}`);
    } finally {
      setImportingSessionRef('');
    }
  };

  const toggleFailedScript = (scriptName) => {
    if (!scriptName) return;
    setSelectedFailedScripts((prev) => {
      const next = new Set(prev);
      if (next.has(scriptName)) next.delete(scriptName);
      else next.add(scriptName);
      return next;
    });
  };

  const handleRepairProbesBatch = async (e) => {
    e.preventDefault();
    const scriptNames = [...selectedFailedScripts];
    if (scriptNames.length === 0) {
      setError('Select at least one failed probe to fix.');
      return;
    }
    setError('');
    setStatusMsg('');
    setSubmittingBatch(true);
    try {
      const payload = {
        script_names: scriptNames,
        repush: backend === 'kaggle',
      };
      if (activeRunId) payload.run_id = activeRunId;
      if (failedProbesData?.report_path) {
        payload.report_path = failedProbesData.report_path;
      }
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      const res = await api.repairProbesBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} repair job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? scriptNames.length
        } probe(s).`
      );
      await fetchProbeBatches(activeRunId);
    } catch (err) {
      setError(`Batch repair submit failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleRepairFailedProbes = async (e) => {
    e.preventDefault();
    const scriptNames = [...selectedFailedScripts];
    if (scriptNames.length === 0) {
      setError('Select at least one failed probe script.');
      return;
    }
    setError('');
    setStatusMsg('');
    setRepairingProbes(true);
    try {
      const payload = {
        script_names: scriptNames,
        repush: backend === 'kaggle',
      };
      if (activeRunId) payload.run_id = activeRunId;
      if (failedProbesData?.report_path) {
        payload.report_path = failedProbesData.report_path;
      }
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      if (kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.repairProbes(payload);
      setRepairProbesResult(res);
      const repairedCount = Array.isArray(res?.repaired_scripts)
        ? res.repaired_scripts.length
        : 0;
      const repushed = Boolean(res?.repush);
      setStatusMsg(
        `Repaired ${repairedCount} probe script${repairedCount === 1 ? '' : 's'}${
          repushed ? ' and re-pushed to Kaggle.' : '.'
        }`
      );
      if (activeRunId) {
        await fetchRunSessions(activeRunId);
        setSessionsOpen(true);
      } else if (repushed) {
        setSessionsOpen(true);
      }
    } catch (err) {
      setError(`Probe repair failed: ${err.message}`);
    } finally {
      setRepairingProbes(false);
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
      setStatusMsg('Imported results into paper report.');
    } catch (err) {
      setError(`Import failed: ${err.message}`);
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
            <h2>Test GPU Fit</h2>
            <p className="muted">
              Run a quick GPU check to measure memory and speed.
            </p>
          </div>
        </div>

        {error && <div className="alert alert-error">{error}</div>}
        {statusMsg && <div className="alert alert-success">{statusMsg}</div>}

        <form onSubmit={(e) => { e.preventDefault(); handleRunAutoProbeBatch(); }} className="form-stack">
          <div>
            <div className="row-between mb-xs">
              <label className="field-label-inline">
                Papers to Test ({selectedReports.size}/{availableReports.length} selected)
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
              <p className="muted">No analyzed papers yet.</p>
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
              <label htmlFor="probe-backend">Run On</label>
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
              <label htmlFor="probe-budget">Test Size</label>
              <select
                id="probe-budget"
                value={probeBudget}
                onChange={(e) => setProbeBudget(e.target.value)}
              >
                <option value="quick">Quick (~20 steps)</option>
                <option value="standard">Standard (~50 steps)</option>
              </select>
            </div>
            <ModelSelector
              id="probe-model-select"
              label="Codegen Model"
              value={model}
              customValue={customModel}
              onChange={(val) => onModelChange && onModelChange(val)}
              onCustomChange={(val) => onCustomModelChange && onCustomModelChange(val)}
            />
          </div>

          <div className="form-grid-2 align-end">
            <div className="field-group">
              <label htmlFor="probe-kaggle-key">Kaggle API Key</label>
              <input
                id="probe-kaggle-key"
                type="password"
                placeholder="KGAT_... (optional, uses .env)"
                value={kaggleToken}
                onChange={(e) => onKaggleTokenChange && onKaggleTokenChange(e.target.value)}
              />
            </div>
            <div className="row-actions">
              <button
                type="submit"
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={runningProbe || submittingBatch || repushing || selectedReports.size === 0}
                title="Recommended: generate all probe scripts via OpenAI or Gemini Batch API (50% lower cost, async)"
              >
                {submittingBatch ? 'Submitting Batch...' : 'Batch Generate (50% off)'}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={runningProbe || submittingBatch || repushing || selectedReports.size === 0}
                onClick={handleRunAutoProbe}
                title="Generate and submit immediately (sync)"
              >
                {runningProbe ? 'Running Test...' : 'Run Now'}
              </button>
              {backend === 'kaggle' && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={runningProbe || submittingBatch || repushing}
                  onClick={handleRepushLastBundle}
                  title="Re-run the last saved test on Kaggle without calling AI again"
                >
                  {repushing ? 'Re-running...' : 'Re-run Last'}
                </button>
              )}
            </div>
          </div>
        </form>

        {probeBatches.length > 0 && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Batch Codegen Jobs (OpenAI / Gemini)</div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Batch ID</th>
                    <th>Provider / Model</th>
                    <th>Scripts</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {probeBatches.map((job) => {
                    const isBusy = busyBatchId === job.batch_id;
                    return (
                      <tr key={job.batch_id}>
                        <td className="mono">{job.batch_id}</td>
                        <td className="mono">
                          {job.provider} · {job.model}
                        </td>
                        <td>
                          {job.imported
                            ? `${job.imported_count ?? 0}/${job.script_count ?? 0} imported`
                            : `${job.script_count ?? 0} scripts`}
                        </td>
                        <td>
                          <StatusPill status={job.status} />
                        </td>
                        <td>
                          <div className="row-actions">
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              disabled={isBusy}
                              onClick={() => handleCheckProbeBatch(job.batch_id)}
                            >
                              {isBusy ? 'Checking...' : 'Check Status'}
                            </button>
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={isBusy || job.status !== 'completed'}
                              onClick={() => handleImportProbeBatch(job.batch_id)}
                            >
                              Import &amp; Run
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {probeResult && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Test Output</div>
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
                Kaggle Runs
              </div>
              <span className="muted-sm">
                Check status and logs for your Kaggle runs.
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
                Runs for This Session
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
                          {isImportingThis ? 'Importing...' : 'Import Results'}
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
              {loadingSessions ? 'Loading...' : 'Check Kaggle Runs'}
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
                        Check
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
                            : 'Import Results'}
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
          <summary>Manual Import (Advanced)</summary>
          <form onSubmit={handleImportProbe} className="form-stack mt-sm">
            <div className="form-grid-2">
              <div className="field-group">
                <label>Test Result JSON Path</label>
                <input
                  type="text"
                  placeholder="experiments/probes/auto_batch/probe_result.json"
                  value={probeJsonPath}
                  onChange={(e) => setProbeJsonPath(e.target.value)}
                  required
                />
              </div>
              <div className="field-group">
                <label>Paper Report Path</label>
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
                {importing ? 'Importing...' : 'Import Results'}
              </button>
            </div>
            <JsonPreview title="Import Result" data={importResult} />
          </form>
        </details>
      </div>

      {/* Fix Failed Probes Panel */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3>Fix Failed Probes</h3>
            <p className="muted">
              Select failed probe scripts to automatically fix and re-run on Kaggle.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={loadingFailedProbes}
            onClick={() => fetchFailedProbes(activeRunId)}
          >
            {loadingFailedProbes ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>

        {failedProbesData?.exists && (
          <div className="mb-sm muted-sm">
            Report: <span className="mono">{failedProbesData.report_path}</span> &bull;{' '}
            {failedProbesData.total_jobs ?? 0} total job
            {failedProbesData.total_jobs === 1 ? '' : 's'},{' '}
            <strong>
              {Array.isArray(failedProbesData.failed_jobs)
                ? failedProbesData.failed_jobs.length
                : 0}{' '}
              failed
            </strong>
          </div>
        )}

        {(!Array.isArray(failedProbesData?.failed_jobs) ||
          failedProbesData.failed_jobs.length === 0) ? (
          <p className="muted">No failed probe jobs found for this session.</p>
        ) : (
          <form onSubmit={handleRepairProbesBatch} className="form-stack">
            <div className="row-between">
              <span className="muted-sm">
                {selectedFailedScripts.size} of {failedProbesData.failed_jobs.length} failed probe
                {failedProbesData.failed_jobs.length === 1 ? '' : 's'} selected
              </span>
              <div className="row-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() =>
                    setSelectedFailedScripts(
                      new Set(
                        failedProbesData.failed_jobs.map((j) => j.script).filter(Boolean)
                      )
                    )
                  }
                >
                  Select All
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setSelectedFailedScripts(new Set())}
                >
                  Clear
                </button>
              </div>
            </div>

            <div className="failed-jobs-list">
              {failedProbesData.failed_jobs.map((job, idx) => {
                const scriptName = job.script || '';
                const checked = Boolean(scriptName) && selectedFailedScripts.has(scriptName);
                const snippet = job.error || 'No error output captured.';
                return (
                  <label
                    key={scriptName || job.job_id || `probe-${idx}`}
                    className={`failed-job-card ${checked ? 'selected' : ''}`}
                  >
                    <div className="failed-job-head">
                      <div className="row-actions">
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={!scriptName}
                          onChange={() => toggleFailedScript(scriptName)}
                        />
                        <span className="mono cell-title">
                          {scriptName || job.job_id || `probe-${idx}`}
                        </span>
                      </div>
                      <StatusPill status={job.status || 'error'} />
                    </div>
                    <pre className="failed-job-snippet">{snippet}</pre>
                  </label>
                );
              })}
            </div>

            <div className="form-actions">
              <button
                type="submit"
                className="btn btn-primary"
                disabled={repairingProbes || submittingBatch || selectedFailedScripts.size === 0}
                title="Recommended: repair selected probes via OpenAI or Gemini Batch API (50% lower cost)"
              >
                {submittingBatch ? 'Submitting Repair Batch...' : 'Batch Fix Selected (50% off)'}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={repairingProbes || submittingBatch || selectedFailedScripts.size === 0}
                onClick={handleRepairFailedProbes}
              >
                {repairingProbes ? 'Fixing & Re-pushing...' : 'Fix Now (Sync)'}
              </button>
            </div>
          </form>
        )}

        {repairProbesResult && (
          <div className="alert alert-success mt-sm">
            Repaired{' '}
            {Array.isArray(repairProbesResult.repaired_scripts)
              ? repairProbesResult.repaired_scripts.length
              : 0}{' '}
            probe script
            {Array.isArray(repairProbesResult.repaired_scripts) &&
            repairProbesResult.repaired_scripts.length === 1
              ? ''
              : 's'}
            {repairProbesResult.repush ? ' and re-pushed to Kaggle.' : '.'}
          </div>
        )}

        <JsonPreview title="Probe Repair Result" data={repairProbesResult} />
      </div>
    </div>
  );
}
