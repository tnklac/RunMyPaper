import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import {
  StatusPill,
  extractStatusString,
  isActiveJobStatus,
  loadKaggleStatusCache,
  removeKaggleStatusCache,
  resolveModelValue,
  saveKaggleStatusCache,
  supportsReasoningEffort,
} from './common.jsx';

export default function ProbePanel({
  activeRunId = '',
  availableReports = [],
  rankedPapers = [],
  backend = 'kaggle',
  model = '',
  customModel = '',
  reasoningEffort = '',
  kaggleToken = '',
  onProbesImported,
  onActivityChange,
}) {
  const [selectedReports, setSelectedReports] = useState(() => new Set(availableReports));
  const [probeBudget, setProbeBudget] = useState('standard'); // 'quick' (20) | 'standard' (50)
  const [runningProbe, setRunningProbe] = useState(false);
  const [submittingBatch, setSubmittingBatch] = useState(false);
  const [probeBatches, setProbeBatches] = useState([]);
  const [checkingBatches, setCheckingBatches] = useState(false);
  const [busyBatchId, setBusyBatchId] = useState('');
  const [repushing, setRepushing] = useState(false);
  const [probeResult, setProbeResult] = useState(null);

  // Kaggle Runs for current session
  const [runSessions, setRunSessions] = useState([]);
  const [sessionStatusMap, setSessionStatusMap] = useState(() => loadKaggleStatusCache(activeRunId));
  const [checkingSessions, setCheckingSessions] = useState(false);
  const [importingSessionRef, setImportingSessionRef] = useState('');
  const [highlightedBatchId, setHighlightedBatchId] = useState('');

  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  // Fix Failed Probes
  const [availableProbeReports, setAvailableProbeReports] = useState([]);
  const [selectedProbeReportPath, setSelectedProbeReportPath] = useState('');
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
      const list = Array.isArray(res?.sessions)
        ? res.sessions.filter((s) => s?.kind !== 'experiment_bundle')
        : [];
      setRunSessions(list);
    } catch {
      // keep existing UI quiet on background session lookup
    }
  };

  const fetchFailedProbes = async (
    runId = activeRunId,
    { quiet = false, reportPath = selectedProbeReportPath } = {}
  ) => {
    setLoadingFailedProbes(true);
    try {
      const data = await api.getFailedProbes(runId || undefined, reportPath || undefined);
      const reports = Array.isArray(data?.available_reports) ? data.available_reports : [];
      setAvailableProbeReports(reports);
      const stillExists =
        Boolean(reportPath) && reports.some((r) => r.report_path === reportPath);
      if (!reportPath || !stillExists) {
        if (reportPath && !stillExists) setSelectedProbeReportPath('');
        setFailedProbesData(null);
        setSelectedFailedScripts(new Set());
        return;
      }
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
    setSessionStatusMap(loadKaggleStatusCache(activeRunId));
    setSelectedProbeReportPath('');
    setFailedProbesData(null);
    setSelectedFailedScripts(new Set());
    setRepairProbesResult(null);
    fetchRunSessions(activeRunId);
    fetchFailedProbes(activeRunId, { quiet: true, reportPath: '' });
    fetchProbeBatches(activeRunId);
  }, [activeRunId]);

  const toggleReport = (rp) => {
    setSelectedReports((prev) => {
      const next = new Set(prev);
      if (next.has(rp)) next.delete(rp);
      else next.add(rp);
      return next;
    });
  };

  const getPaperMeta = (rp) => {
    const match = rankedPapers.find((p) => p.report_path === rp);
    if (match) return match;
    const stem = rp.split('/').pop().replace(/\.json$/i, '');
    return (
      rankedPapers.find((p) => {
        const shortPid = String(p.paper_id || '').split('/').pop();
        return shortPid && stem.includes(shortPid);
      }) || null
    );
  };

  const getPaperLabel = (rp) => getPaperMeta(rp)?.title || rp.split('/').pop();

  const getFailedScriptLabel = (scriptName, fallback) => {
    if (!scriptName) return fallback;
    const byId = rankedPapers.find((p) => {
      const shortPid = String(p.paper_id || '').split('/').pop();
      return shortPid && scriptName.includes(shortPid);
    });
    return byId?.title || scriptName;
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
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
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
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
      const res = await api.runAutoProbeBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} codegen job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? 0
        } paper(s).`
      );
      await fetchProbeBatches(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch submit failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleCheckAllProbeBatches = async () => {
    const active = probeBatches.filter((j) => isActiveJobStatus(j.status));
    if (active.length === 0) return;
    setError('');
    setStatusMsg('');
    setCheckingBatches(true);
    try {
      await Promise.allSettled(
        active.map((j) => api.checkProbeBatch(j.batch_id, activeRunId))
      );
      setStatusMsg(`Checked ${active.length} active batch job${active.length === 1 ? '' : 's'}.`);
      await fetchProbeBatches(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Status check failed: ${err.message}`);
    } finally {
      setCheckingBatches(false);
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
        `Imported ${count} script${count === 1 ? '' : 's'}${
          res?.probe_run ? ` and submitted to ${backend}.` : '.'
        }`
      );
      await fetchProbeBatches(activeRunId);
      if (activeRunId) {
        await fetchRunSessions(activeRunId);
      }
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch import failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  const handleDeleteProbeBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      await api.deleteProbeBatch(batchId, activeRunId || undefined);
      await fetchProbeBatches(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Delete failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  const handleDeleteSession = async (item) => {
    if (!activeRunId || !item?.user || !item?.slug) return;
    const itemRef = item.ref || `${item.user}/${item.slug}`;
    setError('');
    setStatusMsg('');
    setImportingSessionRef(itemRef);
    try {
      await api.deleteRunKaggleSession(activeRunId, item.user, item.slug);
      removeKaggleStatusCache(activeRunId, itemRef);
      setSessionStatusMap((prev) => {
        const next = { ...prev };
        delete next[itemRef];
        return next;
      });
      await fetchRunSessions(activeRunId);
      const deletedSelected =
        Boolean(selectedProbeReportPath) &&
        selectedProbeReportPath.includes(`/${item.slug}/`);
      const nextReportPath = deletedSelected ? '' : selectedProbeReportPath;
      if (deletedSelected) {
        setSelectedProbeReportPath('');
        setFailedProbesData(null);
        setSelectedFailedScripts(new Set());
      }
      await fetchFailedProbes(activeRunId, { quiet: true, reportPath: nextReportPath });
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Delete failed: ${err.message}`);
    } finally {
      setImportingSessionRef('');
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
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Re-run failed: ${err.message}`);
    } finally {
      setRepushing(false);
    }
  };

  const getSessionStatus = (item) => {
    const itemRef = item.ref || `${item.user}/${item.slug}`;
    return sessionStatusMap[itemRef] || item.status || (item.imported ? 'completed' : 'queued');
  };

  const shortBatchId = (id) => {
    const s = String(id || '');
    return s.length <= 20 ? s : `${s.slice(0, 14)}…${s.slice(-4)}`;
  };

  const formatSessionSource = (item) => {
    if (item.source_batch_id) {
      const kindTag = item.source_kind === 'probe_repair' ? 'fix' : 'gen';
      const parts = [shortBatchId(item.source_batch_id), kindTag];
      if (item.source_model) parts.push(item.source_model);
      return parts.join(' · ');
    }
    if (item.source_kind === 'run_now') {
      return item.source_model ? `Run Now · ${item.source_model}` : 'Run Now';
    }
    if (item.source_kind === 'fix_now') {
      return item.source_model ? `Fix Now · ${item.source_model}` : 'Fix Now';
    }
    if (item.source_kind === 'repush') {
      return 'Re-run Last';
    }
    return '';
  };

  const kaggleRunsByBatchId = runSessions.reduce((acc, s) => {
    if (s.source_batch_id) {
      if (!acc[s.source_batch_id]) acc[s.source_batch_id] = [];
      acc[s.source_batch_id].push(s);
    }
    return acc;
  }, {});

  const handleCheckAllSessions = async () => {
    const active = runSessions.filter((item) => isActiveJobStatus(getSessionStatus(item)));
    if (active.length === 0) return;
    setError('');
    setCheckingSessions(true);
    try {
      const results = await Promise.allSettled(
        active.map(async (item) => {
          const itemRef = item.ref || `${item.user}/${item.slug}`;
          const res = await api.getKaggleSession(item.user, item.slug, kaggleToken, activeRunId);
          return [itemRef, extractStatusString(res, 'queued')];
        })
      );
      const updates = {};
      results.forEach((r) => {
        if (r.status === 'fulfilled') {
          updates[r.value[0]] = r.value[1];
        }
      });
      if (Object.keys(updates).length > 0) {
        saveKaggleStatusCache(activeRunId, updates);
        setSessionStatusMap((prev) => ({ ...prev, ...updates }));
        if (onActivityChange) onActivityChange();
      }
    } catch (err) {
      setError(`Kaggle check failed: ${err.message}`);
    } finally {
      setCheckingSessions(false);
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
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
      const res = await api.repairProbesBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} repair job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? scriptNames.length
        } probe(s).`
      );
      await fetchProbeBatches(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch fix failed: ${err.message}`);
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
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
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
      }
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Probe repair failed: ${err.message}`);
    } finally {
      setRepairingProbes(false);
    }
  };

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 03 · GPU PROBER</div>
            <h2>Test GPU Fit</h2>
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
              <div className="probe-paper-list">
                {availableReports.map((rp) => {
                  const checked = selectedReports.has(rp);
                  const meta = getPaperMeta(rp);
                  const missingCode = meta !== null && !meta.has_verified_code;
                  return (
                    <label
                      key={rp}
                      className={`probe-paper-row${checked ? ' selected' : ''}${
                        missingCode ? ' missing-code' : ''
                      }`}
                    >
                      <span className="probe-paper-left">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleReport(rp)}
                        />
                        <span className="probe-paper-title" title={rp}>
                          {getPaperLabel(rp)}
                        </span>
                      </span>
                      {missingCode && <StatusPill status="error" label="Missing code" />}
                    </label>
                  );
                })}
              </div>
            )}
          </div>

          <div className="form-grid-2 align-end">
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
            <div className="row-actions">
              <button
                type="submit"
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={runningProbe || submittingBatch || repushing || selectedReports.size === 0}
              >
                {submittingBatch ? 'Submitting...' : 'Batch Run'}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={runningProbe || submittingBatch || repushing || selectedReports.size === 0}
                onClick={handleRunAutoProbe}
              >
                {runningProbe ? 'Running...' : 'Run Now'}
              </button>
              {backend === 'kaggle' && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={runningProbe || submittingBatch || repushing}
                  onClick={handleRepushLastBundle}
                >
                  {repushing ? 'Re-running...' : 'Re-run Last'}
                </button>
              )}
            </div>
          </div>
        </form>

        {probeBatches.length > 0 && (
          <div className="subpanel mt-md">
            <div className="row-between mb-xs">
              <div className="subpanel-title" style={{ marginBottom: 0 }}>Batch Jobs</div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={checkingBatches || !probeBatches.some((j) => isActiveJobStatus(j.status))}
                onClick={handleCheckAllProbeBatches}
              >
                {checkingBatches ? 'Checking...' : 'Check Status'}
              </button>
            </div>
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
                    const linkedRuns = kaggleRunsByBatchId[job.batch_id] || [];
                    const isHighlighted = highlightedBatchId === job.batch_id;
                    return (
                      <tr
                        key={job.batch_id}
                        className={isHighlighted ? 'row-linked-highlight' : ''}
                        onMouseEnter={() => setHighlightedBatchId(job.batch_id)}
                        onMouseLeave={() => setHighlightedBatchId('')}
                      >
                        <td>
                          <div className="mono" title={job.batch_id}>
                            {shortBatchId(job.batch_id)}
                          </div>
                          {linkedRuns.length > 0 && (
                            <div className="source-link-list">
                              {linkedRuns.map((lr) => (
                                <span key={lr.ref} className="source-link-tag mono" title={lr.ref}>
                                  ↳ {lr.slug || lr.ref}
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                        <td className="mono">
                          {job.kind === 'probe_repair' ? 'fix' : 'gen'} · {job.provider} · {job.model}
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
                              className="btn btn-primary btn-sm"
                              disabled={isBusy || checkingBatches || job.status !== 'completed'}
                              onClick={() => handleImportProbeBatch(job.batch_id)}
                            >
                              {isBusy ? 'Importing...' : 'Import & Run'}
                            </button>
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              disabled={
                                isBusy ||
                                checkingBatches ||
                                isActiveJobStatus(job.status) ||
                                linkedRuns.length > 0
                              }
                              title={
                                isActiveJobStatus(job.status)
                                  ? 'Cannot delete queued/running job'
                                  : linkedRuns.length > 0
                                    ? 'Delete linked Kaggle runs first'
                                    : 'Delete batch job'
                              }
                              onClick={() => handleDeleteProbeBatch(job.batch_id)}
                            >
                              Delete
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

        {Array.isArray(probeResult?.skipped) && probeResult.skipped.length > 0 && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Skipped</div>
            <ul className="plain-list">
              {probeResult.skipped.map((s, i) => (
                <li key={i}>
                  <span className="mono">{s.report_path?.split('/').pop()}</span>: {s.reason}
                </li>
              ))}
            </ul>
          </div>
        )}

        {runSessions.length > 0 && (
          <div className="subpanel mt-md">
            <div className="row-between mb-xs">
              <div className="subpanel-title" style={{ marginBottom: 0 }}>Kaggle Runs</div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={
                  checkingSessions ||
                  Boolean(importingSessionRef) ||
                  !runSessions.some((item) => isActiveJobStatus(getSessionStatus(item)))
                }
                onClick={handleCheckAllSessions}
              >
                {checkingSessions ? 'Checking...' : 'Check Status'}
              </button>
            </div>
            <div className="panel-stack" style={{ gap: 8 }}>
              {runSessions.map((item) => {
                const itemRef = item.ref || `${item.user}/${item.slug}`;
                const isImportingThis = importingSessionRef === itemRef;
                const statusVal = getSessionStatus(item);
                const sourceLabel = formatSessionSource(item);
                const isHighlighted =
                  Boolean(item.source_batch_id) && highlightedBatchId === item.source_batch_id;
                return (
                  <div
                    key={itemRef}
                    className={`kaggle-run-row row-between${isHighlighted ? ' row-linked-highlight' : ''}`}
                    onMouseEnter={() => {
                      if (item.source_batch_id) setHighlightedBatchId(item.source_batch_id);
                    }}
                    onMouseLeave={() => setHighlightedBatchId('')}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="row-actions" style={{ alignItems: 'center' }}>
                        <span className="mono">{itemRef}</span>
                        <StatusPill status={statusVal} />
                        {item.imported && <StatusPill status="ok" label="imported" />}
                      </div>
                      {sourceLabel && (
                        <div className="source-link-tag mono" title={item.source_batch_id || sourceLabel}>
                          ← {sourceLabel}
                        </div>
                      )}
                    </div>
                    <div className="row-actions">
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        disabled={!activeRunId || checkingSessions || Boolean(importingSessionRef)}
                        onClick={() => handleImportSession(item.user, item.slug)}
                      >
                        {isImportingThis ? 'Importing...' : 'Import Results'}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-ghost"
                        disabled={
                          !activeRunId ||
                          checkingSessions ||
                          Boolean(importingSessionRef) ||
                          isActiveJobStatus(statusVal)
                        }
                        title={
                          isActiveJobStatus(statusVal)
                            ? 'Cannot delete queued/running run'
                            : 'Delete Kaggle run'
                        }
                        onClick={() => handleDeleteSession(item)}
                      >
                        Delete
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Fix Failed Probes Panel */}
      <div className="card">
        <div className="card-header">
          <h3>Fix Failed Probes</h3>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={loadingFailedProbes}
            onClick={() => fetchFailedProbes(activeRunId, { reportPath: selectedProbeReportPath })}
          >
            {loadingFailedProbes ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>

        <div className="field-group mb-sm">
          <label htmlFor="failed-probe-run-select">Completed Probe Run</label>
          <select
            id="failed-probe-run-select"
            value={selectedProbeReportPath}
            disabled={loadingFailedProbes}
            onChange={(e) => {
              const nextPath = e.target.value;
              setSelectedProbeReportPath(nextPath);
              setRepairProbesResult(null);
              if (!nextPath) {
                setFailedProbesData(null);
                setSelectedFailedScripts(new Set());
              } else {
                fetchFailedProbes(activeRunId, { reportPath: nextPath });
              }
            }}
          >
            <option value="">None</option>
            {availableProbeReports.map((r) => (
              <option key={r.report_path} value={r.report_path}>
                {r.label}
              </option>
            ))}
          </select>
        </div>

        {!selectedProbeReportPath ? (
          <p className="muted">Select a completed probe run to view errors.</p>
        ) : (
          <>
            {failedProbesData?.exists && (
              <div className="mb-sm muted-sm">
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
              <p className="muted">No failed probe jobs in this run.</p>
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
                            <span className="cell-title">
                              {getFailedScriptLabel(scriptName, job.job_id || `probe-${idx}`)}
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
                  >
                    {submittingBatch ? 'Submitting...' : 'Batch Fix'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    disabled={repairingProbes || submittingBatch || selectedFailedScripts.size === 0}
                    onClick={handleRepairFailedProbes}
                  >
                    {repairingProbes ? 'Fixing...' : 'Fix Now'}
                  </button>
                </div>
              </form>
            )}
          </>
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
      </div>
    </div>
  );
}
