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

function getExpId(exp) {
  return exp?.experiment_id || exp?.id || '';
}

export default function ExperimentRunnerPanel({
  activeRunId = '',
  activeReportPath,
  availableReports = [],
  rankedPapers = [],
  backend = 'kaggle',
  model = '',
  customModel = '',
  reasoningEffort = '',
  kaggleToken = '',
  onActivityChange,
}) {
  const bundleDir = activeRunId ? `experiments/runs/${activeRunId}` : 'experiments/runner_bundle';

  const [reportPath, setReportPath] = useState(activeReportPath || '');
  const [loadingExps, setLoadingExps] = useState(false);
  const [expPayload, setExpPayload] = useState(null);
  const [orderedExps, setOrderedExps] = useState([]);
  const [selectedExpIds, setSelectedExpIds] = useState(() => new Set());

  // Build & Run state
  const [runMode, setRunMode] = useState('smoke'); // 'smoke' | 'real'
  const [optimizeOrder, setOptimizeOrder] = useState(true);
  const [maxParallelGpus, setMaxParallelGpus] = useState(2);
  const [building, setBuilding] = useState(false);
  const [submittingBatch, setSubmittingBatch] = useState(false);
  const [repushing, setRepushing] = useState(false);
  const [expBatches, setExpBatches] = useState([]);
  const [checkingBatches, setCheckingBatches] = useState(false);
  const [busyBatchId, setBusyBatchId] = useState('');
  const [buildResult, setBuildResult] = useState(null);

  // Kaggle Runs for Step 5
  const [runSessions, setRunSessions] = useState([]);
  const [sessionStatusMap, setSessionStatusMap] = useState(() => loadKaggleStatusCache(activeRunId));
  const [checkingSessions, setCheckingSessions] = useState(false);
  const [importingSessionRef, setImportingSessionRef] = useState('');
  const [highlightedBatchId, setHighlightedBatchId] = useState('');

  // Fix Failed Jobs state (mirrors Step 4)
  const [availableExpReports, setAvailableExpReports] = useState([]);
  const [selectedExpReportPath, setSelectedExpReportPath] = useState('');
  const [bundleStatus, setBundleStatus] = useState(null);
  const [loadingBundleStatus, setLoadingBundleStatus] = useState(false);
  const [selectedFailedIds, setSelectedFailedIds] = useState(() => new Set());
  const [repairing, setRepairing] = useState(false);

  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  const loadExperiments = async (targetPath) => {
    const clean = (targetPath || '').trim();
    if (!clean) return;
    setLoadingExps(true);
    setError('');
    try {
      const data = await api.listExperiments(clean);
      setExpPayload(data);
      const list = Array.isArray(data?.experiments) ? data.experiments : [];
      setOrderedExps(list);
      setSelectedExpIds(new Set(list.map((e) => getExpId(e)).filter(Boolean)));
    } catch (err) {
      setError(`Failed to load experiments: ${err.message}`);
    } finally {
      setLoadingExps(false);
    }
  };

  const fetchRunSessions = async (runId = activeRunId) => {
    if (!runId) {
      setRunSessions([]);
      return;
    }
    try {
      const res = await api.getRunKaggleSessions(runId);
      const list = Array.isArray(res?.sessions)
        ? res.sessions.filter((s) => s?.kind === 'experiment_bundle')
        : [];
      setRunSessions(list);
    } catch {
      // keep quiet on background session lookup
    }
  };

  const fetchExperimentBatches = async (targetDir = bundleDir) => {
    const clean = (targetDir || '').trim();
    if (!clean) return;
    try {
      const res = await api.listExperimentBatches(clean);
      setExpBatches(Array.isArray(res?.batches) ? res.batches : []);
    } catch {
      // keep quiet if no experiment batches yet
    }
  };

  const fetchBundleStatus = async (
    targetDir = bundleDir,
    { quiet = false, reportPath: targetReportPath = selectedExpReportPath } = {}
  ) => {
    const dir = (targetDir || '').trim();
    if (!dir) return;
    setLoadingBundleStatus(true);
    try {
      const data = await api.getExperimentBundleStatus(
        dir,
        activeRunId || undefined,
        targetReportPath || undefined
      );
      const reports = Array.isArray(data?.available_reports) ? data.available_reports : [];
      setAvailableExpReports(reports);
      const stillExists =
        Boolean(targetReportPath) && reports.some((r) => r.report_path === targetReportPath);
      if (!targetReportPath || !stillExists) {
        if (targetReportPath && !stillExists) setSelectedExpReportPath('');
        setBundleStatus(null);
        setSelectedFailedIds(new Set());
        return;
      }
      setBundleStatus(data);
      const failed = Array.isArray(data?.failed_jobs) ? data.failed_jobs : [];
      setSelectedFailedIds(new Set(failed.map((j) => j.experiment_id).filter(Boolean)));
    } catch (err) {
      if (!quiet) {
        setError(`Failed to load run results: ${err.message}`);
      }
    } finally {
      setLoadingBundleStatus(false);
    }
  };

  useEffect(() => {
    if (activeReportPath) {
      setReportPath(activeReportPath);
      loadExperiments(activeReportPath);
    }
  }, [activeReportPath]);

  useEffect(() => {
    setSessionStatusMap(loadKaggleStatusCache(activeRunId));
    setSelectedExpReportPath('');
    setBundleStatus(null);
    setSelectedFailedIds(new Set());
    fetchRunSessions(activeRunId);
    fetchExperimentBatches(bundleDir);
    fetchBundleStatus(bundleDir, { quiet: true, reportPath: '' });
  }, [activeRunId, bundleDir]);

  const toggleExp = (id) => {
    setSelectedExpIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const moveExp = (index, direction) => {
    const nextIndex = index + direction;
    if (nextIndex < 0 || nextIndex >= orderedExps.length) return;
    setOrderedExps((prev) => {
      const copy = [...prev];
      const [moved] = copy.splice(index, 1);
      copy.splice(nextIndex, 0, moved);
      return copy;
    });
  };

  const toggleFailedJob = (expId) => {
    setSelectedFailedIds((prev) => {
      const next = new Set(prev);
      if (next.has(expId)) next.delete(expId);
      else next.add(expId);
      return next;
    });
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
      const kindTag = item.source_kind === 'experiment_repair' ? 'fix' : 'build';
      const parts = [shortBatchId(item.source_batch_id), kindTag];
      if (item.source_model) parts.push(item.source_model);
      return parts.join(' · ');
    }
    if (item.source_kind === 'build_now') {
      return item.source_model ? `Build Now · ${item.source_model}` : 'Build Now';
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

  const handleBuild = async (e) => {
    e.preventDefault();
    const chosenIds = orderedExps
      .map((exp) => getExpId(exp))
      .filter((id) => id && selectedExpIds.has(id));
    if (chosenIds.length === 0) {
      setError('Select at least one experiment.');
      return;
    }
    setError('');
    setStatusMsg('');
    setBuilding(true);
    try {
      const payload = {
        report_path: reportPath.trim(),
        experiment_ids: chosenIds,
        out_dir: bundleDir,
        optimize_order: optimizeOrder,
        max_parallel_gpus: Number(maxParallelGpus),
        run_mode: runMode,
        backend,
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
      if (backend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.buildExperiments(payload);
      setBuildResult(res);
      setStatusMsg(
        `Built ${chosenIds.length} experiment${chosenIds.length === 1 ? '' : 's'}${
          res?.run ? ` and submitted to ${backend}.` : '.'
        }`
      );
      if (activeRunId) await fetchRunSessions(activeRunId);
      await fetchBundleStatus(bundleDir, { quiet: true, reportPath: selectedExpReportPath });
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Build failed: ${err.message}`);
    } finally {
      setBuilding(false);
    }
  };

  const handleBuildBatch = async (e) => {
    e.preventDefault();
    const ids = orderedExps
      .map((exp) => getExpId(exp))
      .filter((id) => id && selectedExpIds.has(id));
    if (ids.length === 0) {
      setError('Select at least one experiment to build.');
      return;
    }
    setError('');
    setStatusMsg('');
    setSubmittingBatch(true);
    try {
      const payload = {
        report_path: reportPath.trim(),
        experiment_ids: ids,
        out_dir: bundleDir,
        optimize_order: optimizeOrder,
        max_parallel_gpus: Number(maxParallelGpus) || 2,
        run_mode: runMode,
        backend,
      };
      if (activeRunId) payload.run_id = activeRunId;
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
      const res = await api.buildExperimentsBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} build job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? ids.length
        } experiment(s).`
      );
      await fetchExperimentBatches(bundleDir);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch build failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleRepushLastBundle = async () => {
    setError('');
    setStatusMsg('');
    setRepushing(true);
    try {
      const payload = { bundle_dir: bundleDir };
      if (activeRunId) payload.run_id = activeRunId;
      if (kaggleToken && kaggleToken.trim()) payload.kaggle_token = kaggleToken.trim();
      const res = await api.repushExperimentBundle(payload);
      setStatusMsg(`Re-ran saved experiments on Kaggle (${res.source || 'submitted'}).`);
      if (activeRunId) await fetchRunSessions(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Re-run failed: ${err.message}`);
    } finally {
      setRepushing(false);
    }
  };

  const handleCheckAllExpBatches = async () => {
    const active = expBatches.filter((j) => isActiveJobStatus(j.status));
    if (active.length === 0) return;
    setError('');
    setStatusMsg('');
    setCheckingBatches(true);
    try {
      await Promise.allSettled(
        active.map((j) => api.checkExperimentBatch(j.batch_id, bundleDir))
      );
      setStatusMsg(`Checked ${active.length} active batch job${active.length === 1 ? '' : 's'}.`);
      await fetchExperimentBatches(bundleDir);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Status check failed: ${err.message}`);
    } finally {
      setCheckingBatches(false);
    }
  };

  const handleImportExpBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      const payload = {
        bundle_dir: bundleDir,
        backend,
        run_after_import: backend !== 'export_only',
        wait: backend === 'kaggle' ? false : true,
      };
      if (activeRunId) payload.run_id = activeRunId;
      if (backend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.importExperimentBatch(batchId, payload);
      setBuildResult(res);
      const count = Array.isArray(res?.jobs) ? res.jobs.length : 0;
      setStatusMsg(
        `Imported ${count} script${count === 1 ? '' : 's'}${
          res?.run ? ` and submitted to ${backend}.` : '.'
        }`
      );
      await fetchExperimentBatches(bundleDir);
      if (activeRunId) await fetchRunSessions(activeRunId);
      await fetchBundleStatus(bundleDir, { quiet: true, reportPath: selectedExpReportPath });
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch import failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  const handleDeleteExpBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      await api.deleteExperimentBatch(batchId, bundleDir, activeRunId || undefined);
      await fetchExperimentBatches(bundleDir);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Delete failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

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
      const res = await api.importExperimentKaggleSession(user, slug, {
        run_id: activeRunId,
        token: kaggleToken && kaggleToken.trim() ? kaggleToken.trim() : undefined,
      });
      const total = res?.total_jobs ?? 0;
      const failedCount = res?.failed_count ?? 0;
      setStatusMsg(
        `Imported ${total} experiment result${total === 1 ? '' : 's'}${
          failedCount > 0 ? ` (${failedCount} failed)` : ''
        }.`
      );
      await fetchRunSessions(activeRunId);
      await fetchBundleStatus(bundleDir, { quiet: true, reportPath: selectedExpReportPath });
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Import failed: ${err.message}`);
    } finally {
      setImportingSessionRef('');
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
        Boolean(selectedExpReportPath) &&
        selectedExpReportPath.includes(`/${item.slug}/`);
      const nextReportPath = deletedSelected ? '' : selectedExpReportPath;
      if (deletedSelected) {
        setSelectedExpReportPath('');
        setBundleStatus(null);
        setSelectedFailedIds(new Set());
      }
      await fetchBundleStatus(bundleDir, { quiet: true, reportPath: nextReportPath });
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Delete failed: ${err.message}`);
    } finally {
      setImportingSessionRef('');
    }
  };

  const handleRepairBatch = async (e) => {
    e.preventDefault();
    const ids = [...selectedFailedIds];
    if (ids.length === 0) {
      setError('Select at least one failed job.');
      return;
    }
    setError('');
    setStatusMsg('');
    setSubmittingBatch(true);
    try {
      const payload = {
        bundle_dir: bundleDir,
        report_path: selectedExpReportPath || bundleStatus?.report_path || `${bundleDir}/experiments_report.json`,
        experiment_ids: ids,
        only_failed: true,
        backend,
      };
      if (activeRunId) payload.run_id = activeRunId;
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
      const res = await api.repairExperimentsBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} fix job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? ids.length
        } job(s).`
      );
      await fetchExperimentBatches(bundleDir);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch fix failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleRepairSelected = async (e) => {
    e.preventDefault();
    const ids = [...selectedFailedIds];
    if (ids.length === 0) {
      setError('Select at least one failed job.');
      return;
    }
    setError('');
    setStatusMsg('');
    setRepairing(true);
    try {
      const payload = {
        bundle_dir: bundleDir,
        report_path: selectedExpReportPath || bundleStatus?.report_path || `${bundleDir}/experiments_report.json`,
        experiment_ids: ids,
        only_failed: true,
        backend,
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
      if (backend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      await api.repairExperiments(payload);
      setStatusMsg(`Fixed & re-submitted ${ids.length} job${ids.length === 1 ? '' : 's'}.`);
      if (activeRunId) await fetchRunSessions(activeRunId);
      await fetchBundleStatus(bundleDir, { quiet: true, reportPath: selectedExpReportPath });
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Fix failed: ${err.message}`);
    } finally {
      setRepairing(false);
    }
  };

  const failedJobs = Array.isArray(bundleStatus?.failed_jobs) ? bundleStatus.failed_jobs : [];
  const allJobs = Array.isArray(bundleStatus?.jobs) ? bundleStatus.jobs : [];

  const getPaperLabel = (rp) => {
    const file = rp.split('/').pop() || rp;
    const match = rankedPapers.find((p) => {
      if (p.report_path === rp) return true;
      const shortId = (p.paper_id || '').split('/').pop();
      return shortId && file.includes(shortId);
    });
    return match?.title || file;
  };

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 04</div>
            <h2>Run Experiments</h2>
          </div>
        </div>

        {error && <div className="alert alert-error">{error}</div>}
        {statusMsg && <div className="alert alert-success">{statusMsg}</div>}

        <div className="parse-bar">
          <select
            value={reportPath}
            onChange={(e) => {
              setReportPath(e.target.value);
              if (e.target.value) loadExperiments(e.target.value);
            }}
          >
            <option value="">Choose an analyzed paper...</option>
            {availableReports.map((rp) => (
              <option key={rp} value={rp}>
                {getPaperLabel(rp)}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={loadingExps || !reportPath.trim()}
            onClick={() => loadExperiments(reportPath)}
          >
            {loadingExps ? 'Loading...' : 'Load'}
          </button>
        </div>

        {expPayload && (
          <div className="subpanel mt-sm">
            <div className="row-between mb-sm">
              <div className="cell-title">{expPayload.title || 'Paper Report'}</div>
              <div className="row-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() =>
                    setSelectedExpIds(new Set(orderedExps.map((e) => getExpId(e)).filter(Boolean)))
                  }
                >
                  All
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() =>
                    setSelectedExpIds(
                      new Set(
                        orderedExps
                          .filter((e) => ['fits', 'likely_fits'].includes(String(e.hardware_fit).toLowerCase()))
                          .map((e) => getExpId(e))
                          .filter(Boolean)
                      )
                    )
                  }
                >
                  Fits Only
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setSelectedExpIds(new Set())}
                >
                  None
                </button>
              </div>
            </div>

            {orderedExps.length === 0 ? (
              <p className="muted">No experiments found.</p>
            ) : (
              <div className="priority-list">
                {orderedExps.map((exp, idx) => {
                  const expId = getExpId(exp);
                  const checked = selectedExpIds.has(expId);
                  return (
                    <div key={expId || idx} className={`priority-item ${checked ? 'selected' : ''}`}>
                      <div className="priority-left">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleExp(expId)}
                        />
                        <span className="mono priority-rank">#{idx + 1}</span>
                        <div>
                          <div className="cell-title">
                            <span className="mono muted-sm">{expId}</span> {exp.experiment}
                          </div>
                          <div className="paper-meta">
                            <StatusPill status={exp.hardware_fit || 'unknown'} />
                            {exp.estimated_runtime && <span>Runtime: {exp.estimated_runtime}</span>}
                            {exp.reproduction_scope && <span>Scope: {exp.reproduction_scope}</span>}
                          </div>
                        </div>
                      </div>
                      <div className="row-actions">
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          disabled={idx === 0}
                          title="Move Up"
                          onClick={() => moveExp(idx, -1)}
                        >
                          &uarr;
                        </button>
                        <button
                          type="button"
                          className="btn btn-ghost btn-sm"
                          disabled={idx === orderedExps.length - 1}
                          title="Move Down"
                          onClick={() => moveExp(idx, 1)}
                        >
                          &darr;
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        <form onSubmit={handleBuildBatch} className="form-stack mt-md">
          <div className="form-grid-3 align-end">
            <div className="field-group">
              <label htmlFor="exp-run-mode">Run Mode</label>
              <select
                id="exp-run-mode"
                value={runMode}
                onChange={(e) => setRunMode(e.target.value)}
              >
                <option value="smoke">Smoke Test (fast check)</option>
                <option value="real">Full Run (real dataset)</option>
              </select>
            </div>
            <div className="field-group">
              <label>GPUs</label>
              <select
                value={maxParallelGpus}
                onChange={(e) => setMaxParallelGpus(Number(e.target.value))}
              >
                <option value={1}>1 GPU</option>
                <option value={2}>2 GPUs</option>
              </select>
            </div>
            <label className="checkbox-card">
              <input
                type="checkbox"
                checked={optimizeOrder}
                onChange={(e) => setOptimizeOrder(e.target.checked)}
              />
              <span>Longest first</span>
            </label>
          </div>

          <div className="row-actions">
            <button
              type="submit"
              className="btn btn-primary"
              style={{ flex: 1 }}
              disabled={building || submittingBatch || repushing || selectedExpIds.size === 0}
            >
              {submittingBatch ? 'Submitting...' : 'Batch Build'}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={building || submittingBatch || repushing || selectedExpIds.size === 0}
              onClick={handleBuild}
            >
              {building ? 'Building...' : 'Build Now'}
            </button>
            {backend === 'kaggle' && (
              <button
                type="button"
                className="btn btn-secondary"
                disabled={building || submittingBatch || repushing}
                onClick={handleRepushLastBundle}
              >
                {repushing ? 'Re-running...' : 'Re-run Last'}
              </button>
            )}
          </div>
        </form>

        {expBatches.length > 0 && (
          <div className="subpanel mt-md">
            <div className="row-between mb-xs">
              <div className="subpanel-title" style={{ marginBottom: 0 }}>Batch Jobs</div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={checkingBatches || !expBatches.some((j) => isActiveJobStatus(j.status))}
                onClick={handleCheckAllExpBatches}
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
                  {expBatches.map((job) => {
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
                          {job.title && (
                            <div className="muted-sm" style={{ marginTop: 2 }}>
                              {job.title}
                            </div>
                          )}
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
                          {job.run_mode || 'real'} · {job.kind === 'experiment_repair' ? 'fix' : 'build'} · {job.provider} · {job.model}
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
                              onClick={() => handleImportExpBatch(job.batch_id)}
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
                              onClick={() => handleDeleteExpBatch(job.batch_id)}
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
                        {item.run_mode && (
                          <StatusPill
                            status={item.run_mode === 'real' ? 'ok' : 'partial'}
                            label={item.run_mode === 'real' ? 'Full' : 'Smoke'}
                          />
                        )}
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

        {buildResult &&
          ((Array.isArray(buildResult.assumptions) && buildResult.assumptions.length > 0) ||
            (Array.isArray(buildResult.risks) && buildResult.risks.length > 0)) && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Build Summary</div>
            {Array.isArray(buildResult.assumptions) && buildResult.assumptions.length > 0 && (
              <div className="mb-sm">
                <strong>Assumptions:</strong>
                <ul className="plain-list">
                  {buildResult.assumptions.map((a, i) => (
                    <li key={i}>{a}</li>
                  ))}
                </ul>
              </div>
            )}
            {Array.isArray(buildResult.risks) && buildResult.risks.length > 0 && (
              <div className="mb-sm">
                <strong>Risks:</strong>
                <ul className="plain-list">
                  {buildResult.risks.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Run Results & Fix Failed Jobs Panel */}
      <div className="card">
        <div className="card-header">
          <h3>Run Results &amp; Fix Failed Jobs</h3>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={loadingBundleStatus}
            onClick={() => fetchBundleStatus(bundleDir, { reportPath: selectedExpReportPath })}
          >
            {loadingBundleStatus ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>

        <div className="field-group mb-sm">
          <label htmlFor="failed-exp-run-select">Completed Experiment Run</label>
          <select
            id="failed-exp-run-select"
            value={selectedExpReportPath}
            disabled={loadingBundleStatus}
            onChange={(e) => {
              const nextPath = e.target.value;
              setSelectedExpReportPath(nextPath);
              if (!nextPath) {
                setBundleStatus(null);
                setSelectedFailedIds(new Set());
              } else {
                fetchBundleStatus(bundleDir, { reportPath: nextPath });
              }
            }}
          >
            <option value="">None</option>
            {availableExpReports.map((r) => (
              <option key={r.report_path} value={r.report_path}>
                {r.label}
              </option>
            ))}
          </select>
        </div>

        {!selectedExpReportPath ? (
          <p className="muted">Select a completed experiment run to view errors.</p>
        ) : (
          <>
            {bundleStatus?.exists && (
              <div className="mb-sm muted-sm">
                {allJobs.length} total job{allJobs.length === 1 ? '' : 's'},{' '}
                <strong>{failedJobs.length} failed</strong>
              </div>
            )}

            {allJobs.length > 0 && (
              <>
                <div className="table-wrap mb-sm">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Experiment</th>
                        <th>Mode</th>
                        <th>Dataset</th>
                        <th>Readiness</th>
                        <th>Time</th>
                        <th>Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {allJobs.map((job, idx) => {
                        const res = job.result && typeof job.result === 'object' ? job.result : {};
                        const rr =
                          res.readiness_report && typeof res.readiness_report === 'object'
                            ? res.readiness_report
                            : null;
                        const execMode =
                          res.execution_mode ||
                          (res.metrics?.proxy_mode || res.metrics?.dataset_source === 'synthetic'
                            ? 'synthetic'
                            : 'unknown');
                        const dataset =
                          res.dataset_used || res.metrics?.dataset_source || '—';
                        const modeStatus =
                          execMode === 'real' ? 'ok' : execMode === 'unknown' ? 'unknown' : 'partial';
                        const readyState =
                          job.status !== 'ok'
                            ? 'blocked'
                            : rr?.ready_for_full_run || 'unknown';
                        const readyPillStatus =
                          readyState === 'ready'
                            ? 'ok'
                            : readyState === 'needs_action'
                              ? 'partial'
                              : readyState === 'blocked'
                                ? 'error'
                                : 'unknown';
                        const readyLabel =
                          readyState === 'ready'
                            ? 'Ready'
                            : readyState === 'needs_action'
                              ? 'Needs Action'
                              : readyState === 'blocked'
                                ? 'Blocked'
                                : '—';
                        return (
                          <tr key={job.experiment_id || idx}>
                            <td className="mono">{job.experiment_id || job.script}</td>
                            <td>
                              <StatusPill status={modeStatus} label={execMode} />
                            </td>
                            <td className="mono">{dataset}</td>
                            <td>
                              <StatusPill status={readyPillStatus} label={readyLabel} />
                            </td>
                            <td className="mono">
                              {typeof job.elapsed_sec === 'number' ? `${job.elapsed_sec.toFixed(1)}s` : '—'}
                            </td>
                            <td>
                              <StatusPill status={job.status || 'unknown'} />
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {allJobs.some((j) => j.result?.readiness_report) && (
                  <div className="subpanel mb-sm">
                    <div className="subpanel-title">Smoke Readiness &amp; Recommended Actions</div>
                    <div className="panel-stack" style={{ gap: 10 }}>
                      {allJobs.map((job, idx) => {
                        const rr = job.result?.readiness_report;
                        if (!rr || typeof rr !== 'object' || job.status !== 'ok') return null;
                        const checks = rr.checks || {};
                        const actions = Array.isArray(rr.recommended_actions)
                          ? rr.recommended_actions
                          : [];
                        const pillFor = (st) => {
                          const s = String(st || '').toLowerCase();
                          if (['ok', 'ok_official', 'fits', 'not_required'].includes(s)) return 'ok';
                          if (['tight', 'fallback_synthetic', 'fallback_proxy'].includes(s)) return 'partial';
                          return 'error';
                        };
                        const detailEntries = [
                          ['Data', checks.data?.detail],
                          ['Weights', checks.weights?.detail],
                          ['Code', checks.code?.detail],
                          ['Compute', checks.compute?.detail],
                        ].filter(([, detail]) => Boolean(detail) && detail !== 'Not yet checked.');
                        return (
                          <div key={job.experiment_id || idx} className="failed-job-card">
                            <div className="failed-job-head">
                              <span className="mono cell-title">{job.experiment_id || job.script}</span>
                              <div className="row-actions" style={{ flexWrap: 'wrap' }}>
                                {checks.data?.status && (
                                  <StatusPill status={pillFor(checks.data.status)} label={`Data: ${checks.data.status}`} />
                                )}
                                {checks.weights?.status && (
                                  <StatusPill status={pillFor(checks.weights.status)} label={`Weights: ${checks.weights.status}`} />
                                )}
                                {checks.code?.status && (
                                  <StatusPill status={pillFor(checks.code.status)} label={`Code: ${checks.code.status}`} />
                                )}
                                {checks.compute?.status && (
                                  <StatusPill
                                    status={pillFor(checks.compute.status)}
                                    label={`Compute: ${checks.compute.status}${
                                      checks.compute.estimated_full_hours != null
                                        ? ` (~${checks.compute.estimated_full_hours}h)`
                                        : ''
                                    }`}
                                  />
                                )}
                              </div>
                            </div>
                            {detailEntries.length > 0 && (
                              <ul className="plain-list mt-xs muted-sm">
                                {detailEntries.map(([label, detail]) => (
                                  <li key={label}>
                                    <strong>{label}:</strong> {String(detail).slice(0, 260)}
                                  </li>
                                ))}
                              </ul>
                            )}
                            {actions.length > 0 && (
                              <ul className="plain-list mt-xs">
                                {actions.map((act, ai) => (
                                  <li key={ai}>{act}</li>
                                ))}
                              </ul>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </>
            )}

            {failedJobs.length === 0 ? (
              <p className="muted">No failed jobs in this run.</p>
            ) : (
              <form onSubmit={handleRepairBatch} className="form-stack">
                <div className="row-between">
                  <span className="muted-sm">
                    {selectedFailedIds.size} of {failedJobs.length} failed job
                    {failedJobs.length === 1 ? '' : 's'} selected
                  </span>
                  <div className="row-actions">
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() =>
                        setSelectedFailedIds(
                          new Set(failedJobs.map((j) => j.experiment_id).filter(Boolean))
                        )
                      }
                    >
                      Select All
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => setSelectedFailedIds(new Set())}
                    >
                      Clear
                    </button>
                  </div>
                </div>

                <div className="failed-jobs-list">
                  {failedJobs.map((job, idx) => {
                    const expId = job.experiment_id || `job-${idx}`;
                    const checked = selectedFailedIds.has(expId);
                    const snippet = job.error || job.stderr_tail || 'No error output captured.';
                    return (
                      <label key={expId} className={`failed-job-card ${checked ? 'selected' : ''}`}>
                        <div className="failed-job-head">
                          <div className="row-actions">
                            <input
                              type="checkbox"
                              checked={checked}
                              onChange={() => toggleFailedJob(expId)}
                            />
                            <span className="mono cell-title">{expId}</span>
                            {job.script && <span className="muted-sm mono">{job.script}</span>}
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
                    disabled={repairing || submittingBatch || selectedFailedIds.size === 0}
                  >
                    {submittingBatch ? 'Submitting...' : 'Batch Fix'}
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    disabled={repairing || submittingBatch || selectedFailedIds.size === 0}
                    onClick={handleRepairSelected}
                  >
                    {repairing ? 'Fixing...' : 'Fix Now'}
                  </button>
                </div>
              </form>
            )}
          </>
        )}
      </div>
    </div>
  );
}
