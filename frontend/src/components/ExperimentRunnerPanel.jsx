import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { JsonPreview, ModelSelector, StatusPill, resolveModelValue } from './common.jsx';

function getExpId(exp) {
  return exp?.experiment_id || exp?.id || '';
}

export default function ExperimentRunnerPanel({
  activeReportPath,
  availableReports = [],
  rankedPapers = [],
  model = '',
  customModel = '',
  onModelChange,
  onCustomModelChange,
  kaggleToken = '',
  onKaggleTokenChange,
}) {
  const [reportPath, setReportPath] = useState(activeReportPath || '');
  const [loadingExps, setLoadingExps] = useState(false);
  const [expPayload, setExpPayload] = useState(null);
  const [orderedExps, setOrderedExps] = useState([]);
  const [selectedExpIds, setSelectedExpIds] = useState(() => new Set());

  // Build & Run state
  const [outDir, setOutDir] = useState('experiments/runner_bundle');
  const [optimizeOrder, setOptimizeOrder] = useState(true);
  const [maxParallelGpus, setMaxParallelGpus] = useState(2);
  const [backend, setBackend] = useState('export_only');
  const [editingKaggleKey, setEditingKaggleKey] = useState(false);
  const [building, setBuilding] = useState(false);
  const [submittingBatch, setSubmittingBatch] = useState(false);
  const [expBatches, setExpBatches] = useState([]);
  const [busyBatchId, setBusyBatchId] = useState('');
  const [buildResult, setBuildResult] = useState(null);

  // Visual Repair Failed Jobs state
  const [repairBundleDir, setRepairBundleDir] = useState('experiments/runner_bundle');
  const [bundleStatus, setBundleStatus] = useState(null);
  const [loadingBundleStatus, setLoadingBundleStatus] = useState(false);
  const [selectedFailedIds, setSelectedFailedIds] = useState(() => new Set());
  const [repairBackend, setRepairBackend] = useState('export_only');
  const [repairing, setRepairing] = useState(false);
  const [repairResult, setRepairResult] = useState(null);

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

  const fetchBundleStatus = async (targetDir) => {
    const dir = (targetDir || repairBundleDir || '').trim();
    if (!dir) return;
    setLoadingBundleStatus(true);
    try {
      const data = await api.getExperimentBundleStatus(dir);
      setBundleStatus(data);
      const failed = Array.isArray(data?.failed_jobs) ? data.failed_jobs : [];
      setSelectedFailedIds(new Set(failed.map((j) => j.experiment_id).filter(Boolean)));
    } catch (err) {
      setError(`Failed to load bundle status: ${err.message}`);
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

  const fetchExperimentBatches = async (targetDir = outDir) => {
    const clean = (targetDir || '').trim();
    if (!clean) return;
    try {
      const res = await api.listExperimentBatches(clean);
      setExpBatches(Array.isArray(res?.batches) ? res.batches : []);
    } catch {
      // keep quiet if no experiment batches yet
    }
  };

  useEffect(() => {
    fetchExperimentBatches(outDir);
  }, [outDir]);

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
        out_dir: outDir.trim(),
        optimize_order: optimizeOrder,
        max_parallel_gpus: Number(maxParallelGpus),
        backend,
      };
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      if (backend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.buildExperiments(payload);
      setBuildResult(res);
      setStatusMsg(`Built ${chosenIds.length} experiment${chosenIds.length === 1 ? '' : 's'}.`);
      const nextDir = outDir.trim();
      setRepairBundleDir(nextDir);
      await fetchBundleStatus(nextDir);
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
        out_dir: outDir.trim(),
        optimize_order: optimizeOrder,
        max_parallel_gpus: Number(maxParallelGpus) || 2,
        backend,
      };
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      const res = await api.buildExperimentsBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} build job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? ids.length
        } experiment(s).`
      );
      await fetchExperimentBatches(outDir.trim());
    } catch (err) {
      setError(`Batch build submit failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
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
        bundle_dir: repairBundleDir.trim(),
        report_path: bundleStatus?.report_path || `${repairBundleDir.trim().replace(/\/+$/, '')}/experiments_report.json`,
        experiment_ids: ids,
        only_failed: true,
        backend: repairBackend,
      };
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      const res = await api.repairExperimentsBatch(payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} repair job (${batch?.batch_id || ''}) for ${
          batch?.script_count ?? ids.length
        } job(s).`
      );
      await fetchExperimentBatches(repairBundleDir.trim());
    } catch (err) {
      setError(`Batch repair submit failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleCheckExpBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      const res = await api.checkExperimentBatch(batchId, outDir.trim());
      setStatusMsg(`Experiment batch ${batchId}: ${res?.batch?.status || 'unknown'}`);
      await fetchExperimentBatches(outDir.trim());
    } catch (err) {
      setError(`Batch status check failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  const handleImportExpBatch = async (batchId) => {
    if (!batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      const payload = {
        bundle_dir: outDir.trim(),
        backend,
        run_after_import: backend !== 'export_only',
      };
      if (backend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.importExperimentBatch(batchId, payload);
      setBuildResult(res);
      const count = Array.isArray(res?.jobs) ? res.jobs.length : 0;
      setStatusMsg(
        `Imported ${count} experiment script${count === 1 ? '' : 's'}${
          res?.run ? ` and ran on ${backend}.` : '.'
        }`
      );
      await fetchExperimentBatches(outDir.trim());
      await fetchBundleStatus(outDir.trim());
    } catch (err) {
      setError(`Batch import failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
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
        bundle_dir: repairBundleDir.trim(),
        report_path: bundleStatus?.report_path || `${repairBundleDir.trim().replace(/\/+$/, '')}/experiments_report.json`,
        experiment_ids: ids,
        only_failed: true,
        backend: repairBackend,
      };
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) payload.model = resolvedModel;
      if (repairBackend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.repairExperiments(payload);
      setRepairResult(res);
      setStatusMsg(`Fixed & re-ran ${ids.length} job${ids.length === 1 ? '' : 's'}.`);
      await fetchBundleStatus(repairBundleDir.trim());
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
    return match?.title ? `${match.title} (${file})` : file;
  };

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 05</div>
            <h2>Run Experiments</h2>
            <p className="muted">
              Pick the experiments you want to run first.
            </p>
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
              <div>
                <div className="cell-title">{expPayload.title || 'Paper Report'}</div>
                <div className="mono muted-sm">{expPayload.paper_id}</div>
              </div>
              <div className="row-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => setSelectedExpIds(new Set(orderedExps.map((e) => getExpId(e)).filter(Boolean)))}
                >
                  Select All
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
                  Clear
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
          <div className="form-grid-4 align-end">
            <div className="field-group">
              <label>Output Folder</label>
              <input
                type="text"
                value={outDir}
                onChange={(e) => setOutDir(e.target.value)}
                required
              />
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
            <div className="field-group">
              <label>Run On</label>
              <select value={backend} onChange={(e) => setBackend(e.target.value)}>
                <option value="export_only">Export Only</option>
                <option value="local">Local</option>
                <option value="kaggle">Kaggle 2&times;T4</option>
              </select>
            </div>
            <ModelSelector
              id="runner-model-select"
              label="Codegen Model"
              value={model}
              customValue={customModel}
              onChange={(val) => onModelChange && onModelChange(val)}
              onCustomChange={(val) => onCustomModelChange && onCustomModelChange(val)}
            />
          </div>

          <div className="row-between">
            <label className="checkbox-card">
              <input
                type="checkbox"
                checked={optimizeOrder}
                onChange={(e) => setOptimizeOrder(e.target.checked)}
              />
              <span>Run longest jobs first</span>
            </label>

            <div className="kaggle-inherit-note">
              <span className="muted-sm">
                Using Session Kaggle API Key ({kaggleToken ? 'set' : 'uses .env'})
              </span>
              <button
                type="button"
                className="link-btn"
                onClick={() => setEditingKaggleKey((v) => !v)}
              >
                {editingKaggleKey ? 'Hide' : 'Edit'}
              </button>
            </div>
          </div>

          {editingKaggleKey && (
            <div className="subpanel">
              <div className="field-group">
                <label>Kaggle API Key</label>
                <input
                  type="password"
                  placeholder="KGAT_... (optional, uses .env)"
                  value={kaggleToken}
                  onChange={(e) => onKaggleTokenChange && onKaggleTokenChange(e.target.value)}
                />
              </div>
            </div>
          )}

          <div className="form-actions">
            <button
              type="submit"
              className="btn btn-primary"
              disabled={building || submittingBatch || selectedExpIds.size === 0}
              title="Recommended: generate experiment scripts via OpenAI or Gemini Batch API (50% lower cost)"
            >
              {submittingBatch ? 'Submitting Batch...' : 'Batch Build (50% off)'}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={building || submittingBatch || selectedExpIds.size === 0}
              onClick={handleBuild}
            >
              {building ? 'Building & Running...' : 'Build & Run Now'}
            </button>
          </div>
        </form>

        {expBatches.length > 0 && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Batch Codegen Jobs (OpenAI / Gemini)</div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Batch ID</th>
                    <th>Type / Model</th>
                    <th>Scripts</th>
                    <th>Status</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {expBatches.map((job) => {
                    const isBusy = busyBatchId === job.batch_id;
                    return (
                      <tr key={job.batch_id}>
                        <td className="mono">{job.batch_id}</td>
                        <td className="mono">
                          {job.kind === 'experiment_repair' ? 'repair' : 'build'} · {job.provider} · {job.model}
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
                              onClick={() => handleCheckExpBatch(job.batch_id)}
                            >
                              {isBusy ? 'Checking...' : 'Check Status'}
                            </button>
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={isBusy || job.status !== 'completed'}
                              onClick={() => handleImportExpBatch(job.batch_id)}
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

        {buildResult && (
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
            <JsonPreview title="Full Build Response" data={buildResult} />
          </div>
        )}
      </div>

      {/* Fix Failed Jobs Panel */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3>Fix Failed Jobs</h3>
            <p className="muted">
              Select failed jobs to automatically fix and re-run.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={loadingBundleStatus || !repairBundleDir.trim()}
            onClick={() => fetchBundleStatus(repairBundleDir)}
          >
            {loadingBundleStatus ? 'Refreshing...' : 'Refresh'}
          </button>
        </div>

        <div className="parse-bar">
          <input
            type="text"
            placeholder="Output folder (e.g. experiments/runner_bundle)"
            value={repairBundleDir}
            onChange={(e) => setRepairBundleDir(e.target.value)}
          />
          <button
            type="button"
            className="btn btn-ghost"
            disabled={loadingBundleStatus || !repairBundleDir.trim()}
            onClick={() => fetchBundleStatus(repairBundleDir)}
          >
            Load
          </button>
        </div>

        {bundleStatus && (
          <div className="mb-sm muted-sm">
            {bundleStatus.exists ? (
              <span>
                Report: <span className="mono">{bundleStatus.report_path}</span> &bull;{' '}
                {allJobs.length} total job{allJobs.length === 1 ? '' : 's'},{' '}
                <strong>{failedJobs.length} failed</strong>
              </span>
            ) : (
              <span>No run results found in this folder yet.</span>
            )}
          </div>
        )}

        {failedJobs.length > 0 && (
          <form onSubmit={handleRepairBatch} className="form-stack">
            <div className="row-between">
              <span className="muted-sm">
                {selectedFailedIds.size} of {failedJobs.length} failed job{failedJobs.length === 1 ? '' : 's'} selected
              </span>
              <div className="row-actions">
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() =>
                    setSelectedFailedIds(new Set(failedJobs.map((j) => j.experiment_id).filter(Boolean)))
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
                      </div>
                      <StatusPill status={job.status || 'error'} />
                    </div>
                    <pre className="failed-job-snippet">{snippet}</pre>
                  </label>
                );
              })}
            </div>

            <div className="form-grid-3 align-end">
              <div className="field-group">
                <label>Run On</label>
                <select value={repairBackend} onChange={(e) => setRepairBackend(e.target.value)}>
                  <option value="export_only">Export Only</option>
                  <option value="local">Local</option>
                  <option value="kaggle">Kaggle 2&times;T4</option>
                </select>
              </div>
              <ModelSelector
                id="repair-model-select"
                label="Codegen Model"
                value={model}
                customValue={customModel}
                onChange={(val) => onModelChange && onModelChange(val)}
                onCustomChange={(val) => onCustomModelChange && onCustomModelChange(val)}
              />
              <div className="row-actions">
                <button
                  type="submit"
                  className="btn btn-primary"
                  style={{ flex: 1 }}
                  disabled={repairing || submittingBatch || selectedFailedIds.size === 0}
                  title="Recommended: repair selected jobs via OpenAI or Gemini Batch API (50% lower cost)"
                >
                  {submittingBatch ? 'Submitting...' : 'Batch Fix (50% off)'}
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
            </div>
          </form>
        )}

        <JsonPreview title="Repair Result" data={repairResult} />
      </div>
    </div>
  );
}
