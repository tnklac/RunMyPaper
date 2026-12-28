import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { JsonPreview, ModelSelector, StatusPill, resolveModelValue } from './common.jsx';

export default function ExperimentRunnerPanel({
  activeReportPath,
  availableReports = [],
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
  const [model, setModel] = useState('');
  const [customModel, setCustomModel] = useState('');
  const [backend, setBackend] = useState('export_only');
  const [editingKaggleKey, setEditingKaggleKey] = useState(false);
  const [building, setBuilding] = useState(false);
  const [buildResult, setBuildResult] = useState(null);

  // Visual Repair Failed Jobs state
  const [repairBundleDir, setRepairBundleDir] = useState('experiments/runner_bundle');
  const [bundleStatus, setBundleStatus] = useState(null);
  const [loadingBundleStatus, setLoadingBundleStatus] = useState(false);
  const [selectedFailedIds, setSelectedFailedIds] = useState(() => new Set());
  const [repairModel, setRepairModel] = useState('');
  const [repairCustomModel, setRepairCustomModel] = useState('');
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
      setSelectedExpIds(new Set(list.map((e) => e.id)));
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

  const handleBuild = async (e) => {
    e.preventDefault();
    const chosenIds = orderedExps.filter((exp) => selectedExpIds.has(exp.id)).map((exp) => exp.id);
    if (chosenIds.length === 0) {
      setError('Select at least one experiment to build.');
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
      setStatusMsg(`Built unified run_experiments.py for ${chosenIds.length} experiments.`);
      const nextDir = outDir.trim();
      setRepairBundleDir(nextDir);
      await fetchBundleStatus(nextDir);
    } catch (err) {
      setError(`Build failed: ${err.message}`);
    } finally {
      setBuilding(false);
    }
  };

  const handleRepairSelected = async (e) => {
    e.preventDefault();
    const ids = [...selectedFailedIds];
    if (ids.length === 0) {
      setError('Select at least one failed job to repair.');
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
      const resolvedModel = resolveModelValue(repairModel, repairCustomModel);
      if (resolvedModel) payload.model = resolvedModel;
      if (repairBackend === 'kaggle' && kaggleToken && kaggleToken.trim()) {
        payload.kaggle_token = kaggleToken.trim();
      }
      const res = await api.repairExperiments(payload);
      setRepairResult(res);
      setStatusMsg(`Repaired & re-ran ${ids.length} selected job${ids.length === 1 ? '' : 's'}.`);
      await fetchBundleStatus(repairBundleDir.trim());
    } catch (err) {
      setError(`Repair failed: ${err.message}`);
    } finally {
      setRepairing(false);
    }
  };

  const failedJobs = Array.isArray(bundleStatus?.failed_jobs) ? bundleStatus.failed_jobs : [];
  const allJobs = Array.isArray(bundleStatus?.jobs) ? bundleStatus.jobs : [];

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 05</div>
            <h2>Experiment Runner &amp; Failed-Job Repair</h2>
            <p className="muted">
              Select &amp; prioritize experiments for your chosen paper, build{' '}
              <span className="mono">run_experiments.py</span>, and visually repair any failed jobs.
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
            <option value="">Select an analyzed paper report...</option>
            {availableReports.map((rp) => (
              <option key={rp} value={rp}>
                {rp.split('/').pop()}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={loadingExps || !reportPath.trim()}
            onClick={() => loadExperiments(reportPath)}
          >
            {loadingExps ? 'Loading...' : 'Load Experiments'}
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
                  onClick={() => setSelectedExpIds(new Set(orderedExps.map((e) => e.id)))}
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
                          .map((e) => e.id)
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
              <p className="muted">No experiments found in this report.</p>
            ) : (
              <div className="priority-list">
                {orderedExps.map((exp, idx) => {
                  const checked = selectedExpIds.has(exp.id);
                  return (
                    <div key={exp.id || idx} className={`priority-item ${checked ? 'selected' : ''}`}>
                      <div className="priority-left">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleExp(exp.id)}
                        />
                        <span className="mono priority-rank">#{idx + 1}</span>
                        <div>
                          <div className="cell-title">
                            <span className="mono muted-sm">{exp.id}</span> {exp.experiment}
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

        <form onSubmit={handleBuild} className="form-stack mt-md">
          <div className="form-grid-4 align-end">
            <div className="field-group">
              <label>Bundle Output Directory</label>
              <input
                type="text"
                value={outDir}
                onChange={(e) => setOutDir(e.target.value)}
                required
              />
            </div>
            <div className="field-group">
              <label>Max Parallel GPUs</label>
              <select
                value={maxParallelGpus}
                onChange={(e) => setMaxParallelGpus(Number(e.target.value))}
              >
                <option value={1}>1 GPU (T4 16GB)</option>
                <option value={2}>2 GPUs (2&times; T4 16GB)</option>
              </select>
            </div>
            <div className="field-group">
              <label>Backend</label>
              <select value={backend} onChange={(e) => setBackend(e.target.value)}>
                <option value="export_only">Export Only</option>
                <option value="local">Local</option>
                <option value="kaggle">Kaggle 2&times;T4</option>
              </select>
            </div>
            <ModelSelector
              id="runner-model-select"
              value={model}
              customValue={customModel}
              onChange={setModel}
              onCustomChange={setCustomModel}
            />
          </div>

          <div className="row-between">
            <label className="checkbox-card">
              <input
                type="checkbox"
                checked={optimizeOrder}
                onChange={(e) => setOptimizeOrder(e.target.checked)}
              />
              <span>Optimize parallel order (LPT)</span>
            </label>

            <div className="kaggle-inherit-note">
              <span className="muted-sm">
                Using Kaggle API Key from Step 4 ({kaggleToken ? 'configured' : 'blank — uses .env'})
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
                <label>Kaggle API Key (shared with Step 4)</label>
                <input
                  type="password"
                  placeholder="KGAT_... (uses .env if blank)"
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
              disabled={building || selectedExpIds.size === 0}
            >
              {building
                ? 'Building & Running...'
                : `Build & Run Experiments (${selectedExpIds.size})`}
            </button>
          </div>
        </form>

        {buildResult && (
          <div className="subpanel mt-md">
            <div className="subpanel-title">Build Manifest &amp; Risks</div>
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

      {/* Visual Repair Failed Jobs Panel */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3>Repair Failed Jobs</h3>
            <p className="muted">
              Inspect bundle status, select failed jobs to patch, and re-run them cleanly.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={loadingBundleStatus || !repairBundleDir.trim()}
            onClick={() => fetchBundleStatus(repairBundleDir)}
          >
            {loadingBundleStatus ? 'Refreshing...' : 'Refresh Failed Jobs'}
          </button>
        </div>

        <div className="parse-bar">
          <input
            type="text"
            placeholder="Bundle directory (e.g. experiments/runner_bundle)"
            value={repairBundleDir}
            onChange={(e) => setRepairBundleDir(e.target.value)}
          />
          <button
            type="button"
            className="btn btn-ghost"
            disabled={loadingBundleStatus || !repairBundleDir.trim()}
            onClick={() => fetchBundleStatus(repairBundleDir)}
          >
            Load Status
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
              <span>No <span className="mono">experiments_report.json</span> found in this directory yet.</span>
            )}
          </div>
        )}

        {failedJobs.length > 0 && (
          <form onSubmit={handleRepairSelected} className="form-stack">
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
                <label>Backend</label>
                <select value={repairBackend} onChange={(e) => setRepairBackend(e.target.value)}>
                  <option value="export_only">Export Only</option>
                  <option value="local">Local</option>
                  <option value="kaggle">Kaggle 2&times;T4</option>
                </select>
              </div>
              <ModelSelector
                id="repair-model-select"
                value={repairModel}
                customValue={repairCustomModel}
                onChange={setRepairModel}
                onCustomChange={setRepairCustomModel}
              />
              <div>
                <button
                  type="submit"
                  className="btn btn-primary"
                  style={{ width: '100%' }}
                  disabled={repairing || selectedFailedIds.size === 0}
                >
                  {repairing ? 'Repairing...' : `Repair & Re-run Selected Jobs (${selectedFailedIds.size})`}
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
