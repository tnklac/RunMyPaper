import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { StatusPill, isActiveJobStatus, resolveModelValue, supportsReasoningEffort } from './common.jsx';

export default function RunsPanel({
  activeRunId,
  model = '',
  customModel = '',
  reasoningEffort = '',
  onRefreshRuns,
  onAnalysisComplete,
  onActivityChange,
}) {
  const [runDetails, setRunDetails] = useState(null);
  const [loadingRun, setLoadingRun] = useState(false);
  const [uploadingId, setUploadingId] = useState('');
  const [analyzing, setAnalyzing] = useState(false);
  const [submittingBatch, setSubmittingBatch] = useState(false);
  const [batchJobs, setBatchJobs] = useState([]);
  const [checkingBatches, setCheckingBatches] = useState(false);
  const [busyBatchId, setBusyBatchId] = useState('');
  const [resume, setResume] = useState(true);
  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  const loadBatchJobs = async (runId) => {
    if (!runId) {
      setBatchJobs([]);
      return;
    }
    try {
      const res = await api.listAnalysisBatches(runId);
      setBatchJobs(Array.isArray(res?.batches) ? res.batches : []);
    } catch {
      // keep quiet if run has no batch file yet
    }
  };

  const loadRunDetails = async (runId) => {
    if (!runId) {
      setRunDetails(null);
      return;
    }
    setLoadingRun(true);
    setError('');
    try {
      const data = await api.getRun(runId);
      setRunDetails(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoadingRun(false);
    }
  };

  useEffect(() => {
    loadRunDetails(activeRunId);
    loadBatchJobs(activeRunId);
  }, [activeRunId]);

  const handlePdfUpload = async (paper, file) => {
    const paperId = typeof paper === 'string' ? paper : paper?.id;
    const label = (typeof paper === 'object' && paper?.title) || String(paperId || '').split('/').pop();
    if (!file || !activeRunId || !paperId) return;
    setError('');
    setStatusMsg('');
    setUploadingId(paperId);
    try {
      await api.uploadRunPdf(activeRunId, paperId, file);
      setStatusMsg(`Uploaded and parsed PDF for ${label}.`);
      await loadRunDetails(activeRunId);
      if (onRefreshRuns) await onRefreshRuns();
    } catch (err) {
      setError(`PDF upload failed for ${label}: ${err.message}`);
    } finally {
      setUploadingId('');
    }
  };

  const handleAnalyze = async () => {
    if (!activeRunId) return;
    setError('');
    setStatusMsg('');
    setAnalyzing(true);
    try {
      const payload = { resume };
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
      await api.analyzeRun(activeRunId, payload);
      setStatusMsg(`Analysis done for ${activeRunId}.`);
      if (onRefreshRuns) await onRefreshRuns();
      if (onAnalysisComplete) onAnalysisComplete();
    } catch (err) {
      setError(`Analysis failed: ${err.message}`);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleBatchAnalyze = async () => {
    if (!activeRunId) return;
    setError('');
    setStatusMsg('');
    setSubmittingBatch(true);
    try {
      const payload = { resume };
      const resolvedModel = resolveModelValue(model, customModel);
      if (resolvedModel) {
        payload.model = resolvedModel;
        if (reasoningEffort && supportsReasoningEffort(resolvedModel)) {
          payload.reasoning_effort = reasoningEffort;
        }
      }
      const res = await api.submitAnalysisBatch(activeRunId, payload);
      const batch = res?.batch;
      setStatusMsg(
        `Submitted ${batch?.provider || 'batch'} job (${batch?.batch_id || ''}) for ${batch?.paper_count ?? 0} paper(s).`
      );
      await loadBatchJobs(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Batch submit failed: ${err.message}`);
    } finally {
      setSubmittingBatch(false);
    }
  };

  const handleCheckAllBatches = async () => {
    if (!activeRunId) return;
    const active = batchJobs.filter((j) => isActiveJobStatus(j.status));
    if (active.length === 0) return;
    setError('');
    setStatusMsg('');
    setCheckingBatches(true);
    try {
      await Promise.allSettled(
        active.map((j) => api.checkAnalysisBatch(activeRunId, j.batch_id))
      );
      setStatusMsg(`Checked ${active.length} active batch job${active.length === 1 ? '' : 's'}.`);
      await loadBatchJobs(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Status check failed: ${err.message}`);
    } finally {
      setCheckingBatches(false);
    }
  };

  const handleImportBatch = async (batchId) => {
    if (!activeRunId || !batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      const res = await api.importAnalysisBatch(activeRunId, batchId);
      const count = Array.isArray(res?.analyses) ? res.analyses.length : 0;
      setStatusMsg(`Imported ${count} analyzed report${count === 1 ? '' : 's'} from batch.`);
      await loadBatchJobs(activeRunId);
      if (onActivityChange) onActivityChange();
      if (onRefreshRuns) await onRefreshRuns();
      if (onAnalysisComplete && count > 0) onAnalysisComplete();
    } catch (err) {
      setError(`Batch import failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  const handleDeleteBatch = async (batchId) => {
    if (!activeRunId || !batchId) return;
    setError('');
    setStatusMsg('');
    setBusyBatchId(batchId);
    try {
      await api.deleteAnalysisBatch(activeRunId, batchId);
      await loadBatchJobs(activeRunId);
      if (onActivityChange) onActivityChange();
    } catch (err) {
      setError(`Delete failed: ${err.message}`);
    } finally {
      setBusyBatchId('');
    }
  };

  if (!activeRunId) return null;

  const papers = runDetails?.papers || [];

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 02</div>
            <h2>
              Parse &amp; Analyze: <span className="mono">{activeRunId}</span>
            </h2>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => loadRunDetails(activeRunId)}
            disabled={loadingRun}
          >
            {loadingRun ? 'Loading...' : 'Refresh'}
          </button>
        </div>

        {error && <div className="alert alert-error">{error}</div>}
        {statusMsg && <div className="alert alert-success">{statusMsg}</div>}

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Paper</th>
                <th>Status</th>
                <th>Pages / Tables</th>
                <th>PDF</th>
              </tr>
            </thead>
            <tbody>
              {papers.map((p, idx) => {
                const isParsed = String(p.status).toLowerCase() === 'parsed';
                const isUploading = uploadingId === p.id;
                return (
                  <tr key={p.id || idx}>
                    <td className="mono">{p.rank ?? idx + 1}</td>
                    <td>
                      <div className="cell-title">{p.title || 'Untitled'}</div>
                    </td>
                    <td>
                      <StatusPill status={p.status || 'unknown'} />
                    </td>
                    <td className="mono">
                      {p.pages ?? 0}p / {p.tables ?? 0}t
                    </td>
                    <td>
                      <div className="row-actions">
                        {p.landing_page_url && (
                          <a
                            href={p.landing_page_url}
                            target="_blank"
                            rel="noreferrer"
                            className="btn btn-ghost btn-sm"
                          >
                            Link
                          </a>
                        )}
                        {!isParsed && (
                          <label className="btn btn-secondary btn-sm file-btn">
                            {isUploading ? 'Uploading...' : 'Upload PDF'}
                            <input
                              type="file"
                              accept="application/pdf"
                              disabled={isUploading}
                              onChange={(e) => {
                                const f = e.target.files?.[0];
                                if (f) handlePdfUpload(p, f);
                                e.target.value = '';
                              }}
                            />
                          </label>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="subpanel mt-md">
          <div className="subpanel-title">Analyze Papers</div>
          <div className="form-grid-2 align-end">
            <label className="checkbox-card">
              <input
                type="checkbox"
                checked={resume}
                onChange={(e) => setResume(e.target.checked)}
              />
              <span>Skip already analyzed</span>
            </label>
            <div className="row-actions">
              <button
                type="button"
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={analyzing || submittingBatch}
                onClick={handleBatchAnalyze}
              >
                {submittingBatch ? 'Submitting...' : 'Batch Analyze'}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={analyzing || submittingBatch}
                onClick={handleAnalyze}
              >
                {analyzing ? 'Analyzing...' : 'Run Now'}
              </button>
            </div>
          </div>

          {batchJobs.length > 0 && (
            <div className="mt-md">
              <div className="row-between mb-xs">
                <div className="subpanel-title" style={{ marginBottom: 0 }}>Batch Jobs</div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={checkingBatches || !batchJobs.some((j) => isActiveJobStatus(j.status))}
                  onClick={handleCheckAllBatches}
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
                      <th>Papers</th>
                      <th>Status</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchJobs.map((job) => {
                      const isBusy = busyBatchId === job.batch_id;
                      return (
                        <tr key={job.batch_id}>
                          <td className="mono">{job.batch_id}</td>
                          <td className="mono">
                            {job.provider} · {job.model}
                          </td>
                          <td>
                            {job.imported
                              ? `${job.imported_count ?? 0}/${job.paper_count ?? 0} imported`
                              : `${job.paper_count ?? 0} papers`}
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
                                onClick={() => handleImportBatch(job.batch_id)}
                              >
                                {isBusy ? 'Importing...' : 'Import Results'}
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-sm"
                                disabled={isBusy || checkingBatches || isActiveJobStatus(job.status)}
                                title={
                                  isActiveJobStatus(job.status)
                                    ? 'Cannot delete queued/running job'
                                    : 'Delete batch job'
                                }
                                onClick={() => handleDeleteBatch(job.batch_id)}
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

        </div>
      </div>
    </div>
  );
}
