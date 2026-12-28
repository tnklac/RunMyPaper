import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { JsonPreview, ModelSelector, StatusPill, resolveModelValue } from './common.jsx';

export default function RunsPanel({
  activeRunId,
  onRefreshRuns,
  onAnalysisComplete,
}) {
  const [runDetails, setRunDetails] = useState(null);
  const [loadingRun, setLoadingRun] = useState(false);
  const [uploadingId, setUploadingId] = useState('');
  const [analyzing, setAnalyzing] = useState(false);
  const [resume, setResume] = useState(true);
  const [model, setModel] = useState('');
  const [customModel, setCustomModel] = useState('');
  const [analysisResult, setAnalysisResult] = useState(null);
  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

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
    setAnalysisResult(null);
    loadRunDetails(activeRunId);
  }, [activeRunId]);

  const handlePdfUpload = async (paperId, file) => {
    if (!file || !activeRunId) return;
    setError('');
    setStatusMsg('');
    setUploadingId(paperId);
    try {
      await api.uploadRunPdf(activeRunId, paperId, file);
      setStatusMsg(`Uploaded and parsed PDF for ${paperId}.`);
      await loadRunDetails(activeRunId);
      if (onRefreshRuns) await onRefreshRuns();
    } catch (err) {
      setError(`PDF upload failed for ${paperId}: ${err.message}`);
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
      if (resolvedModel) payload.model = resolvedModel;
      const res = await api.analyzeRun(activeRunId, payload);
      setAnalysisResult(res);
      setStatusMsg(`Analysis completed for run ${activeRunId}.`);
      if (onRefreshRuns) await onRefreshRuns();
      if (onAnalysisComplete) onAnalysisComplete();
    } catch (err) {
      setError(`Analysis failed: ${err.message}`);
    } finally {
      setAnalyzing(false);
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
            <p className="muted">
              Review PDF parse status (upload missing PDFs if needed), then run LLM analysis across parsed papers.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            onClick={() => loadRunDetails(activeRunId)}
            disabled={loadingRun}
          >
            {loadingRun ? 'Loading...' : 'Reload'}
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
                <th>Parse Status</th>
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
                      <div className="mono muted-sm">{p.id}</div>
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
                                if (f) handlePdfUpload(p.id, f);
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
          <div className="form-grid-3 align-end">
            <ModelSelector
              id="runs-model-select"
              value={model}
              customValue={customModel}
              onChange={setModel}
              onCustomChange={setCustomModel}
            />
            <label className="checkbox-card">
              <input
                type="checkbox"
                checked={resume}
                onChange={(e) => setResume(e.target.checked)}
              />
              <span>Resume existing</span>
            </label>
            <div>
              <button
                type="button"
                className="btn btn-primary"
                style={{ width: '100%' }}
                disabled={analyzing}
                onClick={handleAnalyze}
              >
                {analyzing ? 'Analyzing Papers...' : 'Analyze Papers'}
              </button>
            </div>
          </div>
          <JsonPreview title="Analysis Output" data={analysisResult} />
        </div>
      </div>
    </div>
  );
}
