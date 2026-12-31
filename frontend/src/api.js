export const API_BASE = (import.meta.env.VITE_API_BASE || '/api').replace(/\/+$/, '');

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const response = await fetch(url, options);
  const contentType = response.headers.get('content-type') || '';
  const isJson = contentType.includes('application/json');
  const body = isJson ? await response.json().catch(() => null) : await response.text().catch(() => '');

  if (!response.ok) {
    const detail =
      (body && typeof body === 'object' && (body.detail || body.message || body.error)) ||
      (typeof body === 'string' && body.trim()) ||
      `Request failed (${response.status})`;
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }

  return body;
}

function jsonPost(path, payload) {
  return request(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export const api = {
  getTopics: () => request('/papers/topics'),

  searchPapers: (payload) => jsonPost('/papers/search', payload),

  createRun: (payload) => jsonPost('/papers/runs', payload),

  listRuns: () => request('/papers/runs'),

  getRun: (runId) => request(`/papers/runs/${encodeURIComponent(runId)}`),

  uploadRunPdf: (runId, paperId, file) => {
    const shortId = String(paperId || '').split('/').filter(Boolean).pop() || String(paperId || '');
    return request(`/papers/runs/${encodeURIComponent(runId)}/${encodeURIComponent(shortId)}/pdf`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/pdf' },
      body: file,
    });
  },

  analyzeRun: (runId, payload) => jsonPost(`/papers/runs/${encodeURIComponent(runId)}/analyze`, payload),

  listAnalysisBatches: (runId) =>
    request(`/papers/runs/${encodeURIComponent(runId)}/analysis-batches`),

  submitAnalysisBatch: (runId, payload) =>
    jsonPost(`/papers/runs/${encodeURIComponent(runId)}/analyze-batch`, payload),

  checkAnalysisBatch: (runId, batchId) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    return request(`/papers/runs/${encodeURIComponent(runId)}/analysis-batches/${encodedBatch}`);
  },

  importAnalysisBatch: (runId, batchId) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    return jsonPost(`/papers/runs/${encodeURIComponent(runId)}/analysis-batches/${encodedBatch}/import`, {});
  },

  deleteAnalysisBatch: (runId, batchId) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    return request(`/papers/runs/${encodeURIComponent(runId)}/analysis-batches/${encodedBatch}`, {
      method: 'DELETE',
    });
  },

  getRunPlan: (runId) => request(`/papers/runs/${encodeURIComponent(runId)}/plan`),

  getReport: (reportPath) => request(`/reports?path=${encodeURIComponent(reportPath)}`),

  generateProbe: (payload) => jsonPost('/probes/generate', payload),

  runProbeBatch: (payload) => jsonPost('/probes/batch', payload),

  runAutoProbe: (payload) => jsonPost('/probes/run-auto', payload),

  runAutoProbeBatch: (payload) => jsonPost('/probes/run-auto-batch', payload),

  listProbeBatches: (runId) =>
    request(`/probes/batches${runId ? `?run_id=${encodeURIComponent(runId)}` : ''}`),

  checkProbeBatch: (batchId, runId) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    const suffix = runId ? `?run_id=${encodeURIComponent(runId)}` : '';
    return request(`/probes/batches/${encodedBatch}${suffix}`);
  },

  importProbeBatch: (batchId, payload) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    return jsonPost(`/probes/batches/${encodedBatch}/import`, payload || {});
  },

  deleteProbeBatch: (batchId, runId) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    const suffix = runId ? `?run_id=${encodeURIComponent(runId)}` : '';
    return request(`/probes/batches/${encodedBatch}${suffix}`, { method: 'DELETE' });
  },

  repushProbeBundle: (payload) => jsonPost('/probes/repush', payload),

  getFailedProbes: (runId, reportPath) => {
    const params = new URLSearchParams();
    if (runId) params.set('run_id', runId);
    if (reportPath) params.set('report_path', reportPath);
    const qs = params.toString();
    return request(`/probes/failed${qs ? `?${qs}` : ''}`);
  },

  repairProbes: (payload) => jsonPost('/probes/repair', payload),

  repairProbesBatch: (payload) => jsonPost('/probes/repair-batch', payload),

  importProbe: (payload) => jsonPost('/probes/import', payload),

  listRecentKaggleSessions: (token, limit = 10) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (token && token.trim()) params.set('token', token.trim());
    return request(`/kaggle/sessions/recent?${params.toString()}`);
  },

  getKaggleSession: (user, slug, token, runId) => {
    const params = new URLSearchParams();
    if (token && token.trim()) params.set('token', token.trim());
    if (runId) params.set('run_id', runId);
    const qs = params.toString();
    return request(
      `/kaggle/sessions/${encodeURIComponent(user)}/${encodeURIComponent(slug)}${qs ? `?${qs}` : ''}`
    );
  },

  getRunKaggleSessions: (runId) =>
    request(`/papers/runs/${encodeURIComponent(runId)}/kaggle-sessions`),

  deleteRunKaggleSession: (runId, user, slug) =>
    request(
      `/papers/runs/${encodeURIComponent(runId)}/kaggle-sessions/${encodeURIComponent(user)}/${encodeURIComponent(slug)}`,
      { method: 'DELETE' }
    ),

  importKaggleSession: (user, slug, payload) =>
    jsonPost(`/kaggle/sessions/${encodeURIComponent(user)}/${encodeURIComponent(slug)}/import`, payload),

  importExperimentKaggleSession: (user, slug, payload) =>
    jsonPost(`/experiments/kaggle-sessions/${encodeURIComponent(user)}/${encodeURIComponent(slug)}/import`, payload),

  repushExperimentBundle: (payload) => jsonPost('/experiments/repush', payload),

  listExperiments: (reportPath) =>
    request(`/experiments/list?report_path=${encodeURIComponent(reportPath)}`),

  buildExperiments: (payload) => jsonPost('/experiments/build', payload),

  buildExperimentsBatch: (payload) => jsonPost('/experiments/build-batch', payload),

  getExperimentBundleStatus: (bundleDir, runId, reportPath) => {
    const params = new URLSearchParams({ bundle_dir: bundleDir });
    if (runId) params.set('run_id', runId);
    if (reportPath) params.set('report_path', reportPath);
    return request(`/experiments/bundle-status?${params.toString()}`);
  },

  repairExperiments: (payload) => jsonPost('/experiments/repair', payload),

  repairExperimentsBatch: (payload) => jsonPost('/experiments/repair-batch', payload),

  listExperimentBatches: (bundleDir) =>
    request(`/experiments/batches${bundleDir ? `?bundle_dir=${encodeURIComponent(bundleDir)}` : ''}`),

  checkExperimentBatch: (batchId, bundleDir) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    const suffix = bundleDir ? `?bundle_dir=${encodeURIComponent(bundleDir)}` : '';
    return request(`/experiments/batches/${encodedBatch}${suffix}`);
  },

  importExperimentBatch: (batchId, payload) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    return jsonPost(`/experiments/batches/${encodedBatch}/import`, payload || {});
  },

  deleteExperimentBatch: (batchId, bundleDir, runId) => {
    const encodedBatch = String(batchId).split('/').map(encodeURIComponent).join('/');
    const params = new URLSearchParams();
    if (bundleDir) params.set('bundle_dir', bundleDir);
    if (runId) params.set('run_id', runId);
    const qs = params.toString();
    return request(`/experiments/batches/${encodedBatch}${qs ? `?${qs}` : ''}`, { method: 'DELETE' });
  },
};
