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

  uploadRunPdf: (runId, paperId, file) =>
    request(`/papers/runs/${encodeURIComponent(runId)}/${encodeURIComponent(paperId)}/pdf`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/pdf' },
      body: file,
    }),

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

  repushProbeBundle: (payload) => jsonPost('/probes/repush', payload),

  getFailedProbes: (runId) =>
    request(`/probes/failed${runId ? `?run_id=${encodeURIComponent(runId)}` : ''}`),

  repairProbes: (payload) => jsonPost('/probes/repair', payload),

  repairProbesBatch: (payload) => jsonPost('/probes/repair-batch', payload),

  importProbe: (payload) => jsonPost('/probes/import', payload),

  listRecentKaggleSessions: (token, limit = 10) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (token && token.trim()) params.set('token', token.trim());
    return request(`/kaggle/sessions/recent?${params.toString()}`);
  },

  getKaggleSession: (user, slug, token) => {
    const suffix = token && token.trim() ? `?token=${encodeURIComponent(token.trim())}` : '';
    return request(`/kaggle/sessions/${encodeURIComponent(user)}/${encodeURIComponent(slug)}${suffix}`);
  },

  getRunKaggleSessions: (runId) =>
    request(`/papers/runs/${encodeURIComponent(runId)}/kaggle-sessions`),

  importKaggleSession: (user, slug, payload) =>
    jsonPost(`/kaggle/sessions/${encodeURIComponent(user)}/${encodeURIComponent(slug)}/import`, payload),

  listExperiments: (reportPath) =>
    request(`/experiments/list?report_path=${encodeURIComponent(reportPath)}`),

  buildExperiments: (payload) => jsonPost('/experiments/build', payload),

  buildExperimentsBatch: (payload) => jsonPost('/experiments/build-batch', payload),

  getExperimentBundleStatus: (bundleDir) =>
    request(`/experiments/bundle-status?bundle_dir=${encodeURIComponent(bundleDir)}`),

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
};
