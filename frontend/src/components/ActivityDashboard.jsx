import React, { useCallback, useEffect, useState } from 'react';
import { api } from '../api.js';
import {
  StatusPill,
  extractStatusString,
  isActiveJobStatus,
  loadKaggleStatusCache,
  resolveModelValue,
  saveKaggleStatusCache,
} from './common.jsx';

function shortId(id) {
  const s = String(id || '');
  if (s.length <= 20) return s;
  return `${s.slice(0, 10)}…${s.slice(-6)}`;
}

export default function ActivityDashboard({
  activeRunId,
  activeConfig,
  refreshTrigger = 0,
  onJumpToStep,
  collapsed,
  onToggleCollapse,
}) {
  const [analysisBatches, setAnalysisBatches] = useState([]);
  const [probeBatches, setProbeBatches] = useState([]);
  const [expBatches, setExpBatches] = useState([]);
  const [kaggleSessions, setKaggleSessions] = useState([]);
  const [kaggleStatusMap, setKaggleStatusMap] = useState(() => loadKaggleStatusCache(activeRunId));
  const [refreshing, setRefreshing] = useState(false);
  const [checkingSection, setCheckingSection] = useState('');

  const analysisModelLabel =
    resolveModelValue(activeConfig.analysisModel, activeConfig.analysisCustomModel) || 'Default';
  const codegenModelLabel =
    resolveModelValue(activeConfig.codegenModel, activeConfig.codegenCustomModel) || 'Default';

  const expBundleDir = activeRunId ? `experiments/runs/${activeRunId}` : 'experiments/runner_bundle';

  const refreshAll = useCallback(
    async ({ pollActive = false, quiet = false } = {}) => {
      if (!quiet) setRefreshing(true);
      try {
        const [aRes, pRes, eRes, kRes] = await Promise.allSettled([
          activeRunId ? api.listAnalysisBatches(activeRunId) : Promise.resolve({ batches: [] }),
          api.listProbeBatches(activeRunId || undefined),
          api.listExperimentBatches(expBundleDir),
          activeRunId ? api.getRunKaggleSessions(activeRunId) : Promise.resolve({ sessions: [] }),
        ]);

        let aList =
          aRes.status === 'fulfilled' && Array.isArray(aRes.value?.batches) ? aRes.value.batches : [];
        let pList =
          pRes.status === 'fulfilled' && Array.isArray(pRes.value?.batches) ? pRes.value.batches : [];
        let eList =
          eRes.status === 'fulfilled' && Array.isArray(eRes.value?.batches) ? eRes.value.batches : [];
        const kList =
          kRes.status === 'fulfilled' && Array.isArray(kRes.value?.sessions) ? kRes.value.sessions : [];

        if (pollActive) {
          const activeAnalysis = aList.filter((b) => isActiveJobStatus(b.status));
          const activeProbes = pList.filter((b) => isActiveJobStatus(b.status));
          const activeExps = eList.filter((b) => isActiveJobStatus(b.status));

          if (activeAnalysis.length + activeProbes.length + activeExps.length > 0) {
            await Promise.allSettled([
              ...(activeRunId
                ? activeAnalysis.map((b) => api.checkAnalysisBatch(activeRunId, b.batch_id))
                : []),
              ...activeProbes.map((b) => api.checkProbeBatch(b.batch_id, activeRunId || undefined)),
              ...activeExps.map((b) => api.checkExperimentBatch(b.batch_id, expBundleDir)),
            ]);

            const [a2, p2, e2] = await Promise.allSettled([
              activeRunId ? api.listAnalysisBatches(activeRunId) : Promise.resolve({ batches: [] }),
              api.listProbeBatches(activeRunId || undefined),
              api.listExperimentBatches(expBundleDir),
            ]);
            if (a2.status === 'fulfilled' && Array.isArray(a2.value?.batches)) aList = a2.value.batches;
            if (p2.status === 'fulfilled' && Array.isArray(p2.value?.batches)) pList = p2.value.batches;
            if (e2.status === 'fulfilled' && Array.isArray(e2.value?.batches)) eList = e2.value.batches;
          }
        }

        setAnalysisBatches(aList);
        setProbeBatches(pList);
        setExpBatches(eList);
        setKaggleSessions(kList);
      } finally {
        if (!quiet) setRefreshing(false);
      }
    },
    [activeRunId]
  );

  useEffect(() => {
    setKaggleStatusMap(loadKaggleStatusCache(activeRunId));
    refreshAll({ pollActive: false, quiet: false });
  }, [refreshAll, refreshTrigger, activeRunId]);

  // Sync step statuses every 5 seconds
  useEffect(() => {
    const timer = setInterval(() => {
      refreshAll({ pollActive: true, quiet: true });
    }, 5000);
    return () => clearInterval(timer);
  }, [refreshAll]);

  const getKaggleStatus = (s) =>
    kaggleStatusMap[s.ref] || s.status || (s.imported ? 'completed' : 'queued');

  const handleCheckAnalysisSection = async () => {
    if (!activeRunId) return;
    const active = analysisBatches.filter((b) => isActiveJobStatus(b.status));
    if (active.length === 0) return;
    setCheckingSection('analysis');
    try {
      await Promise.allSettled(
        active.map((b) => api.checkAnalysisBatch(activeRunId, b.batch_id))
      );
      await refreshAll({ pollActive: false, quiet: true });
    } finally {
      setCheckingSection('');
    }
  };

  const handleCheckProbeSection = async () => {
    const active = probeBatches.filter((b) => isActiveJobStatus(b.status));
    if (active.length === 0) return;
    setCheckingSection('probe');
    try {
      await Promise.allSettled(
        active.map((b) => api.checkProbeBatch(b.batch_id, activeRunId || undefined))
      );
      await refreshAll({ pollActive: false, quiet: true });
    } finally {
      setCheckingSection('');
    }
  };

  const handleCheckExpSection = async () => {
    const active = expBatches.filter((b) => isActiveJobStatus(b.status));
    if (active.length === 0) return;
    setCheckingSection('exp');
    try {
      await Promise.allSettled(
        active.map((b) => api.checkExperimentBatch(b.batch_id, expBundleDir))
      );
      await refreshAll({ pollActive: false, quiet: true });
    } finally {
      setCheckingSection('');
    }
  };

  const handleCheckKaggleSection = async () => {
    const active = kaggleSessions.filter(
      (s) => s?.user && s?.slug && isActiveJobStatus(getKaggleStatus(s))
    );
    if (active.length === 0) return;
    setCheckingSection('kaggle');
    try {
      const results = await Promise.allSettled(
        active.map(async (s) => {
          const res = await api.getKaggleSession(
            s.user,
            s.slug,
            activeConfig.kaggleToken,
            activeRunId
          );
          return [s.ref, extractStatusString(res, 'checked')];
        })
      );
      const updates = {};
      results.forEach((r, idx) => {
        if (r.status === 'fulfilled') {
          updates[r.value[0]] = r.value[1];
        } else {
          updates[active[idx].ref] = 'error';
        }
      });
      if (Object.keys(updates).length > 0) {
        saveKaggleStatusCache(activeRunId, updates);
        setKaggleStatusMap((prev) => ({ ...prev, ...updates }));
      }
    } finally {
      setCheckingSection('');
    }
  };

  const activeAnalysisBatches = analysisBatches.filter((b) => isActiveJobStatus(b.status));
  const activeProbeBatches = probeBatches.filter((b) => isActiveJobStatus(b.status));
  const activeKaggleSessions = kaggleSessions.filter((s) => isActiveJobStatus(getKaggleStatus(s)));
  const activeExpBatches = expBatches.filter((b) => isActiveJobStatus(b.status));

  const activeCount =
    activeAnalysisBatches.length +
    activeProbeBatches.length +
    activeKaggleSessions.length +
    activeExpBatches.length;

  return (
    <aside
      className={`activity-rail${collapsed ? ' collapsed' : ''}`}
      aria-label="Model Activity Dashboard"
    >
      <div className="rail-collapsed-bar">
        <button
          type="button"
          className="rail-expand-btn"
          onClick={onToggleCollapse}
          title="Open Model Monitor"
        >
          <span className="mono">{activeCount > 0 ? `${activeCount}●` : '‹'}</span>
        </button>
      </div>

      <div className="rail-inner">
        <div className="rail-header">
          <div>
            <div className="topbar-kicker mono">MODEL MONITOR</div>
            <div className="rail-title">Active Jobs</div>
          </div>
          <div className="row-actions">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={refreshing}
              onClick={refreshAll}
              title="Refresh job lists"
            >
              {refreshing ? '...' : 'Refresh'}
            </button>
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={onToggleCollapse}
              title="Close Model Monitor"
            >
              &rsaquo;
            </button>
          </div>
        </div>

      <div className="rail-section">
        <div className="rail-section-head">
          <span>Selected Models</span>
          {activeCount > 0 && <StatusPill status="running" label={`${activeCount} active`} />}
        </div>
        <div className="rail-kv-list">
          <div className="rail-kv">
            <span className="muted-sm">Analysis</span>
            <span className="mono rail-kv-val">{analysisModelLabel}</span>
          </div>
          <div className="rail-kv">
            <span className="muted-sm">Codegen</span>
            <span className="mono rail-kv-val">{codegenModelLabel}</span>
          </div>
          <div className="rail-kv">
            <span className="muted-sm">Run On</span>
            <span className="mono rail-kv-val">{activeConfig.backend || 'kaggle'}</span>
          </div>
          <div className="rail-kv">
            <span className="muted-sm">Kaggle Key</span>
            <span className="mono rail-kv-val">
              {activeConfig.kaggleToken ? 'Set' : 'Default'}
            </span>
          </div>
        </div>
      </div>

      <div className="rail-scroll">
        {activeCount === 0 && (
          <div className="rail-section">
            <div className="muted-sm">No active jobs or runs.</div>
          </div>
        )}

        {/* Step 2: Active Analysis Batches */}
        {activeAnalysisBatches.length > 0 && (
          <div className="rail-section">
            <div className="rail-section-head">
              <button
                type="button"
                className="link-btn"
                onClick={() => onJumpToStep && onJumpToStep('runs')}
              >
                Step 02 · Analysis ({activeAnalysisBatches.length})
              </button>
              <button
                type="button"
                className="link-btn"
                disabled={checkingSection === 'analysis'}
                onClick={handleCheckAnalysisSection}
              >
                {checkingSection === 'analysis' ? 'Checking...' : 'Check status'}
              </button>
            </div>
            <div className="rail-job-list">
              {activeAnalysisBatches.map((job) => (
                <div key={job.batch_id} className="rail-job-card">
                  <div className="rail-job-top">
                    <span className="mono rail-job-model">{job.model}</span>
                    <StatusPill status={job.status} />
                  </div>
                  <div className="rail-job-meta">
                    <span className="mono" title={job.batch_id}>
                      {shortId(job.batch_id)}
                    </span>
                    <span>{job.paper_count ?? 0} papers</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Step 4: Active Probe Batches */}
        {activeProbeBatches.length > 0 && (
          <div className="rail-section">
            <div className="rail-section-head">
              <button
                type="button"
                className="link-btn"
                onClick={() => onJumpToStep && onJumpToStep('rerank')}
              >
                Step 03 · Probe Codegen ({activeProbeBatches.length})
              </button>
              <button
                type="button"
                className="link-btn"
                disabled={checkingSection === 'probe'}
                onClick={handleCheckProbeSection}
              >
                {checkingSection === 'probe' ? 'Checking...' : 'Check status'}
              </button>
            </div>
            <div className="rail-job-list">
              {activeProbeBatches.map((job) => (
                <div key={job.batch_id} className="rail-job-card">
                  <div className="rail-job-top">
                    <span className="mono rail-job-model">
                      {job.kind === 'probe_repair' ? 'fix' : 'gen'} · {job.model}
                    </span>
                    <StatusPill status={job.status} />
                  </div>
                  <div className="rail-job-meta">
                    <span className="mono" title={job.batch_id}>
                      {shortId(job.batch_id)}
                    </span>
                    <span>{job.script_count ?? 0} scripts</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Step 4: Active Kaggle Runs */}
        {activeKaggleSessions.length > 0 && (
          <div className="rail-section">
            <div className="rail-section-head">
              <button
                type="button"
                className="link-btn"
                onClick={() => onJumpToStep && onJumpToStep('rerank')}
              >
                Kaggle GPU Runs ({activeKaggleSessions.length})
              </button>
              <button
                type="button"
                className="link-btn"
                disabled={checkingSection === 'kaggle'}
                onClick={handleCheckKaggleSection}
              >
                {checkingSection === 'kaggle' ? 'Checking...' : 'Check status'}
              </button>
            </div>
            <div className="rail-job-list">
              {activeKaggleSessions.map((s) => {
                const st = getKaggleStatus(s);
                return (
                  <div key={s.ref} className="rail-job-card">
                    <div className="rail-job-top">
                      <span className="mono rail-job-model" title={s.ref}>
                        {shortId(s.slug || s.ref)}
                      </span>
                      <StatusPill status={st} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Step 5: Active Experiment Batches */}
        {activeExpBatches.length > 0 && (
          <div className="rail-section">
            <div className="rail-section-head">
              <button
                type="button"
                className="link-btn"
                onClick={() => onJumpToStep && onJumpToStep('experiments')}
              >
                Step 04 · Experiments ({activeExpBatches.length})
              </button>
              <button
                type="button"
                className="link-btn"
                disabled={checkingSection === 'exp'}
                onClick={handleCheckExpSection}
              >
                {checkingSection === 'exp' ? 'Checking...' : 'Check status'}
              </button>
            </div>
            <div className="rail-job-list">
              {activeExpBatches.map((job) => (
                <div key={job.batch_id} className="rail-job-card">
                  <div className="rail-job-top">
                    <span className="mono rail-job-model">
                      {job.kind === 'experiment_repair' ? 'fix' : 'build'} · {job.model}
                    </span>
                    <StatusPill status={job.status} />
                  </div>
                  <div className="rail-job-meta">
                    <span className="mono" title={job.batch_id}>
                      {shortId(job.batch_id)}
                    </span>
                    <span>{job.script_count ?? 0} scripts</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
      </div>
    </aside>
  );
}
