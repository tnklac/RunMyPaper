import React, { useCallback, useEffect, useState } from 'react';
import { api } from '../api.js';
import { StatusPill, resolveModelValue } from './common.jsx';

function shortId(id) {
  const s = String(id || '');
  if (s.length <= 20) return s;
  return `${s.slice(0, 10)}…${s.slice(-6)}`;
}

export default function ActivityDashboard({
  activeRunId,
  activeConfig,
  onJumpToStep,
  collapsed,
  onToggleCollapse,
}) {
  const [analysisBatches, setAnalysisBatches] = useState([]);
  const [probeBatches, setProbeBatches] = useState([]);
  const [expBatches, setExpBatches] = useState([]);
  const [kaggleSessions, setKaggleSessions] = useState([]);
  const [kaggleStatusMap, setKaggleStatusMap] = useState({});
  const [refreshing, setRefreshing] = useState(false);
  const [busyKey, setBusyKey] = useState('');
  const [lastUpdated, setLastUpdated] = useState('');

  const analysisModelLabel =
    resolveModelValue(activeConfig.analysisModel, activeConfig.analysisCustomModel) || 'Default';
  const codegenModelLabel =
    resolveModelValue(activeConfig.codegenModel, activeConfig.codegenCustomModel) || 'Default';

  const refreshAll = useCallback(async () => {
    setRefreshing(true);
    try {
      const [aRes, pRes, eRes, kRes] = await Promise.allSettled([
        activeRunId ? api.listAnalysisBatches(activeRunId) : Promise.resolve({ batches: [] }),
        api.listProbeBatches(activeRunId || undefined),
        api.listExperimentBatches('experiments/runner_bundle'),
        activeRunId ? api.getRunKaggleSessions(activeRunId) : Promise.resolve({ sessions: [] }),
      ]);

      setAnalysisBatches(
        aRes.status === 'fulfilled' && Array.isArray(aRes.value?.batches) ? aRes.value.batches : []
      );
      setProbeBatches(
        pRes.status === 'fulfilled' && Array.isArray(pRes.value?.batches) ? pRes.value.batches : []
      );
      setExpBatches(
        eRes.status === 'fulfilled' && Array.isArray(eRes.value?.batches) ? eRes.value.batches : []
      );
      setKaggleSessions(
        kRes.status === 'fulfilled' && Array.isArray(kRes.value?.sessions) ? kRes.value.sessions : []
      );
      setLastUpdated(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }));
    } finally {
      setRefreshing(false);
    }
  }, [activeRunId]);

  useEffect(() => {
    setKaggleStatusMap({});
    refreshAll();
  }, [refreshAll]);

  const handleCheckAnalysis = async (batchId) => {
    if (!activeRunId) return;
    setBusyKey(`a:${batchId}`);
    try {
      await api.checkAnalysisBatch(activeRunId, batchId);
      await refreshAll();
    } finally {
      setBusyKey('');
    }
  };

  const handleCheckProbe = async (batchId) => {
    setBusyKey(`p:${batchId}`);
    try {
      await api.checkProbeBatch(batchId, activeRunId || undefined);
      await refreshAll();
    } finally {
      setBusyKey('');
    }
  };

  const handleCheckExp = async (batchId) => {
    setBusyKey(`e:${batchId}`);
    try {
      await api.checkExperimentBatch(batchId, 'experiments/runner_bundle');
      await refreshAll();
    } finally {
      setBusyKey('');
    }
  };

  const handleCheckKaggle = async (session) => {
    if (!session?.user || !session?.slug) return;
    const key = `k:${session.ref}`;
    setBusyKey(key);
    try {
      const res = await api.getKaggleSession(session.user, session.slug, activeConfig.kaggleToken);
      const st = res?.status || res?.session?.status || 'checked';
      setKaggleStatusMap((prev) => ({ ...prev, [session.ref]: st }));
    } catch {
      setKaggleStatusMap((prev) => ({ ...prev, [session.ref]: 'error' }));
    } finally {
      setBusyKey('');
    }
  };

  const activeCount =
    analysisBatches.filter((b) => ['pending', 'running'].includes(b.status)).length +
    probeBatches.filter((b) => ['pending', 'running'].includes(b.status)).length +
    expBatches.filter((b) => ['pending', 'running'].includes(b.status)).length;

  const totalCount =
    analysisBatches.length + probeBatches.length + expBatches.length + kaggleSessions.length;

  if (collapsed) {
    return (
      <aside className="activity-rail collapsed" aria-label="Model Activity">
        <button
          type="button"
          className="rail-expand-btn"
          onClick={onToggleCollapse}
          title="Open Model Activity Dashboard"
        >
          <span className="mono">{activeCount > 0 ? `${activeCount}●` : '☰'}</span>
        </button>
      </aside>
    );
  }

  return (
    <aside className="activity-rail" aria-label="Model Activity Dashboard">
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
            title="Hide panel"
          >
            &times;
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
            <span className="muted-sm">Kaggle Key</span>
            <span className="mono rail-kv-val">
              {activeConfig.kaggleToken ? 'Custom key' : '.env'}
            </span>
          </div>
        </div>
      </div>

      <div className="rail-scroll">
        {/* Step 2: Analysis Batches */}
        <div className="rail-section">
          <div className="rail-section-head">
            <button
              type="button"
              className="link-btn"
              onClick={() => onJumpToStep && onJumpToStep('runs')}
            >
              Step 02 · Analysis ({analysisBatches.length})
            </button>
          </div>
          {analysisBatches.length === 0 ? (
            <div className="muted-sm">No analysis batches yet.</div>
          ) : (
            <div className="rail-job-list">
              {analysisBatches.slice(0, 4).map((job) => {
                const key = `a:${job.batch_id}`;
                return (
                  <div key={job.batch_id} className="rail-job-card">
                    <div className="rail-job-top">
                      <span className="mono rail-job-model">{job.model}</span>
                      <StatusPill status={job.status} />
                    </div>
                    <div className="rail-job-meta">
                      <span className="mono" title={job.batch_id}>
                        {shortId(job.batch_id)}
                      </span>
                      <span>
                        {job.imported
                          ? `${job.imported_count ?? 0}/${job.paper_count ?? 0} imported`
                          : `${job.paper_count ?? 0} papers`}
                      </span>
                    </div>
                    <div className="rail-job-actions">
                      <button
                        type="button"
                        className="link-btn"
                        disabled={busyKey === key}
                        onClick={() => handleCheckAnalysis(job.batch_id)}
                      >
                        {busyKey === key ? 'Checking...' : 'Check status'}
                      </button>
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => onJumpToStep && onJumpToStep('runs')}
                      >
                        Open Step 2 →
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Step 4: Probe Batches */}
        <div className="rail-section">
          <div className="rail-section-head">
            <button
              type="button"
              className="link-btn"
              onClick={() => onJumpToStep && onJumpToStep('probe')}
            >
              Step 04 · Probe Codegen ({probeBatches.length})
            </button>
          </div>
          {probeBatches.length === 0 ? (
            <div className="muted-sm">No probe batches yet.</div>
          ) : (
            <div className="rail-job-list">
              {probeBatches.slice(0, 4).map((job) => {
                const key = `p:${job.batch_id}`;
                return (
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
                    <div className="rail-job-actions">
                      <button
                        type="button"
                        className="link-btn"
                        disabled={busyKey === key}
                        onClick={() => handleCheckProbe(job.batch_id)}
                      >
                        {busyKey === key ? 'Checking...' : 'Check status'}
                      </button>
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => onJumpToStep && onJumpToStep('probe')}
                      >
                        Open Step 4 →
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Step 4: Kaggle Runs */}
        {kaggleSessions.length > 0 && (
          <div className="rail-section">
            <div className="rail-section-head">
              <button
                type="button"
                className="link-btn"
                onClick={() => onJumpToStep && onJumpToStep('probe')}
              >
                Kaggle GPU Runs ({kaggleSessions.length})
              </button>
            </div>
            <div className="rail-job-list">
              {kaggleSessions.slice(0, 4).map((s) => {
                const key = `k:${s.ref}`;
                const st = kaggleStatusMap[s.ref] || (s.imported ? 'completed' : 'queued');
                return (
                  <div key={s.ref} className="rail-job-card">
                    <div className="rail-job-top">
                      <span className="mono rail-job-model" title={s.ref}>
                        {shortId(s.slug || s.ref)}
                      </span>
                      <StatusPill status={st} />
                    </div>
                    <div className="rail-job-actions">
                      <button
                        type="button"
                        className="link-btn"
                        disabled={busyKey === key}
                        onClick={() => handleCheckKaggle(s)}
                      >
                        {busyKey === key ? 'Checking...' : 'Check Kaggle'}
                      </button>
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => onJumpToStep && onJumpToStep('probe')}
                      >
                        Open Step 4 →
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Step 5: Experiment Batches */}
        <div className="rail-section">
          <div className="rail-section-head">
            <button
              type="button"
              className="link-btn"
              onClick={() => onJumpToStep && onJumpToStep('experiments')}
            >
              Step 05 · Experiments ({expBatches.length})
            </button>
          </div>
          {expBatches.length === 0 ? (
            <div className="muted-sm">No experiment batches yet.</div>
          ) : (
            <div className="rail-job-list">
              {expBatches.slice(0, 4).map((job) => {
                const key = `e:${job.batch_id}`;
                return (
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
                    <div className="rail-job-actions">
                      <button
                        type="button"
                        className="link-btn"
                        disabled={busyKey === key}
                        onClick={() => handleCheckExp(job.batch_id)}
                      >
                        {busyKey === key ? 'Checking...' : 'Check status'}
                      </button>
                      <button
                        type="button"
                        className="link-btn"
                        onClick={() => onJumpToStep && onJumpToStep('experiments')}
                      >
                        Open Step 5 →
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      <div className="rail-footer muted-sm">
        <span>{totalCount} tracked job{totalCount === 1 ? '' : 's'}</span>
        {lastUpdated && <span className="mono">{lastUpdated}</span>}
      </div>
    </aside>
  );
}
