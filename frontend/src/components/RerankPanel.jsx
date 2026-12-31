import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { StatusPill } from './common.jsx';

export default function RerankPanel({
  activeRunId,
  refreshTrigger = 0,
  onSelectForExperiments,
  onReportPathsLoaded,
}) {
  const [planData, setPlanData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [expandedPaperId, setExpandedPaperId] = useState('');
  const [reportsCache, setReportsCache] = useState({});
  const [loadingReportId, setLoadingReportId] = useState('');

  const loadPlan = async (runId) => {
    if (!runId) {
      setPlanData(null);
      return;
    }
    setLoading(true);
    setError('');
    try {
      const data = await api.getRunPlan(runId);
      setPlanData(data);
      if (onReportPathsLoaded && data?.report_paths) {
        onReportPathsLoaded(data.report_paths, data.ranked_papers || []);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setExpandedPaperId('');
    loadPlan(activeRunId);
  }, [activeRunId, refreshTrigger]);

  const toggleExpand = async (paperId, reportPath) => {
    if (expandedPaperId === paperId) {
      setExpandedPaperId('');
      return;
    }
    setExpandedPaperId(paperId);
    if (reportPath && !reportsCache[paperId]) {
      setLoadingReportId(paperId);
      try {
        const rep = await api.getReport(reportPath);
        setReportsCache((prev) => ({ ...prev, [paperId]: rep }));
      } catch (err) {
        setError(`Failed to load report for ${paperId}: ${err.message}`);
      } finally {
        setLoadingReportId('');
      }
    }
  };

  if (!activeRunId) return null;

  const rankedPapers = planData?.ranked_papers || [];
  const reportPaths = planData?.report_paths || {};
  const plans = planData?.plans || [];

  const findPlanForPaper = (paperId) =>
    plans.find((pl) => pl.paper_id === paperId || pl.id === paperId) || null;

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 03</div>
            <h2>
              Ranked Papers: <span className="mono">{activeRunId}</span>
            </h2>
          </div>
          <button
            type="button"
            className="btn btn-ghost btn-sm"
            disabled={loading}
            onClick={() => loadPlan(activeRunId)}
          >
            {loading ? 'Loading...' : 'Refresh'}
          </button>
        </div>

        {error && <div className="alert alert-error">{error}</div>}

        {rankedPapers.length === 0 && !loading ? (
          <p className="muted">No ranked papers yet. Run Step 2 first.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Paper</th>
                  <th>GPU Fit</th>
                  <th>Code</th>
                  <th>Setups</th>
                  <th>Top Experiment</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {rankedPapers.map((item, idx) => {
                  const pid = item.paper_id || item.id || `paper-${idx}`;
                  const reportPath = item.report_path || reportPaths[pid] || '';
                  const isExpanded = expandedPaperId === pid;
                  const fullReport = reportsCache[pid];
                  const paperPlan = findPlanForPaper(pid);
                  const matchedCandidate = Array.isArray(paperPlan?.candidate_experiments)
                    ? paperPlan.candidate_experiments.find(
                        (c) => c.experiment_id === item.suggested_experiment_id
                      )
                    : null;
                  const suggestedExp =
                    matchedCandidate?.experiment ||
                    item.suggested_experiment?.experiment ||
                    item.suggested_experiment_id ||
                    (typeof item.suggested_experiment === 'string' ? item.suggested_experiment : null) ||
                    '—';
                  const hardwareFit = item.best_hardware_fit || item.hardware_fit || 'unknown';
                  const hasVerifiedCode = Boolean(item.has_verified_code ?? item.verified_code);
                  const ps = item.probe_summary && typeof item.probe_summary === 'object' ? item.probe_summary : null;
                  const estHours =
                    ps && typeof ps.estimated_full_minutes === 'number'
                      ? ps.estimated_full_minutes / 60
                      : null;

                  return (
                    <React.Fragment key={pid}>
                      <tr className={isExpanded ? 'row-active' : ''}>
                        <td className="mono">#{item.rank ?? idx + 1}</td>
                        <td>
                          <div className="cell-title">{item.title || pid}</div>
                          {ps && (
                            <div className="paper-meta mt-xs">
                              {ps.experiment && (
                                <span className="muted-sm">Probed: {ps.experiment}</span>
                              )}
                              {typeof ps.peak_vram_mb_per_gpu === 'number' && (
                                <StatusPill
                                  status={ps.peak_vram_mb_per_gpu > 16384 ? 'error' : 'ok'}
                                  label={`VRAM: ${(ps.peak_vram_mb_per_gpu / 1024).toFixed(2)} GB`}
                                />
                              )}
                              {estHours !== null && (
                                <StatusPill
                                  status={estHours > 9 ? 'error' : 'ok'}
                                  label={
                                    estHours >= 1
                                      ? `Time: ~${estHours.toFixed(1)}h`
                                      : `Time: ~${Math.round(ps.estimated_full_minutes)}m`
                                  }
                                />
                              )}
                              {ps.data_access && (
                                <StatusPill
                                  status={ps.data_access === 'ok' ? 'ok' : 'error'}
                                  label={`Data: ${ps.dataset_used ? `${ps.dataset_used} (${ps.data_access})` : ps.data_access}`}
                                />
                              )}
                              {ps.model_fidelity && (
                                <StatusPill
                                  status={ps.model_fidelity === 'official' ? 'ok' : 'partial'}
                                  label={`Model: ${ps.model_fidelity}`}
                                />
                              )}
                            </div>
                          )}
                        </td>
                        <td>
                          <StatusPill status={hardwareFit} />
                        </td>
                        <td>
                          <StatusPill
                            status={hasVerifiedCode ? 'yes' : 'no'}
                            label={hasVerifiedCode ? 'Verified' : 'Unverified'}
                          />
                        </td>
                        <td>
                          <StatusPill
                            status={item.has_proposal ? 'yes' : 'no'}
                            label={item.has_proposal ? 'Yes' : 'No'}
                          />
                        </td>
                        <td className="cell-wrap">{suggestedExp}</td>
                        <td>
                          <div className="row-actions">
                            <button
                              type="button"
                              className="btn btn-ghost btn-sm"
                              onClick={() => toggleExpand(pid, reportPath)}
                            >
                              {isExpanded ? 'Hide' : 'Details'}
                            </button>
                            {reportPath && (
                              <button
                                type="button"
                                className="btn btn-primary btn-sm"
                                onClick={() => onSelectForExperiments && onSelectForExperiments(reportPath)}
                              >
                                Run Experiments &rarr;
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>

                      {isExpanded && (
                        <tr className="expand-row">
                          <td colSpan={7}>
                            <div className="expand-panel">
                              <div className="mono muted-sm mb-sm">Report: {reportPath || 'N/A'}</div>
                              {loadingReportId === pid ? (
                                <p className="muted">Loading report...</p>
                              ) : (
                                <div className="detail-grid">
                                  <div>
                                    <h4>Contributions &amp; Proposals</h4>
                                    {(fullReport?.contributions || paperPlan?.contributions || []).length === 0 ? (
                                      <p className="muted">No contributions extracted.</p>
                                    ) : (
                                      <ul className="detail-list">
                                        {(fullReport?.contributions || paperPlan?.contributions || []).map(
                                          (c, ci) => (
                                            <li key={c.id || ci}>
                                              <div className="detail-item-head">
                                                <span className="mono">{c.id || `C${ci + 1}`}</span>
                                                {Array.isArray(c.experiment_ids) && c.experiment_ids.length > 0 && (
                                                  <span className="mono muted-sm">
                                                    Exps: {c.experiment_ids.join(', ')}
                                                  </span>
                                                )}
                                              </div>
                                              <div>{c.claim}</div>
                                              {Array.isArray(c.proposals) && c.proposals.length > 0 && (
                                                <div className="proposal-box">
                                                  <strong>Proposals:</strong>{' '}
                                                  {c.proposals
                                                    .map((pr) =>
                                                      typeof pr === 'string' ? pr : pr.proposal || pr.idea || JSON.stringify(pr)
                                                    )
                                                    .join(' • ')}
                                                </div>
                                              )}
                                            </li>
                                          )
                                        )}
                                      </ul>
                                    )}
                                  </div>

                                  <div>
                                    <h4>Experiments</h4>
                                    {(fullReport?.experiments || []).length === 0 ? (
                                      <p className="muted">No experiments found.</p>
                                    ) : (
                                      <ul className="detail-list">
                                        {(fullReport?.experiments || []).map((exp, ei) => (
                                          <li key={exp.id || ei}>
                                            <div className="detail-item-head">
                                              <span className="mono">{exp.id || `E${ei + 1}`}</span>
                                              <StatusPill status={exp.hardware_fit || 'unknown'} />
                                              {exp.estimated_runtime && (
                                                <span className="mono muted-sm">{exp.estimated_runtime}</span>
                                              )}
                                            </div>
                                            <div>
                                              <strong>{exp.experiment}</strong>
                                            </div>
                                            {exp.reproduction_scope && (
                                              <div className="muted-sm">Scope: {exp.reproduction_scope}</div>
                                            )}
                                          </li>
                                        ))}
                                      </ul>
                                    )}
                                  </div>
                                </div>
                              )}
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
