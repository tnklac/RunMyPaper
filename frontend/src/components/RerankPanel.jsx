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
            <p className="muted">
              Leaderboard ranked by hardware fit (2&times; NVIDIA T4 16GB), verified code availability, and proposals.
            </p>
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
          <p className="muted">No ranked papers available yet. Run analysis in Step 2 first.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Paper</th>
                  <th>Hardware Fit</th>
                  <th>Verified Code</th>
                  <th>Proposals</th>
                  <th>Suggested Experiment</th>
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
                  const suggestedExp =
                    item.suggested_experiment?.experiment ||
                    item.suggested_experiment?.id ||
                    (typeof item.suggested_experiment === 'string' ? item.suggested_experiment : null) ||
                    '—';

                  return (
                    <React.Fragment key={pid}>
                      <tr className={isExpanded ? 'row-active' : ''}>
                        <td className="mono">#{item.rank ?? idx + 1}</td>
                        <td>
                          <div className="cell-title">{item.title || pid}</div>
                          <div className="mono muted-sm">{pid}</div>
                        </td>
                        <td>
                          <StatusPill status={item.hardware_fit || 'unknown'} />
                        </td>
                        <td>
                          <StatusPill
                            status={item.verified_code ? 'yes' : 'no'}
                            label={item.verified_code ? 'Verified' : 'Unverified'}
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
                                Select for Experiments &rarr;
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
                                <p className="muted">Loading full report...</p>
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
                                    <h4>Candidate Experiments</h4>
                                    {(fullReport?.experiments || []).length === 0 ? (
                                      <p className="muted">No experiments in report.</p>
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
