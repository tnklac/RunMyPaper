import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { api } from './api.js';
import ExperimentRunnerPanel from './components/ExperimentRunnerPanel.jsx';
import ProbePanel from './components/ProbePanel.jsx';
import RerankPanel from './components/RerankPanel.jsx';
import RunsPanel from './components/RunsPanel.jsx';
import SearchPanel from './components/SearchPanel.jsx';

const TIMELINE_STEPS = [
  { id: 'search', num: 1, label: 'Paper Search' },
  { id: 'runs', num: 2, label: 'Parse & Analyze' },
  { id: 'rerank', num: 3, label: 'Ranked Papers' },
  { id: 'probe', num: 4, label: 'Workload Prober' },
  { id: 'experiments', num: 5, label: 'Experiment Runner' },
];

export default function App() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('wmp-theme') || 'dark';
    } catch {
      return 'dark';
    }
  });

  const [runs, setRuns] = useState([]);
  const [activeRunId, setActiveRunId] = useState('');
  const [activeReportPath, setActiveReportPath] = useState('');
  const [planReportPaths, setPlanReportPaths] = useState([]);
  const [rankedPapers, setRankedPapers] = useState([]);
  const [planRefreshTrigger, setPlanRefreshTrigger] = useState(0);
  const [kaggleToken, setKaggleToken] = useState('');
  const [runsError, setRunsError] = useState('');
  const [activeStepId, setActiveStepId] = useState('search');

  const sectionRefs = useRef({});

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem('wmp-theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = () => {
    setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));
  };

  const refreshRuns = useCallback(async () => {
    try {
      const list = await api.listRuns();
      const normalized = Array.isArray(list) ? list : Array.isArray(list?.runs) ? list.runs : [];
      setRuns(normalized);
      setRunsError('');
      setActiveRunId((prev) => {
        if (prev && normalized.some((r) => r.run_id === prev)) return prev;
        return normalized[0]?.run_id || '';
      });
    } catch (err) {
      setRunsError(err.message);
    }
  }, []);

  useEffect(() => {
    refreshRuns();
  }, [refreshRuns]);

  const activeRunObj = useMemo(
    () => runs.find((r) => r.run_id === activeRunId) || null,
    [runs, activeRunId]
  );

  const availableReports = useMemo(() => {
    const fromRun = Array.isArray(activeRunObj?.analysis_files)
      ? activeRunObj.analysis_files.map((f) => {
          if (f.includes('/')) return f;
          if (activeRunObj.analysis_dir) {
            return `${activeRunObj.analysis_dir.replace(/\/+$/, '')}/${f}`;
          }
          return f;
        })
      : [];
    return [...new Set([...planReportPaths, ...fromRun])];
  }, [activeRunObj, planReportPaths]);

  useEffect(() => {
    if (availableReports.length > 0 && !availableReports.includes(activeReportPath)) {
      setActiveReportPath(availableReports[0]);
    }
  }, [availableReports, activeReportPath]);

  // Progressive reveal flags
  const hasRun = Boolean(activeRunId);
  const hasAnalysis = Boolean(
    hasRun &&
      ((activeRunObj?.analysis_count ?? 0) > 0 ||
        availableReports.length > 0 ||
        rankedPapers.length > 0)
  );
  const hasRankedReports = Boolean(
    hasAnalysis && (rankedPapers.length > 0 || availableReports.length > 0)
  );

  const stepUnlocked = useMemo(
    () => ({
      search: true,
      runs: hasRun,
      rerank: hasAnalysis,
      probe: hasRankedReports,
      experiments: hasRankedReports,
    }),
    [hasRun, hasAnalysis, hasRankedReports]
  );

  const stepCompleted = useMemo(
    () => ({
      search: hasRun,
      runs: hasAnalysis,
      rerank: hasRankedReports,
      probe: false,
      experiments: false,
    }),
    [hasRun, hasAnalysis, hasRankedReports]
  );

  const scrollToStep = useCallback((stepId) => {
    const el = sectionRefs.current[stepId];
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setActiveStepId(stepId);
    }
  }, []);

  // IntersectionObserver to highlight active step in left timeline
  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0) {
          const id = visible[0].target.getAttribute('data-step-id');
          if (id) setActiveStepId(id);
        }
      },
      {
        root: null,
        rootMargin: '-15% 0px -55% 0px',
        threshold: 0.05,
      }
    );

    TIMELINE_STEPS.forEach((step) => {
      const el = sectionRefs.current[step.id];
      if (el) observer.observe(el);
    });

    return () => observer.disconnect();
  }, [stepUnlocked]);

  const handleRunCreated = async (newRunId) => {
    await refreshRuns();
    if (newRunId) {
      setActiveRunId(newRunId);
      setPlanReportPaths([]);
      setRankedPapers([]);
    }
    setTimeout(() => scrollToStep('runs'), 120);
  };

  const handleAnalysisComplete = () => {
    setPlanRefreshTrigger((n) => n + 1);
    setTimeout(() => scrollToStep('rerank'), 150);
  };

  const handleSelectForExperiments = (reportPath) => {
    setActiveReportPath(reportPath);
    setTimeout(() => scrollToStep('experiments'), 80);
  };

  const handleReportPathsLoaded = useCallback((map, papers) => {
    setPlanReportPaths(Object.values(map || {}));
    if (Array.isArray(papers)) {
      setRankedPapers(papers);
    }
  }, []);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-row">
            <div className="brand-title">WhatsMyPaper</div>
            <button
              type="button"
              className="theme-toggle"
              onClick={toggleTheme}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              aria-label="Toggle color theme"
            >
              {theme === 'dark' ? '☀ Light' : '🌙 Dark'}
            </button>
          </div>
          <div className="hardware-badge">2&times; NVIDIA T4 16GB</div>
        </div>

        <nav className="timeline-stepper" aria-label="Pipeline Steps">
          {TIMELINE_STEPS.map((step, idx) => {
            const unlocked = stepUnlocked[step.id];
            const completed = stepCompleted[step.id];
            const active = activeStepId === step.id && unlocked;
            const stateClass = !unlocked
              ? 'locked'
              : active
              ? 'active'
              : completed
              ? 'completed'
              : 'upcoming';

            return (
              <button
                key={step.id}
                type="button"
                disabled={!unlocked}
                className={`timeline-item ${stateClass}`}
                onClick={() => unlocked && scrollToStep(step.id)}
              >
                <span className="timeline-track">
                  <span className="timeline-node">
                    {completed && !active ? '✓' : step.num}
                  </span>
                  {idx < TIMELINE_STEPS.length - 1 && <span className="timeline-line" />}
                </span>
                <span className="timeline-label">{step.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-context">
          <div className="context-head">
            <span>Active Context</span>
            <button type="button" className="link-btn" onClick={refreshRuns}>
              Refresh
            </button>
          </div>

          <div className="field-group">
            <label htmlFor="sidebar-run-select">Active Run</label>
            <select
              id="sidebar-run-select"
              value={activeRunId}
              onChange={(e) => {
                setActiveRunId(e.target.value);
                setPlanReportPaths([]);
                setRankedPapers([]);
              }}
            >
              {runs.length === 0 ? (
                <option value="">No runs yet</option>
              ) : (
                runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({r.parsed_count ?? 0}/{r.paper_count ?? 0})
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="field-group mt-sm">
            <label htmlFor="sidebar-report-select">Active Report</label>
            <select
              id="sidebar-report-select"
              value={activeReportPath}
              onChange={(e) => setActiveReportPath(e.target.value)}
            >
              {availableReports.length === 0 ? (
                <option value="">No reports yet</option>
              ) : (
                availableReports.map((rp) => (
                  <option key={rp} value={rp}>
                    {rp.split('/').pop()}
                  </option>
                ))
              )}
            </select>
          </div>

          {runsError && <div className="muted-sm text-red mt-xs">{runsError}</div>}
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="topbar-kicker mono">REPRODUCIBILITY WORKBENCH</div>
            <h1 className="topbar-title">End-to-End Paper Pipeline</h1>
          </div>
          <div className="topbar-meta">
            {activeRunId && (
              <span className="meta-chip">
                Run: <strong className="mono">{activeRunId}</strong>
              </span>
            )}
            {activeReportPath && (
              <span className="meta-chip">
                Report: <strong className="mono">{activeReportPath.split('/').pop()}</strong>
              </span>
            )}
          </div>
        </header>

        <div className="content-body vertical-flow">
          <section
            id="step-search"
            data-step-id="search"
            ref={(el) => {
              sectionRefs.current.search = el;
            }}
            className="flow-section"
          >
            <SearchPanel onRunCreated={handleRunCreated} />
          </section>

          {stepUnlocked.runs && (
            <section
              id="step-runs"
              data-step-id="runs"
              ref={(el) => {
                sectionRefs.current.runs = el;
              }}
              className="flow-section reveal-in"
            >
              <RunsPanel
                activeRunId={activeRunId}
                onRefreshRuns={refreshRuns}
                onAnalysisComplete={handleAnalysisComplete}
              />
            </section>
          )}

          {stepUnlocked.rerank && (
            <section
              id="step-rerank"
              data-step-id="rerank"
              ref={(el) => {
                sectionRefs.current.rerank = el;
              }}
              className="flow-section reveal-in"
            >
              <RerankPanel
                activeRunId={activeRunId}
                refreshTrigger={planRefreshTrigger}
                onSelectForExperiments={handleSelectForExperiments}
                onReportPathsLoaded={handleReportPathsLoaded}
              />
            </section>
          )}

          {stepUnlocked.probe && (
            <section
              id="step-probe"
              data-step-id="probe"
              ref={(el) => {
                sectionRefs.current.probe = el;
              }}
              className="flow-section reveal-in"
            >
              <ProbePanel
                activeRunId={activeRunId}
                activeReportPath={activeReportPath}
                availableReports={availableReports}
                rankedPapers={rankedPapers}
                kaggleToken={kaggleToken}
                onKaggleTokenChange={setKaggleToken}
                onProbesImported={() => activeRunId && setPlanRefreshTrigger((n) => n + 1)}
              />
            </section>
          )}

          {stepUnlocked.experiments && (
            <section
              id="step-experiments"
              data-step-id="experiments"
              ref={(el) => {
                sectionRefs.current.experiments = el;
              }}
              className="flow-section reveal-in"
            >
              <ExperimentRunnerPanel
                activeReportPath={activeReportPath}
                availableReports={availableReports}
                kaggleToken={kaggleToken}
                onKaggleTokenChange={setKaggleToken}
              />
            </section>
          )}
        </div>
      </main>
    </div>
  );
}
