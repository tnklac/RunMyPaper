import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { StatusPill } from './common.jsx';

const VENUE_OPTIONS = {
  conference: {
    ML: ['ICML', 'AAAI', 'IJCAI', 'AISTATS', 'UAI', 'KDD', 'ECML PKDD'],
    CV: ['CVPR', 'ICCV', 'ECCV', 'WACV', 'BMVC', 'AAAI'],
    NLP: ['ACL', 'EMNLP', 'NAACL', 'COLING', 'EACL', 'LREC'],
    mmAI: ['CVPR', 'ICCV', 'ACL', 'EMNLP', 'ICML', 'AAAI'],
    all: ['ICML', 'ACL', 'EMNLP', 'CVPR', 'ICCV', 'ECCV', 'NAACL', 'COLING', 'AAAI', 'IJCAI', 'AISTATS', 'WACV'],
  },
  journal: {
    ML: [
      'Journal of Machine Learning Research',
      'Machine Learning',
      'Transactions on Machine Learning Research',
      'Artificial Intelligence',
      'Nature Machine Intelligence',
    ],
    CV: [
      'IEEE Transactions on Pattern Analysis and Machine Intelligence',
      'International Journal of Computer Vision',
      'IEEE Transactions on Image Processing',
      'Pattern Recognition',
    ],
    NLP: [
      'Transactions of the Association for Computational Linguistics',
      'Computational Linguistics',
      'Natural Language Engineering',
    ],
    mmAI: [
      'IEEE Transactions on Pattern Analysis and Machine Intelligence',
      'International Journal of Computer Vision',
      'Transactions of the Association for Computational Linguistics',
      'Nature Machine Intelligence',
    ],
    all: [
      'Journal of Machine Learning Research',
      'Transactions of the Association for Computational Linguistics',
      'IEEE Transactions on Pattern Analysis and Machine Intelligence',
      'International Journal of Computer Vision',
      'Transactions on Machine Learning Research',
      'Artificial Intelligence',
      'Machine Learning',
      'Computational Linguistics',
      'Nature Machine Intelligence',
    ],
  },
};

const FIELD_LABELS = {
  ML: 'ML — Machine Learning',
  CV: 'CV — Computer Vision',
  NLP: 'NLP — Natural Language Processing',
  mmAI: 'mmAI — Multimodal AI',
};

function getVenueChoices(venueType, field) {
  if (!venueType || venueType === 'any' || !VENUE_OPTIONS[venueType]) return [];
  if (field && VENUE_OPTIONS[venueType][field]) {
    return VENUE_OPTIONS[venueType][field];
  }
  return VENUE_OPTIONS[venueType].all;
}

function extractCodeLinks(paper) {
  const candidates = [];
  if (Array.isArray(paper.code_urls)) candidates.push(...paper.code_urls);
  if (Array.isArray(paper.repositories)) {
    for (const r of paper.repositories) {
      candidates.push(typeof r === 'string' ? r : r?.url);
    }
  }
  if (paper.github_url) candidates.push(paper.github_url);
  if (paper.code_url) candidates.push(paper.code_url);
  if (paper.repo_url) candidates.push(paper.repo_url);
  return [...new Set(candidates.filter(Boolean))];
}

function extractPdfUrl(paper) {
  if (paper.pdf_url) return paper.pdf_url;
  if (Array.isArray(paper.pdf_links) && paper.pdf_links.length > 0) return paper.pdf_links[0];
  return null;
}

export default function SearchPanel({ activeRunId = '', onRunCreated }) {
  const [topicsMap, setTopicsMap] = useState({});
  const [field, setField] = useState('');
  const [topic, setTopic] = useState('');
  const [venueType, setVenueType] = useState(''); // '' | 'any' | 'conference' | 'journal'
  const [venueName, setVenueName] = useState('');
  const [startYear, setStartYear] = useState('');
  const [endYear, setEndYear] = useState('');
  const [topK, setTopK] = useState(5);

  const [papers, setPapers] = useState([]);
  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [runLabel, setRunLabel] = useState('');
  const [loadingTopics, setLoadingTopics] = useState(false);
  const [searching, setSearching] = useState(false);
  const [parsing, setParsing] = useState(false);
  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    let active = true;
    if (!activeRunId) {
      setPapers([]);
      setSelectedIds(new Set());
      setStatusMsg('');
      return () => {
        active = false;
      };
    }
    api
      .getRun(activeRunId)
      .then((data) => {
        if (!active) return;
        const list = Array.isArray(data?.papers) ? data.papers : [];
        setPapers(list);
        setSelectedIds(new Set(list.map((p) => p.id)));
        setStatusMsg(`Loaded ${list.length} paper${list.length === 1 ? '' : 's'} from session "${activeRunId}".`);
      })
      .catch(() => {
        // ignore if run details cannot be fetched
      });
    return () => {
      active = false;
    };
  }, [activeRunId]);

  useEffect(() => {
    let active = true;
    setLoadingTopics(true);
    api
      .getTopics()
      .then((data) => {
        if (!active || !data) return;
        setTopicsMap(data);
      })
      .catch((err) => {
        if (active) setError(`Failed to load topics: ${err.message}`);
      })
      .finally(() => {
        if (active) setLoadingTopics(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleFieldChange = (nextField) => {
    setField(nextField);
    setTopic('');
    setVenueType('');
    setVenueName('');
  };

  const handleTopicChange = (nextTopic) => {
    setTopic(nextTopic);
    if (!nextTopic) {
      setVenueType('');
      setVenueName('');
    }
  };

  const handleVenueTypeChange = (nextType) => {
    setVenueType(nextType);
    if (!nextType || nextType === 'any') {
      setVenueName('');
      return;
    }
    const nextChoices = getVenueChoices(nextType, field);
    setVenueName(nextChoices[0] || '');
  };

  const handleSearch = async (e) => {
    e.preventDefault();
    setError('');
    setStatusMsg('');
    setSearching(true);
    try {
      const payload = {
        field,
        topic,
        top_k: Number(topK) || 5,
      };
      if ((venueType === 'conference' || venueType === 'journal') && venueName.trim()) {
        payload.venue = { type: venueType, name: venueName.trim() };
      }
      if (startYear) payload.start_year = Number(startYear);
      if (endYear) payload.end_year = Number(endYear);

      const res = await api.searchPapers(payload);
      const list = Array.isArray(res?.papers) ? res.papers : [];
      setPapers(list);
      setSelectedIds(new Set(list.map((p) => p.id)));
      setStatusMsg(`Found ${list.length} paper${list.length === 1 ? '' : 's'}.`);
    } catch (err) {
      setError(err.message);
    } finally {
      setSearching(false);
    }
  };

  const toggleSelect = (id) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleParseSelected = async () => {
    const selectedPapers = papers.filter((p) => selectedIds.has(p.id));
    if (selectedPapers.length === 0) {
      setError('Select at least one paper to parse.');
      return;
    }
    setError('');
    setStatusMsg('');
    setParsing(true);
    try {
      const label =
        runLabel.trim() ||
        `${field}-${topic}`
          .toLowerCase()
          .replace(/[^a-z0-9]+/g, '-')
          .replace(/^-|-$/g, '')
          .slice(0, 32);
      const res = await api.createRun({ papers: selectedPapers, run_label: label });
      setStatusMsg(`Created session ${res.run_id} with ${selectedPapers.length} papers.`);
      if (onRunCreated) onRunCreated(res.run_id);
    } catch (err) {
      setError(err.message);
    } finally {
      setParsing(false);
    }
  };

  const fields = Object.keys(topicsMap).length > 0 ? Object.keys(topicsMap) : ['ML', 'CV', 'NLP', 'mmAI'];
  const topics = topicsMap[field] || [];
  const venueChoices = getVenueChoices(venueType, field);
  const showVenueName = venueType === 'conference' || venueType === 'journal';
  const showYearsAndSearch = Boolean(venueType);

  return (
    <div className="panel-stack">
      <div className="card">
        <div className="card-header">
          <div>
            <div className="step-kicker mono">STEP 01</div>
            <h2>Find Papers</h2>
            <p className="muted">Choose a field and topic to find papers with public code.</p>
          </div>
        </div>

        <form onSubmit={handleSearch} className="guided-flow">
          {/* 1. Field */}
          <div className="disclosure-block">
            <div className="field-group">
              <label htmlFor="search-field">Field</label>
              <select
                id="search-field"
                value={field}
                disabled={loadingTopics}
                onChange={(e) => handleFieldChange(e.target.value)}
              >
                <option value="">{loadingTopics ? 'Loading fields...' : 'Select a field...'}</option>
                {fields.map((f) => (
                  <option key={f} value={f}>
                    {FIELD_LABELS[f] || f}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* 2. Topic */}
          {field && (
            <div className="disclosure-block reveal-in">
              <div className="field-group">
                <label htmlFor="search-topic">Topic</label>
                <select
                  id="search-topic"
                  value={topic}
                  disabled={loadingTopics}
                  onChange={(e) => handleTopicChange(e.target.value)}
                >
                  <option value="">Select a topic...</option>
                  {topics.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}

          {/* 3. Venue */}
          {field && topic && (
            <div className="disclosure-block reveal-in">
              <div className={showVenueName ? 'form-grid-2' : ''}>
                <div className="field-group">
                  <label htmlFor="venue-type">Venue</label>
                  <select
                    id="venue-type"
                    value={venueType}
                    onChange={(e) => handleVenueTypeChange(e.target.value)}
                  >
                    <option value="">Select venue...</option>
                    <option value="any">Any Venue</option>
                    <option value="conference">Conference</option>
                    <option value="journal">Journal</option>
                  </select>
                </div>

                {/* 4. Venue Name (if Conference or Journal) */}
                {showVenueName && (
                  <div className="field-group reveal-in">
                    <label htmlFor="venue-name">Venue Name</label>
                    <select
                      id="venue-name"
                      value={venueName}
                      onChange={(e) => setVenueName(e.target.value)}
                    >
                      <option value="">Any {venueType}</option>
                      {venueChoices.map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 5. Years + Top K Papers + Search Papers */}
          {field && topic && showYearsAndSearch && (
            <div className="disclosure-block reveal-in">
              <div className="form-grid-4 align-end">
                <div className="field-group">
                  <label htmlFor="start-year">From Year</label>
                  <input
                    id="start-year"
                    type="number"
                    placeholder="2021"
                    value={startYear}
                    onChange={(e) => setStartYear(e.target.value)}
                  />
                </div>
                <div className="field-group">
                  <label htmlFor="end-year">To Year</label>
                  <input
                    id="end-year"
                    type="number"
                    placeholder="2026"
                    value={endYear}
                    onChange={(e) => setEndYear(e.target.value)}
                  />
                </div>
                <div className="field-group">
                  <label htmlFor="top-k">Top K Papers</label>
                  <input
                    id="top-k"
                    type="number"
                    min={1}
                    max={50}
                    value={topK}
                    onChange={(e) => setTopK(e.target.value)}
                  />
                </div>
                <button type="submit" className="btn btn-primary" disabled={searching}>
                  {searching ? 'Searching...' : 'Search Papers'}
                </button>
              </div>
            </div>
          )}
        </form>

        {error && <div className="alert alert-error">{error}</div>}
        {statusMsg && <div className="alert alert-success">{statusMsg}</div>}
      </div>

      {papers.length > 0 && (
        <div className="card reveal-in">
          <div className="card-header">
            <div>
              <h3>Results ({papers.length})</h3>
              <p className="muted">{selectedIds.size} selected</p>
            </div>
            <div className="row-actions">
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSelectedIds(new Set(papers.map((p) => p.id)))}
              >
                Select All
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={() => setSelectedIds(new Set())}
              >
                Clear
              </button>
            </div>
          </div>

          <div className="parse-bar">
            <input
              type="text"
              placeholder="Session name (optional, e.g. nlp-peft)"
              value={runLabel}
              onChange={(e) => setRunLabel(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-primary"
              disabled={parsing || selectedIds.size === 0}
              onClick={handleParseSelected}
            >
              {parsing ? 'Parsing...' : `Parse Selected (${selectedIds.size})`}
            </button>
          </div>

          <div className="paper-list">
            {papers.map((paper, idx) => {
              const checked = selectedIds.has(paper.id);
              const pdfUrl = extractPdfUrl(paper);
              const codeLinks = extractCodeLinks(paper);
              const year = paper.publication_year ?? paper.year;
              const venue = paper.venue_name ?? paper.venue;
              const citations = paper.cited_by_count ?? paper.citations;

              return (
                <div key={paper.id || idx} className={`paper-card ${checked ? 'selected' : ''}`}>
                  <label className="paper-check">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSelect(paper.id)}
                    />
                  </label>
                  <div className="paper-body">
                    <div className="paper-title-row">
                      <span className="paper-title">{paper.title || 'Untitled Paper'}</span>
                      <div className="badge-row">
                        {pdfUrl ? (
                          <a href={pdfUrl} target="_blank" rel="noreferrer" className="pill pill-green">
                            PDF
                          </a>
                        ) : (
                          <StatusPill status="unknown" label="No PDF" />
                        )}
                        {codeLinks.map((url) => (
                          <a
                            key={url}
                            href={url}
                            target="_blank"
                            rel="noreferrer"
                            className="pill pill-indigo"
                          >
                            GitHub
                          </a>
                        ))}
                      </div>
                    </div>

                    <div className="paper-meta">
                      <span className="mono">{paper.id}</span>
                      {year && <span>Year: {year}</span>}
                      {venue && <span>Venue: {venue}</span>}
                      {citations !== undefined && citations !== null && (
                        <span>Citations: {citations}</span>
                      )}
                    </div>

                    {paper.abstract && <p className="paper-abstract">{paper.abstract}</p>}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
