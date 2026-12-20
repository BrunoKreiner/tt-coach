import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Check,
  ChevronDown,
  Copy,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Info,
  ShieldCheck,
  Target,
  TrendingUp,
} from 'lucide-react';
import { TECH_LABELS, UI_COPY, WING_SHORT } from '../i18n';
import { buildVariaChiPlan, computeEmpiricalBayesStats } from '../lib/analytics';
import { fetchGroundedBrief, runLiveJudgeApi } from '../lib/apiClient';
import type {
  GroundedBriefResponse,
  JudgeVerdict,
  Lang,
  SetQualitativeNote,
  StrokeEvent,
} from '../types';

interface Props {
  lang: Lang;
  events: StrokeEvent[];
  notes: SetQualitativeNote[];
  homographyCalibrated: boolean;
  onLoadDemo: () => void;
  onNavigateTab: (tab: 'logger' | 'video' | 'report') => void;
}

export const MatchReportBridge: React.FC<Props> = ({
  lang,
  events,
  notes,
  homographyCalibrated,
  onLoadDemo,
  onNavigateTab,
}) => {
  const [brief, setBrief] = useState<GroundedBriefResponse | null>(null);
  const [briefSource, setBriefSource] = useState<'fastapi' | 'local'>('local');
  const [openCard, setOpenCard] = useState<string | null>(null);
  const [showRefusals, setShowRefusals] = useState(false);
  const [copied, setCopied] = useState(false);

  const [draftText, setDraftText] = useState(
    'Your topspin loop generates 88 Hz spin RPM into the wide forehand 3x3 zone and your flick is your biggest leak.',
  );
  const [customVerdict, setCustomVerdict] = useState<JudgeVerdict | null>(null);

  const t = UI_COPY[lang];
  const ebStats = useMemo(() => computeEmpiricalBayesStats(events), [events]);
  const variaExport = useMemo(() => buildVariaChiPlan(events, notes), [events, notes]);
  const snapshot = useMemo(() => {
    const total = events.length;
    const won = events.filter((e) => e.outcome === 'won').length;
    const fh = events.filter((e) => e.wing === 'forehand').length;
    const sets = new Set(events.map((e) => e.setNumber)).size;
    return {
      total,
      won,
      ue: total - won,
      winPct: total > 0 ? Math.round((won / total) * 100) : 0,
      fhPct: total > 0 ? Math.round((fh / total) * 100) : 0,
      sets,
    };
  }, [events]);

  useEffect(() => {
    let active = true;
    fetchGroundedBrief(events, lang, homographyCalibrated, false).then(({ brief: b, source }) => {
      if (!active) return;
      setBrief(b);
      setBriefSource(source);
    });
    return () => {
      active = false;
    };
  }, [events, lang, homographyCalibrated]);

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(variaExport, null, 2));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // ignore
    }
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(variaExport, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `varia-chi-training-plan-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleRunCustomJudge = async () => {
    const v = await runLiveJudgeApi(draftText, events, homographyCalibrated, false);
    setCustomVerdict(v);
  };

  const cardIcon = (kind: 'leak' | 'weapon' | 'drill') => {
    if (kind === 'leak') return <AlertCircle size={17} />;
    if (kind === 'weapon') return <TrendingUp size={17} />;
    return <Target size={17} />;
  };

  return (
    <div className="report-layout">
      <section className="card">
        <div className="card-header-row">
          <div>
            <h2 className="card-title">{t.briefTitle}</h2>
            <p className="card-sub">{t.briefSubtitle}</p>
          </div>
          <div className="btn-row">
            {events.length === 0 ? (
              <button type="button" className="btn btn-primary" onClick={onLoadDemo}>
                <Database size={14} /> {t.loadDemo}
              </button>
            ) : (
              <>
                <button type="button" className="btn btn-secondary" onClick={handleCopyJson}>
                  {copied ? <Check size={14} /> : <Copy size={14} />}{' '}
                  {copied ? (lang === 'de' ? 'Kopiert!' : 'Copied!') : lang === 'de' ? 'varia-chi JSON kopieren' : 'Copy for varia-chi'}
                </button>
                <button type="button" className="btn btn-secondary" onClick={handleDownloadJson}>
                  <Download size={14} /> JSON
                </button>
              </>
            )}
            <a
              href="https://varia-chi.vercel.app/training-log"
              target="_blank"
              rel="noreferrer"
              className="btn btn-accent-ghost"
            >
              <ExternalLink size={14} /> {t.openVariaChi}
            </a>
          </div>
        </div>

        {events.length === 0 ? (
          <div className="empty-onboarding">
            <h3>
              {lang === 'de' ? 'Noch keine Match-Daten vorhanden' : 'No match strokes logged yet'}
            </h3>
            <p>
              {lang === 'de'
                ? 'Erfasse Schläge live mit einem Tipp, analysiere ein Match-Video (.mp4) oder lade ein Demo-Match, um deine kalibrierte Coaching-Auswertung zu sehen.'
                : 'Log strokes live courtside, analyze a full match .mp4, or load a sample match to unlock your calibrated coaching brief and varia-chi export.'}
            </p>
            <div className="btn-row">
              <button type="button" className="btn btn-primary" onClick={() => onNavigateTab('logger')}>
                <Activity size={14} /> {lang === 'de' ? 'Live 1-Tap öffnen' : 'Start Live Sheet'}
              </button>
              <button type="button" className="btn btn-secondary" onClick={() => onNavigateTab('video')}>
                <Cpu size={14} /> {lang === 'de' ? 'Video analysieren' : 'Open Video Lab'}
              </button>
              <button type="button" className="btn btn-secondary" onClick={onLoadDemo}>
                <Database size={14} /> {t.loadDemo}
              </button>
            </div>
          </div>
        ) : (
          <>
            {/* At-a-glance Match Snapshot Strip */}
            <div className="snapshot-kpi-grid">
              <div className="snapshot-kpi">
                <span className="snapshot-kpi-label">{lang === 'de' ? 'Schläge' : 'Total Shots'}</span>
                <span className="snapshot-kpi-val mono">{snapshot.total}</span>
              </div>
              <div className="snapshot-kpi">
                <span className="snapshot-kpi-label">{lang === 'de' ? 'Punktquote' : 'Win Rate'}</span>
                <span className="snapshot-kpi-val mono" style={{ color: snapshot.winPct >= 50 ? 'var(--emerald)' : 'var(--vermilion)' }}>
                  {snapshot.winPct}%
                </span>
              </div>
              <div className="snapshot-kpi">
                <span className="snapshot-kpi-label">{lang === 'de' ? 'VH / RH Anteil' : 'FH / BH Split'}</span>
                <span className="snapshot-kpi-val mono">
                  {snapshot.fhPct}% / {100 - snapshot.fhPct}%
                </span>
              </div>
              <div className="snapshot-kpi">
                <span className="snapshot-kpi-label">{lang === 'de' ? 'Bilanz' : 'Won / Error'}</span>
                <span className="snapshot-kpi-val mono">
                  <span className="stat-won">+{snapshot.won}</span>{' '}
                  <span className="stat-sep">/</span>{' '}
                  <span className="stat-ue">−{snapshot.ue}</span>
                </span>
              </div>
            </div>

            {ebStats.length > 0 && (
              <div className="mini-stroke-bars">
                {ebStats.slice(0, 6).map((s) => {
                  const pct = Math.round(s.rawWinRate * 100);
                  return (
                    <div key={s.key} className="mini-stroke-bar-item">
                      <div className="mini-stroke-bar-head">
                        <span>
                          {WING_SHORT[lang][s.wing]} {TECH_LABELS[lang][s.technique]}
                        </span>
                        <span className="mono muted-text">
                          {pct}% ({s.won}/{s.total})
                        </span>
                      </div>
                      <div className="mini-stroke-track">
                        <div className="mini-stroke-fill" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Calm 3-Card Summary — Click Any Card to Inspect Evidence */}
            <div className="coaching-cards-grid">
              {(brief?.cards ?? []).map((card) => {
                const isOpen = openCard === card.kind;
                return (
                  <article
                    key={card.kind}
                    onClick={() => setOpenCard(isOpen ? null : card.kind)}
                    className={`coach-card clickable coach-card-${card.kind} ${card.status === 'REFUSED_LOW_SAMPLE' ? 'refused' : ''}`}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') setOpenCard(isOpen ? null : card.kind);
                    }}
                  >
                    <div className="coach-card-top">
                      <span className="coach-card-title">
                        {cardIcon(card.kind)} {card.title}
                      </span>
                      <ChevronDown size={15} className={`chev ${isOpen ? 'open' : ''}`} />
                    </div>
                    <p className="coach-card-body">{card.body}</p>

                    {/* On-demand proof only when user clicks the card */}
                    {isOpen && (
                      <div className="card-proof-drawer mono">
                        <span>
                          {card.status === 'VERIFIED'
                            ? lang === 'de'
                              ? '✓ Faktisch geprüft (0 erfundene Zahlen)'
                              : '✓ Fact-checked (0 invented numbers)'
                            : lang === 'de'
                              ? '⚠ Enthaltung: weniger als 5 Schläge'
                              : '⚠ Withheld: fewer than 5 strokes'}
                        </span>
                        {card.varia_chi_tag && <span>varia-chi → {card.varia_chi_tag}</span>}
                        <span>Source: {briefSource === 'fastapi' ? 'FastAPI Judge' : 'Local'}</span>
                      </div>
                    )}
                  </article>
                );
              })}
            </div>

            {/* Quiet 1-Line Progressive-Disclosure Pill for Withheld Items (Not in your face!) */}
            {brief && brief.refusals.length > 0 && (
              <div className="quiet-info-row">
                <button
                  type="button"
                  className="quiet-info-btn"
                  onClick={() => setShowRefusals((s) => !s)}
                >
                  <Info size={14} />
                  {lang === 'de'
                    ? `${brief.refusals.length} Bereiche bewusst ausgelassen (zu wenig Daten / Sensor) — klicken für Details`
                    : `${brief.refusals.length} items withheld (small sample or missing sensor) — click to view`}
                </button>
                {showRefusals && (
                  <ul className="quiet-refusal-list">
                    {brief.refusals.map((r, i) => (
                      <li key={i}>{r.message}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </>
        )}
      </section>

      {/* Collapsible Technical / ML Details, Grounding Judge & Raw JSON */}
      <details className="card collapsible-card">
        <summary className="collapsible-summary">
          <span>
            <ShieldCheck size={15} /> {t.techDrawer}
          </span>
          <ChevronDown size={16} />
        </summary>
        <div className="collapsible-body">
          <div className="tech-subpanel">
            <h3 className="subpanel-title">{t.judgeTestTitle}</h3>
            <p className="card-sub" style={{ marginBottom: '0.6rem' }}>
              {lang === 'de'
                ? 'Teste den deterministischen Grounding- & Refusal-Judge mit beliebigen halluzinierten Aussagen:'
                : 'Test the deterministic Grounding & Refusal Judge with any hallucinated coaching claim:'}
            </p>
            <textarea
              className="text-area mono"
              rows={2}
              value={draftText}
              onChange={(e) => setDraftText(e.target.value)}
            />
            <div className="btn-row" style={{ marginTop: '0.5rem', alignItems: 'center' }}>
              <button type="button" className="btn btn-primary" onClick={handleRunCustomJudge}>
                <ShieldCheck size={14} /> {t.runJudgeBtn}
              </button>
              {customVerdict && (
                <span className={`mono ${customVerdict.passed ? 'badge-verified' : 'badge-warn'}`}>
                  {customVerdict.passed
                    ? 'PASS — Fully Grounded'
                    : `REJECTED (${customVerdict.violations.length} violation${customVerdict.violations.length > 1 ? 's' : ''})`}
                </span>
              )}
            </div>
            {customVerdict && customVerdict.violations.length > 0 && (
              <ul className="violation-list mono">
                {customVerdict.violations.map((v, i) => (
                  <li key={i}>
                    <strong>[{v.rule}]</strong> {v.detail}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {ebStats.length > 0 && (
            <div className="tech-subpanel">
              <h3 className="subpanel-title">
                {lang === 'de' ? 'Empirical-Bayes Beta(3,3) Statistik' : 'Empirical-Bayes Beta(3,3) Table'}
              </h3>
              <div className="table-scroll">
                <table className="data-table mono">
                  <thead>
                    <tr>
                      <th>Stroke</th>
                      <th>Won / UE (n)</th>
                      <th>Raw Win%</th>
                      <th>EB Beta(3,3)</th>
                      <th>Avg ΔEPV</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ebStats.map((s) => (
                      <tr key={s.key}>
                        <td className="sans">
                          {WING_SHORT[lang][s.wing]} {TECH_LABELS[lang][s.technique]}
                        </td>
                        <td>
                          {s.won} / {s.ue} ({s.total})
                        </td>
                        <td>{(s.rawWinRate * 100).toFixed(1)}%</td>
                        <td>{(s.ebWinRate * 100).toFixed(1)}%</td>
                        <td>
                          {s.avgDeltaEpv >= 0 ? `+${(s.avgDeltaEpv * 100).toFixed(1)}%` : `${(s.avgDeltaEpv * 100).toFixed(1)}%`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          <div className="tech-subpanel">
            <div className="card-header-row" style={{ marginBottom: '0.5rem' }}>
              <h3 className="subpanel-title">varia-chi Training Log JSON Export</h3>
              <div className="btn-row">
                <button type="button" className="btn btn-secondary" onClick={handleCopyJson}>
                  {copied ? <Check size={14} /> : <Copy size={14} />} {t.copyJson}
                </button>
                <button type="button" className="btn btn-secondary" onClick={handleDownloadJson}>
                  <Download size={14} /> {t.downloadJson}
                </button>
              </div>
            </div>
            <pre className="json-pre mono">{JSON.stringify(variaExport, null, 2)}</pre>
          </div>
        </div>
      </details>
    </div>
  );
};
