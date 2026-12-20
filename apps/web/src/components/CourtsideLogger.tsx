import React, { useEffect, useMemo, useState } from 'react';
import { Check, ChevronDown, Database, RotateCcw, Sparkles, Trash2 } from 'lucide-react';
import { UI_COPY } from '../i18n';
import { computeCalibratedEpv } from '../lib/analytics';
import type {
  Lang,
  Outcome,
  RallyPhase,
  SetQualitativeNote,
  StrokeEvent,
  TT4DEpvPriors,
  TechClass,
  Wing,
} from '../types';

interface Props {
  lang: Lang;
  events: StrokeEvent[];
  notes: SetQualitativeNote[];
  priors: TT4DEpvPriors | null;
  onAddEvent: (ev: StrokeEvent) => void;
  onUndo: () => void;
  onLoadDemo: () => void;
  onClear: () => void;
  onSaveNote: (note: SetQualitativeNote) => void;
}

interface TallyRowSpec {
  id: string;
  wing: Wing;
  technique: TechClass;
  phase: RallyPhase;
  labelEn: string;
  labelDe: string;
}

const SHEET_ROWS: TallyRowSpec[] = [
  { id: 'serve_fh', wing: 'forehand', technique: 'serve', phase: 'serve', labelEn: 'Serve', labelDe: 'Aufschlag' },
  { id: 'smash_fh', wing: 'forehand', technique: 'lob_smash', phase: 'rally_5plus', labelEn: 'Smash / Lob', labelDe: 'Schuss / Ballon' },
  { id: 'loop_fh', wing: 'forehand', technique: 'loop', phase: 'third_ball', labelEn: 'FH Topspin', labelDe: 'VH Topspin' },
  { id: 'loop_bh', wing: 'backhand', technique: 'loop', phase: 'rally_5plus', labelEn: 'BH Topspin', labelDe: 'RH Topspin' },
  { id: 'block_fh', wing: 'forehand', technique: 'block', phase: 'fourth_ball', labelEn: 'FH Block', labelDe: 'VH Block' },
  { id: 'block_bh', wing: 'backhand', technique: 'block', phase: 'fourth_ball', labelEn: 'BH Block', labelDe: 'RH Block' },
  { id: 'push_fh', wing: 'forehand', technique: 'push_chop', phase: 'receive', labelEn: 'FH Push', labelDe: 'VH Schupf' },
  { id: 'push_bh', wing: 'backhand', technique: 'push_chop', phase: 'receive', labelEn: 'BH Push', labelDe: 'RH Schupf' },
  { id: 'flick_fh', wing: 'forehand', technique: 'flick', phase: 'receive', labelEn: 'FH Flick', labelDe: 'VH Flip' },
  { id: 'flick_bh', wing: 'backhand', technique: 'flick', phase: 'receive', labelEn: 'BH Flick', labelDe: 'RH Flip' },
];

export const CourtsideLogger: React.FC<Props> = ({
  lang,
  events,
  notes,
  priors,
  onAddEvent,
  onUndo,
  onLoadDemo,
  onClear,
  onSaveNote,
}) => {
  const [setNumber, setSetNumber] = useState<number>(1);
  const [expandedRow, setExpandedRow] = useState<string | null>(null);
  const [lastTapped, setLastTapped] = useState<string | null>(null);
  const [noteText, setNoteText] = useState<string>('');
  const [feelRating, setFeelRating] = useState<1 | 2 | 3 | 4 | 5>(3);
  const [savedToast, setSavedToast] = useState(false);
  const [confirmReset, setConfirmReset] = useState(false);

  const t = UI_COPY[lang];

  // Pre-fill existing set note & feel rating when switching sets
  useEffect(() => {
    const existing = notes.find((n) => n.setNumber === setNumber);
    if (existing) {
      setNoteText(existing.text);
      setFeelRating(existing.feelRating);
    } else {
      setNoteText('');
      setFeelRating(3);
    }
  }, [setNumber, notes]);

  // Auto-cancel Reset confirmation after 3 seconds
  useEffect(() => {
    if (!confirmReset) return;
    const id = window.setTimeout(() => setConfirmReset(false), 3000);
    return () => window.clearTimeout(id);
  }, [confirmReset]);

  const setScores = useMemo(() => {
    const scores: Record<number, { won: number; ue: number }> = {
      1: { won: 0, ue: 0 },
      2: { won: 0, ue: 0 },
      3: { won: 0, ue: 0 },
      4: { won: 0, ue: 0 },
      5: { won: 0, ue: 0 },
    };
    for (const ev of events) {
      const s = ev.setNumber >= 1 && ev.setNumber <= 5 ? ev.setNumber : 1;
      if (ev.outcome === 'won') scores[s].won += 1;
      else scores[s].ue += 1;
    }
    return scores;
  }, [events]);

  const lastEvent = events.length > 0 ? events[events.length - 1] : null;
  const lastEventLabel = useMemo(() => {
    if (!lastEvent) return null;
    const match = SHEET_ROWS.find(
      (r) =>
        r.technique === lastEvent.technique &&
        (r.technique === 'serve' || r.technique === 'lob_smash' || r.wing === lastEvent.wing),
    );
    const name = match ? (lang === 'de' ? match.labelDe : match.labelEn) : lastEvent.technique;
    return `${name} (${lastEvent.outcome === 'won' ? '+' : '−'})`;
  }, [lastEvent, lang]);

  const rowCounts = useMemo(() => {
    const map: Record<string, { won: number; ue: number; setWon: number; setUe: number }> = {};
    for (const r of SHEET_ROWS) map[r.id] = { won: 0, ue: 0, setWon: 0, setUe: 0 };
    for (const ev of events) {
      const match =
        SHEET_ROWS.find(
          (r) => r.technique === ev.technique && (r.technique === 'serve' || r.technique === 'lob_smash' || r.wing === ev.wing),
        ) || SHEET_ROWS[0];
      if (ev.outcome === 'won') {
        map[match.id].won += 1;
        if (ev.setNumber === setNumber) map[match.id].setWon += 1;
      } else {
        map[match.id].ue += 1;
        if (ev.setNumber === setNumber) map[match.id].setUe += 1;
      }
    }
    return map;
  }, [events, setNumber]);

  const totalWon = events.filter((e) => e.outcome === 'won').length;
  const totalUe = events.filter((e) => e.outcome === 'ue').length;

  const handleOneTap = (row: TallyRowSpec, outcome: Outcome) => {
    const { epv, deltaEpv } = computeCalibratedEpv('long_middle', 'in_position', priors);
    onAddEvent({
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      setNumber,
      timestamp: Date.now(),
      phase: row.phase,
      wing: row.wing,
      technique: row.technique,
      outcome,
      zone: 'long_middle',
      oppReach: 'in_position',
      epv,
      deltaEpv: outcome === 'won' ? Math.max(deltaEpv, 0.025) : Math.min(deltaEpv, -0.045),
      source: 'manual',
    });
    setLastTapped(`${row.id}-${outcome}`);
    window.setTimeout(() => setLastTapped(null), 260);
  };

  const handleSaveSetNote = () => {
    if (!noteText.trim()) return;
    onSaveNote({ setNumber, feelRating, text: noteText.trim(), updatedAt: Date.now() });
    setSavedToast(true);
    window.setTimeout(() => setSavedToast(false), 1500);
  };

  const handleResetClick = () => {
    if (!confirmReset) {
      setConfirmReset(true);
      return;
    }
    setConfirmReset(false);
    onClear();
  };

  return (
    <div className="sheet-layout">
      <section className="card">
        <div className="card-header-row">
          <div>
            <h2 className="card-title">{t.sheetTitle}</h2>
            <p className="card-sub">{t.sheetSubtitle}</p>
          </div>
          <div className="btn-row" style={{ alignItems: 'center' }}>
            {lastEventLabel && (
              <span className="last-tap-chip mono" title={lang === 'de' ? 'Zuletzt erfasst' : 'Last tapped'}>
                {lang === 'de' ? 'Letzter:' : 'Last:'} {lastEventLabel}
              </span>
            )}
            <button type="button" className="btn btn-secondary" onClick={onLoadDemo}>
              <Database size={14} /> {t.loadDemo}
            </button>
            <button type="button" className="btn btn-ghost" onClick={onUndo} disabled={events.length === 0}>
              <RotateCcw size={14} /> {t.undoLast}
            </button>
            <button
              type="button"
              className={`btn ${confirmReset ? 'btn-danger-confirm' : 'btn-ghost'}`}
              onClick={handleResetClick}
              disabled={events.length === 0}
            >
              <Trash2 size={14} />{' '}
              {confirmReset ? (lang === 'de' ? 'Sicher?' : 'Confirm?') : t.clearMatch}
            </button>
          </div>
        </div>

        <div className="sheet-toolbar">
          <div className="pill-row">
            {[1, 2, 3, 4, 5].map((s) => {
              const sc = setScores[s];
              const hasPts = sc.won + sc.ue > 0;
              return (
                <button
                  key={s}
                  type="button"
                  className={`pill ${setNumber === s ? 'active' : ''}`}
                  onClick={() => setSetNumber(s)}
                >
                  {lang === 'de' ? `Satz ${s}` : `Set ${s}`}
                  {hasPts && (
                    <span className="pill-badge mono">
                      {sc.won}–{sc.ue}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
          <div className="toolbar-meta mono" style={{ fontSize: '0.8rem' }}>
            <span className="muted-text">
              {lang === 'de' ? `Satz ${setNumber}` : `Set ${setNumber}`}:{' '}
              <strong className="stat-won">+{setScores[setNumber].won}</strong> /{' '}
              <strong className="stat-ue">−{setScores[setNumber].ue}</strong>
            </span>
            <span className="badge-soft">
              {lang === 'de' ? 'Total' : 'Total'}: +{totalWon} / −{totalUe}
            </span>
          </div>
        </div>

        {/* Clean 2-Column Compact 1-Tap Tile Grid (Click tile title for details!) */}
        <div className="compact-tally-grid">
          {SHEET_ROWS.map((row) => {
            const c = rowCounts[row.id];
            const tot = c.won + c.ue;
            const winPct = tot > 0 ? Math.round((c.won / tot) * 100) : null;
            const isOpen = expandedRow === row.id;
            return (
              <div key={row.id} className={`compact-tile ${isOpen ? 'expanded' : ''}`}>
                <div className="compact-tile-main">
                  <button
                    type="button"
                    className="tile-info-trigger"
                    onClick={() => setExpandedRow(isOpen ? null : row.id)}
                  >
                    <span className="tile-name">{lang === 'de' ? row.labelDe : row.labelEn}</span>
                    <span className="tile-count mono">
                      <span className="stat-won">{c.won}</span>/{c.ue > 0 ? <span className="stat-ue">{c.ue}</span> : '0'}
                    </span>
                  </button>

                  <div className="tile-actions">
                    <button
                      type="button"
                      className={`mini-tap tap-won ${lastTapped === `${row.id}-won` ? 'pulse' : ''}`}
                      onClick={() => handleOneTap(row, 'won')}
                      aria-label={`Won ${row.labelEn}`}
                    >
                      +
                    </button>
                    <button
                      type="button"
                      className={`mini-tap tap-ue ${lastTapped === `${row.id}-ue` ? 'pulse' : ''}`}
                      onClick={() => handleOneTap(row, 'ue')}
                      aria-label={`Error ${row.labelEn}`}
                    >
                      −
                    </button>
                  </div>
                </div>

                {/* On-demand details only when clicked */}
                {isOpen && (
                  <div className="tile-detail-drawer mono">
                    <span>
                      {lang === 'de' ? 'Gesamt' : 'Total'}: {tot} ({winPct !== null ? `${winPct}% Win` : '—'})
                    </span>
                    <span>
                      {lang === 'de' ? `Satz ${setNumber}` : `Set ${setNumber}`}: +{c.setWon} / −{c.setUe}
                    </span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      <details className="card collapsible-card">
        <summary className="collapsible-summary">
          <span>
            <Sparkles size={15} /> {t.optionalDrawer}
            {notes.length > 0 && <span className="tab-count mono">{notes.length}</span>}
          </span>
          <ChevronDown size={16} />
        </summary>
        <div className="collapsible-body">
          <div className="feel-row">
            <span className="field-label">
              {t.setNotesTitle} ({lang === 'de' ? `Satz ${setNumber}` : `Set ${setNumber}`})
            </span>
            <div className="pill-row">
              {([1, 2, 3, 4, 5] as const).map((r) => (
                <button
                  key={r}
                  type="button"
                  className={`pill ${feelRating === r ? 'active' : ''}`}
                  onClick={() => setFeelRating(r)}
                >
                  {r}/5
                </button>
              ))}
            </div>
          </div>
          <div className="note-input-row">
            <input
              type="text"
              className="text-input"
              value={noteText}
              onChange={(e) => setNoteText(e.target.value)}
              placeholder={t.setNotesPlaceholder}
            />
            <button type="button" className="btn btn-primary" onClick={handleSaveSetNote}>
              {savedToast ? <Check size={14} /> : null}
              {lang === 'de' ? 'Speichern' : 'Save'}
            </button>
          </div>
          {notes.length > 0 && (
            <ul className="notes-list">
              {notes.map((n) => (
                <li key={n.setNumber}>
                  <span className="mono badge-soft">
                    {lang === 'de' ? `Satz ${n.setNumber}` : `Set ${n.setNumber}`} · {n.feelRating}/5
                  </span>{' '}
                  {n.text}
                </li>
              ))}
            </ul>
          )}
        </div>
      </details>
    </div>
  );
};
