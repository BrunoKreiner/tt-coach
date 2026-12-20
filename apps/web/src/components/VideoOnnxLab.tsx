import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCheck,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Crosshair,
  Download,
  Edit3,
  Pause,
  Play,
  ShieldCheck,
  Sliders,
} from 'lucide-react';
import { TECH_LABELS, UI_COPY, WING_LABELS, WING_SHORT } from '../i18n';
import { calibrateHomographyApi, exportActiveLearningApi } from '../lib/apiClient';
import { computeCalibratedEpv } from '../lib/analytics';
import { decodeStripImageToTensor, runOnnxStrokeInference } from '../lib/onnxEngine';
import { VideoUploadCalibrator } from './VideoUploadCalibrator';
import type {
  ActiveLearningLabel,
  Lang,
  OnnxInferenceResult,
  SampleManifest,
  SotaClip,
  SotaClipsBundle,
  StrokeEvent,
  TT4DEpvPriors,
  TechClass,
  Wing,
} from '../types';

interface Props {
  lang: Lang;
  apiOnline: boolean;
  sotaBundle: SotaClipsBundle | null;
  sotaSource: 'fastapi' | 'static';
  legacyManifest: SampleManifest | null;
  priors: TT4DEpvPriors | null;
  activeLabels: ActiveLearningLabel[];
  homographyCalibrated: boolean;
  onSaveActiveLabel: (lbl: ActiveLearningLabel) => void;
  onPushToMatch: (ev: StrokeEvent) => void;
  onHomographyCalibrated: (corners: number[][]) => void;
  onLoadAnalyzedBundle: (bundle: SotaClipsBundle, corners: number[][]) => void;
}

const ALL_TECHS: TechClass[] = ['serve', 'push_chop', 'flick', 'loop', 'block', 'lob_smash'];

export const VideoOnnxLab: React.FC<Props> = ({
  lang,
  apiOnline,
  sotaBundle,
  sotaSource,
  legacyManifest,
  priors,
  activeLabels,
  homographyCalibrated,
  onSaveActiveLabel,
  onPushToMatch,
  onHomographyCalibrated,
  onLoadAnalyzedBundle,
}) => {
  const allClips = sotaBundle?.clips ?? [];
  const [filterReviewOnly, setFilterReviewOnly] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [activeSet, setActiveSet] = useState<number>(1);
  const [playing, setPlaying] = useState(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<0.25 | 0.5 | 1>(1);
  const [frameIdx, setFrameIdx] = useState(8);
  const [showOverride, setShowOverride] = useState(false);
  const [overrideWing, setOverrideWing] = useState<Wing>('forehand');
  const [overrideTech, setOverrideTech] = useState<TechClass>('loop');
  const [outcomeMode, setOutcomeMode] = useState<'won' | 'ue'>('won');
  const [savedFlash, setSavedFlash] = useState<string | null>(null);

  const clips = useMemo(
    () => (filterReviewOnly ? allClips.filter((item) => item.sota_prediction.needs_coach_review) : allClips),
    [allClips, filterReviewOnly],
  );

  const highConfUnlabeledCount = useMemo(
    () =>
      allClips.filter(
        (item) =>
          item.sota_prediction.technique_conf >= 0.85 &&
          !item.sota_prediction.needs_coach_review &&
          !activeLabels.some((l) => l.clip_id === item.id),
      ).length,
    [allClips, activeLabels],
  );

  useEffect(() => {
    if (selectedIdx >= clips.length && clips.length > 0) {
      setSelectedIdx(0);
    }
  }, [clips.length, selectedIdx]);

  // Collapsible 4-Corner ITTF Homography Calibrator
  const [corners, setCorners] = useState<number[][]>([
    [52, 92],
    [176, 92],
    [206, 174],
    [22, 174],
  ]);
  const [testBounce, setTestBounce] = useState<number[]>([124, 128]);
  const [homographyRes, setHomographyRes] = useState<{ x_m: number; y_m: number; zone_3x3: string } | null>(null);

  // Collapsible Edge Compression Comparison (3.67 MB Browser ONNX)
  const [onnxRes, setOnnxRes] = useState<OnnxInferenceResult | null>(null);
  const [onnxLoading, setOnnxLoading] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stripImgRef = useRef<HTMLImageElement | null>(null);

  const clip: SotaClip | null = clips[selectedIdx] ?? null;
  const t = UI_COPY[lang];

  useEffect(() => {
    if (!clip) return;
    setOverrideWing(clip.sota_prediction.wing);
    setOverrideTech(clip.sota_prediction.technique);
    setShowOverride(false);
    setOnnxRes(null);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = clip.strip_url;
    img.onload = () => {
      stripImgRef.current = img;
    };
  }, [clip]);

  useEffect(() => {
    if (!playing) return;
    const intervalMs = Math.round(95 / playbackSpeed);
    const id = window.setInterval(() => setFrameIdx((f) => (f + 1) % 16), intervalMs);
    return () => window.clearInterval(id);
  }, [playing, playbackSpeed]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const img = stripImgRef.current;
    if (!canvas || !img) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, 224, 224);
    ctx.drawImage(img, frameIdx * 224, 0, 224, 224, 0, 0, 224, 224);
  }, [frameIdx, clip]);

  const goPrev = useCallback(
    () => setSelectedIdx((i) => (clips.length === 0 ? 0 : i > 0 ? i - 1 : clips.length - 1)),
    [clips.length],
  );
  const goNext = useCallback(
    () => setSelectedIdx((i) => (clips.length === 0 ? 0 : i + 1 < clips.length ? i + 1 : 0)),
    [clips.length],
  );

  const pushClipEvent = useCallback(
    (targetClip: SotaClip, wing: Wing, tech: TechClass, autoAccepted: boolean) => {
      const pred = targetClip.sota_prediction;
      const lbl: ActiveLearningLabel = {
        clip_id: targetClip.id,
        video_id: targetClip.video_id,
        frame: targetClip.frame,
        player_side: targetClip.player_side,
        confirmed_wing: wing,
        confirmed_technique: tech,
        was_conformal_ambiguous: pred.conformal_scp90_set.length >= 2,
        model_agreed: wing === pred.wing && tech === pred.technique,
        timestamp: Date.now(),
      };
      onSaveActiveLabel(lbl);

      const { epv, deltaEpv } = computeCalibratedEpv('long_middle', 'in_position', priors);
      onPushToMatch({
        id: `sota-${targetClip.id}`,
        setNumber: activeSet,
        timestamp: Date.now(),
        phase: tech === 'serve' ? 'serve' : tech === 'push_chop' || tech === 'flick' ? 'receive' : 'rally_5plus',
        wing,
        technique: tech,
        outcome: outcomeMode,
        zone: 'long_middle',
        oppReach: 'in_position',
        epv,
        deltaEpv: outcomeMode === 'won' ? Math.max(deltaEpv, 0.03) : Math.min(deltaEpv, -0.04),
        source: 'conformal_video',
        wasAmbiguous: pred.conformal_scp90_set.length >= 2 && autoAccepted,
      });
    },
    [activeSet, onPushToMatch, onSaveActiveLabel, outcomeMode, priors],
  );

  const handleConfirmStroke = useCallback(
    (wing: Wing, tech: TechClass, autoAccepted: boolean) => {
      if (!clip) return;
      pushClipEvent(clip, wing, tech, autoAccepted);
      setSavedFlash(`${WING_SHORT[lang][wing]} ${TECH_LABELS[lang][tech]}`);
      window.setTimeout(() => setSavedFlash(null), 1300);
      // Smoothly auto-advance to the next clip for rapid labeling!
      if (selectedIdx + 1 < clips.length) {
        setSelectedIdx(selectedIdx + 1);
      }
    },
    [clip, clips.length, lang, pushClipEvent, selectedIdx],
  );

  const handleAcceptAllHighConf = () => {
    const targets = allClips.filter(
      (item) =>
        item.sota_prediction.technique_conf >= 0.85 &&
        !item.sota_prediction.needs_coach_review &&
        !activeLabels.some((l) => l.clip_id === item.id),
    );
    for (const item of targets) {
      pushClipEvent(item, item.sota_prediction.wing, item.sota_prediction.technique, true);
    }
    if (targets.length > 0) {
      setSavedFlash(
        lang === 'de'
          ? `${targets.length} sichere Schläge übernommen`
          : `Accepted ${targets.length} high-confidence strokes`,
      );
      window.setTimeout(() => setSavedFlash(null), 1800);
    }
  };

  // Keyboard shortcuts for fast 50-stroke LP-LoRA labeling
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable) return;
      if (!clip) return;

      const pred = clip.sota_prediction;
      const isAmb = pred.conformal_scp90_set.length >= 2;

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        goPrev();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        goNext();
      } else if (e.key === ' ') {
        e.preventDefault();
        setPlaying((p) => !p);
      } else if (e.key === 'Enter' && !isAmb) {
        e.preventDefault();
        handleConfirmStroke(pred.wing, pred.technique, true);
      } else if ((e.key === '1' || e.key === '2' || e.key === '3') && isAmb) {
        const idx = Number(e.key) - 1;
        const cls = pred.conformal_scp90_set[idx];
        if (cls) {
          e.preventDefault();
          handleConfirmStroke(overrideWing, cls, false);
        }
      } else if (e.key === 'f' || e.key === 'F') {
        setOverrideWing('forehand');
      } else if (e.key === 'b' || e.key === 'B') {
        setOverrideWing('backhand');
      } else if (e.key === 'w' || e.key === 'W') {
        setOutcomeMode('won');
      } else if (e.key === 'e' || e.key === 'E') {
        setOutcomeMode('ue');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [clip, goNext, goPrev, handleConfirmStroke, overrideWing]);

  const handleExportActiveLearning = async () => {
    const payload = await exportActiveLearningApi(
      activeLabels,
      homographyCalibrated ? '40deg_rear_corner' : '90deg_side_opentt',
      homographyCalibrated ? corners : null,
    );
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `tt-lp-lora-active-labels-${activeLabels.length}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCalibrateHomography = async () => {
    const res = await calibrateHomographyApi(corners, testBounce);
    if (res?.projected_point) {
      setHomographyRes(res.projected_point);
      onHomographyCalibrated(corners);
    }
  };

  const handleRunEdgeComparison = async () => {
    if (!stripImgRef.current || !legacyManifest) return;
    setOnnxLoading(true);
    try {
      const tensor = decodeStripImageToTensor(stripImgRef.current);
      const res = await runOnnxStrokeInference(tensor);
      setOnnxRes(res);
    } catch {
      setOnnxRes(null);
    } finally {
      setOnnxLoading(false);
    }
  };

  if (!sotaBundle || allClips.length === 0) {
    return (
      <div className="card">
        <p className="card-sub">Loading Step 3h SOTA clip bundle...</p>
      </div>
    );
  }

  if (!clip) {
    return (
      <div className="sota-lab-layout">
        <VideoUploadCalibrator
          lang={lang}
          apiOnline={apiOnline}
          onAnalysisComplete={(bundle, cornersPx) => {
            setFilterReviewOnly(false);
            setSelectedIdx(0);
            onLoadAnalyzedBundle(bundle, cornersPx);
          }}
        />
        <div className="card">
          <div className="card-header-row" style={{ marginBottom: 0 }}>
            <p className="card-sub">
              {lang === 'de'
                ? 'Keine Grenzschläge im Filter — alle Clips sind eindeutig.'
                : 'No borderline clips match this filter.'}
            </p>
            <button type="button" className="btn btn-secondary" onClick={() => setFilterReviewOnly(false)}>
              {lang === 'de' ? 'Alle Clips anzeigen' : 'Show All Clips'}
            </button>
          </div>
        </div>
      </div>
    );
  }

  const pred = clip.sota_prediction;
  const c = clip.concepts;
  const reasons = lang === 'de' ? c.explanations_de : c.explanations_en;
  const isBorderline = pred.conformal_scp90_set.length >= 2;
  const reviewCount = allClips.filter((item) => item.sota_prediction.needs_coach_review).length;
  const labeledPct = allClips.length > 0 ? Math.round((activeLabels.length / allClips.length) * 100) : 0;

  return (
    <div className="sota-lab-layout">
      {/* Stage 8: Collapsible Full-Match .mp4 Uploader & Interactive 4-Corner Play-Zone Calibrator */}
      <VideoUploadCalibrator
        lang={lang}
        apiOnline={apiOnline}
        onAnalysisComplete={(bundle, cornersPx) => {
          setSelectedIdx(0);
          onLoadAnalyzedBundle(bundle, cornersPx);
        }}
      />

      {/* Calm 1-Clip-At-A-Time Review Card */}
      <section className="card review-stage-card">
        {/* Rally Context + LP-LoRA Progress Strip (only shown when reviewing an analyzed match or >=1 label) */}
        {(clip.rally_id != null || activeLabels.length > 0) && (
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem', marginBottom: '0.6rem', fontSize: '0.8rem' }}>
            {clip.rally_id != null ? (
              <span className="badge-soft mono">
                Rally #{clip.rally_id} · Shot {clip.shot_in_rally}/{clip.rally_len} ·{' '}
                {lang === 'de' ? 'Vorschlag Gewinner' : 'Suggested winner'}: {clip.suggested_winner_side}
              </span>
            ) : (
              <span />
            )}
            <span className="badge-soft mono" title="python -m tt_epv.vision.lp_lora_club_adapt --labels-json ...">
              LP-LoRA: {activeLabels.length}/50 {activeLabels.length >= 50 ? '✓ Ready' : lang === 'de' ? 'Club-Schläge' : 'club strokes'}
            </span>
          </div>
        )}
        {/* Compact Top Bar: Clip Progress + Export */}
        <div className="review-topbar">
          <div className="review-nav">
            <button type="button" className="btn btn-secondary" onClick={goPrev} aria-label="Previous clip">
              <ChevronLeft size={16} />
            </button>
            <span className="mono review-counter">
              Clip <strong>{selectedIdx + 1} / {clips.length}</strong>
              <span className="muted-text"> · {clip.title}</span>
            </span>
            <button type="button" className="btn btn-secondary" onClick={goNext} aria-label="Next clip">
              <ChevronRight size={16} />
            </button>
          </div>

          {clips.length <= 24 ? (
            <div className="review-dots" aria-label="Clip progress">
              {clips.map((item, idx) => {
                const done = activeLabels.some((l) => l.clip_id === item.id);
                return (
                  <button
                    key={item.id}
                    type="button"
                    title={item.title}
                    className={`review-dot ${idx === selectedIdx ? 'current' : ''} ${done ? 'done' : ''} ${item.sota_prediction.needs_coach_review ? 'warn' : ''}`}
                    onClick={() => setSelectedIdx(idx)}
                  />
                );
              })}
            </div>
          ) : (
            <div className="review-progress-wrap" aria-label="Clip progress bar">
              <div className="review-progress-track">
                <div className="review-progress-fill" style={{ width: `${labeledPct}%` }} />
              </div>
              <span className="mono muted-text" style={{ fontSize: '0.74rem' }}>
                {labeledPct}%
              </span>
            </div>
          )}

          <div className="btn-row" style={{ alignItems: 'center' }}>
            <div className="pill-row">
              <button
                type="button"
                className={`pill pill-sm ${!filterReviewOnly ? 'active' : ''}`}
                onClick={() => {
                  setFilterReviewOnly(false);
                  setSelectedIdx(0);
                }}
              >
                {lang === 'de' ? `Alle (${allClips.length})` : `All (${allClips.length})`}
              </button>
              <button
                type="button"
                className={`pill pill-sm ${filterReviewOnly ? 'active' : ''}`}
                onClick={() => {
                  setFilterReviewOnly(true);
                  setSelectedIdx(0);
                }}
              >
                {lang === 'de' ? `Prüfen (${reviewCount})` : `Review (${reviewCount})`}
              </button>
            </div>
            {highConfUnlabeledCount > 0 && (
              <button type="button" className="btn btn-accent-ghost" onClick={handleAcceptAllHighConf}>
                <CheckCheck size={14} />{' '}
                {lang === 'de'
                  ? `${highConfUnlabeledCount} sichere übernehmen`
                  : `Accept ≥85% (${highConfUnlabeledCount})`}
              </button>
            )}
            <span className="badge-soft mono">
              {activeLabels.length}/{allClips.length} {lang === 'de' ? 'bestätigt' : 'labeled'}
            </span>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={activeLabels.length === 0}
              onClick={handleExportActiveLearning}
            >
              <Download size={14} /> {lang === 'de' ? 'Export JSON' : 'Export JSON'}
            </button>
          </div>
        </div>

        {/* Clean 2-Column Stage: Video Left, 1-Tap Decision Right */}
        <div className="review-split">
          <div className="player-box">
            <canvas ref={canvasRef} width={224} height={224} className="stroke-canvas" />
            <div className="player-controls">
              <button type="button" className="btn btn-secondary" onClick={() => setPlaying((p) => !p)}>
                {playing ? <Pause size={14} /> : <Play size={14} />}
                {playing ? 'Pause' : 'Play'}
              </button>
              <div className="scrubber-wrap">
                <span className="scrubber-hit-tick" title="Contact frame (8/16)" />
                <input
                  type="range"
                  min={0}
                  max={15}
                  value={frameIdx}
                  onChange={(e) => {
                    setPlaying(false);
                    setFrameIdx(Number(e.target.value));
                  }}
                  className="frame-slider"
                />
              </div>
              <span className="mono frame-badge">{frameIdx === 8 ? 'HIT' : `${frameIdx + 1}/16`}</span>
            </div>
            <div className="player-speed-row">
              <span className="mono" style={{ fontSize: '0.68rem', color: '#94a3b8' }}>
                {lang === 'de' ? 'Tempo' : 'Speed'}
              </span>
              <div style={{ display: 'flex', gap: '0.28rem' }}>
                {([0.25, 0.5, 1] as const).map((sp) => (
                  <button
                    key={sp}
                    type="button"
                    className={`speed-pill mono ${playbackSpeed === sp ? 'active' : ''}`}
                    onClick={() => setPlaybackSpeed(sp)}
                  >
                    {sp}×
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="review-decision">
            {/* Single Clean Status Pill */}
            <div className="decision-status-row">
              {!c.c8_sensor_visible ? (
                <span className="badge-warn mono">
                  <AlertTriangle size={13} /> {lang === 'de' ? 'Spieler am Bildrand — bitte prüfen' : 'Off-camera crop — check manually'}
                </span>
              ) : isBorderline ? (
                <span className="badge-warn mono">
                  <AlertTriangle size={13} /> {lang === 'de' ? 'Grenzschlag — bitte 1 Option tippen' : 'Borderline stroke — tap best match'}
                </span>
              ) : (
                <span className="badge-verified mono">
                  <ShieldCheck size={13} /> {lang === 'de' ? 'Hohe Sicherheit' : 'High confidence'} ({Math.round(pred.technique_conf * 100)}%)
                </span>
              )}
              <span className="mono muted-text" style={{ fontSize: '0.73rem' }}>
                {sotaSource === 'fastapi' ? 'Step 3h SOTA' : 'Static SOTA'}
              </span>
            </div>

            {/* Big Readable Stroke Prediction */}
            <div className="decision-headline">
              {WING_SHORT[lang][pred.wing]} {TECH_LABELS[lang][pred.technique]}
            </div>

            {/* 1-Line Concise Physical Reason */}
            <p className="decision-why">{reasons.slice(0, 2).join(' · ')}</p>

            {/* Primary 1-Tap Action */}
            {isBorderline ? (
              <>
                <div className="wing-inline-row">
                  <span className="muted-text" style={{ fontSize: '0.76rem', fontWeight: 600 }}>
                    {lang === 'de' ? 'Seite:' : 'Wing:'}
                  </span>
                  <div className="pill-row">
                    <button
                      type="button"
                      className={`pill pill-sm ${overrideWing === 'forehand' ? 'active' : ''}`}
                      onClick={() => setOverrideWing('forehand')}
                    >
                      {WING_SHORT[lang].forehand}
                    </button>
                    <button
                      type="button"
                      className={`pill pill-sm ${overrideWing === 'backhand' ? 'active' : ''}`}
                      onClick={() => setOverrideWing('backhand')}
                    >
                      {WING_SHORT[lang].backhand}
                    </button>
                  </div>
                </div>
                <div className="conformal-pills">
                  {pred.conformal_scp90_set.map((cls, idx) => (
                    <button
                      key={cls}
                      type="button"
                      className="btn btn-conformal big-action-btn"
                      onClick={() => handleConfirmStroke(overrideWing, cls, false)}
                    >
                      <span className="mono" style={{ opacity: 0.72, fontSize: '0.75rem' }}>
                        [{idx + 1}]
                      </span>{' '}
                      {WING_SHORT[lang][overrideWing]} {TECH_LABELS[lang][cls]}{' '}
                      <span className="mono">({Math.round((pred.tech_probs[cls] || 0) * 100)}%)</span>
                    </button>
                  ))}
                </div>
              </>
            ) : (
              <button
                type="button"
                className="btn btn-primary big-action-btn full-width"
                onClick={() => handleConfirmStroke(pred.wing, pred.technique, true)}
              >
                <CheckCircle2 size={17} />{' '}
                {lang === 'de' ? 'Passt — Bestätigen & Weiter' : 'Looks Right — Confirm & Next'}
              </button>
            )}

            {/* Quiet Secondary Row: Point Outcome + Active Set + Edit Toggle */}
            <div className="decision-secondary-row">
              <div className="pill-row">
                <button
                  type="button"
                  className={`pill ${outcomeMode === 'won' ? 'active' : ''}`}
                  onClick={() => setOutcomeMode('won')}
                >
                  {lang === 'de' ? 'Punkt (+)' : 'Won (+)'}
                </button>
                <button
                  type="button"
                  className={`pill ${outcomeMode === 'ue' ? 'active' : ''}`}
                  onClick={() => setOutcomeMode('ue')}
                >
                  {lang === 'de' ? 'Fehler (UE)' : 'Error (UE)'}
                </button>
                <select
                  className="select-input mono"
                  value={activeSet}
                  onChange={(e) => setActiveSet(Number(e.target.value))}
                  aria-label="Target Set"
                  style={{ padding: '0.28rem 0.45rem', fontSize: '0.75rem' }}
                >
                  {[1, 2, 3, 4, 5].map((s) => (
                    <option key={s} value={s}>
                      {lang === 'de' ? `Satz ${s}` : `Set ${s}`}
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                className="btn btn-ghost"
                onClick={() => setShowOverride((s) => !s)}
              >
                <Edit3 size={14} /> {lang === 'de' ? 'Falsch? Ändern' : 'Wrong? Edit'}
              </button>
            </div>

            <div className="hotkey-legend">
              <span>
                <kbd>←</kbd>/<kbd>→</kbd> {lang === 'de' ? 'Clip' : 'Nav'}
              </span>
              <span>
                <kbd>Space</kbd> {lang === 'de' ? 'Play' : 'Play'}
              </span>
              <span>
                <kbd>Enter</kbd> / <kbd>1–3</kbd> {lang === 'de' ? 'Speichern' : 'Confirm'}
              </span>
              <span>
                <kbd>F</kbd>/<kbd>B</kbd> {WING_SHORT[lang].forehand}/{WING_SHORT[lang].backhand}
              </span>
              <span>
                <kbd>W</kbd>/<kbd>E</kbd> +/-
              </span>
            </div>

            {/* Manual Override (Only Shown When Clicked!) */}
            {showOverride && (
              <div className="override-row">
                <select
                  className="select-input"
                  value={overrideWing}
                  onChange={(e) => setOverrideWing(e.target.value as Wing)}
                  aria-label="Override Wing"
                >
                  <option value="forehand">{WING_LABELS[lang].forehand}</option>
                  <option value="backhand">{WING_LABELS[lang].backhand}</option>
                </select>
                <select
                  className="select-input"
                  value={overrideTech}
                  onChange={(e) => setOverrideTech(e.target.value as TechClass)}
                  aria-label="Override Technique"
                >
                  {ALL_TECHS.map((tc) => (
                    <option key={tc} value={tc}>
                      {TECH_LABELS[lang][tc]}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => handleConfirmStroke(overrideWing, overrideTech, false)}
                >
                  {lang === 'de' ? 'Speichern' : 'Save'}
                </button>
              </div>
            )}

            {savedFlash && (
              <div className="saved-banner mono">
                ✓ {lang === 'de' ? 'Gespeichert:' : 'Saved:'} {savedFlash}
              </div>
            )}

            {/* Collapsible C1-C8 XAI Telemetry & Unseen Ground-Truth Audit */}
            <details className="mini-details">
              <summary className="mini-summary">
                <span>{lang === 'de' ? 'Details: C1–C8 Biomechanik & Test-Referenz' : 'Details: C1–C8 Biomechanics & Test Ground Truth'}</span>
                <ChevronDown size={14} />
              </summary>
              <div className="mini-details-body">
                <div className="concept-metrics mono" style={{ marginBottom: '0.5rem' }}>
                  <span>GT: {WING_SHORT[lang][clip.ground_truth.wing]} {TECH_LABELS[lang][clip.ground_truth.technique]}</span>
                  <span>Wing: {Math.round(pred.wing_conf * 100)}%</span>
                  <span>C1 Depth: {c.c1_contact_depth}</span>
                  <span>C2 Δt: {c.c2_reaction_time_s}s</span>
                  <span>C3 Wrist↑: {c.c3_wrist_upward_rise}</span>
                  <span>C8 wConf: {c.c8_wrist_conf}</span>
                </div>
                <ul className="concept-list">
                  {reasons.map((r, i) => (
                    <li key={i}>{r}</li>
                  ))}
                </ul>
              </div>
            </details>
          </div>
        </div>
      </section>

      {/* Collapsible 4-Corner ITTF Table Homography Calibrator */}
      <details className="card collapsible-card">
        <summary className="collapsible-summary">
          <span>
            <Crosshair size={15} /> {t.homographyDrawer}
            {homographyCalibrated && <span className="badge-verified mono">CALIBRATED</span>}
          </span>
          <ChevronDown size={16} />
        </summary>
        <div className="collapsible-body">
          <p className="card-sub" style={{ marginBottom: '0.75rem' }}>
            {lang === 'de'
              ? 'Projiziert beliebige Smartphone-Winkel (z.B. 40° schräg hinten) via Apache-2.0 OpenCV-Homographie in exakte ITTF-Meter (2.74m × 1.525m) & 3×3-Tischzonen.'
              : 'Maps any smartphone tripod angle (e.g. 40° rear-corner) via Apache-2.0 OpenCV homography into exact ITTF meters (2.74m × 1.525m) & 3×3 bounce zones.'}
          </p>
          <div className="homog-grid">
            {corners.map((pt, idx) => (
              <label key={idx} className="mono homog-field">
                Corner {idx + 1} (x,y)
                <div className="homog-pair">
                  <input
                    type="number"
                    className="num-input"
                    value={pt[0]}
                    onChange={(e) => {
                      const next = corners.map((cRow, i) => (i === idx ? [Number(e.target.value), cRow[1]] : cRow));
                      setCorners(next);
                    }}
                  />
                  <input
                    type="number"
                    className="num-input"
                    value={pt[1]}
                    onChange={(e) => {
                      const next = corners.map((cRow, i) => (i === idx ? [cRow[0], Number(e.target.value)] : cRow));
                      setCorners(next);
                    }}
                  />
                </div>
              </label>
            ))}
            <label className="mono homog-field">
              Test Bounce (x,y)
              <div className="homog-pair">
                <input
                  type="number"
                  className="num-input"
                  value={testBounce[0]}
                  onChange={(e) => setTestBounce([Number(e.target.value), testBounce[1]])}
                />
                <input
                  type="number"
                  className="num-input"
                  value={testBounce[1]}
                  onChange={(e) => setTestBounce([testBounce[0], Number(e.target.value)])}
                />
              </div>
            </label>
          </div>
          <div className="btn-row" style={{ marginTop: '0.75rem', alignItems: 'center' }}>
            <button type="button" className="btn btn-primary" onClick={handleCalibrateHomography}>
              <Sliders size={14} /> {lang === 'de' ? 'Homographie berechnen & aktivieren' : 'Compute ITTF Homography & Enable 3×3'}
            </button>
            {homographyRes && (
              <span className="badge-verified mono">
                ITTF ({homographyRes.x_m}m, {homographyRes.y_m}m) → Zone: {homographyRes.zone_3x3}
              </span>
            )}
          </div>
        </div>
      </details>

      {/* Collapsible Edge Compression Benchmark (3.67 MB Browser ONNX) */}
      <details className="card collapsible-card">
        <summary className="collapsible-summary">
          <span>
            <Cpu size={15} /> {t.edgeCompareDrawer}
          </span>
          <ChevronDown size={16} />
        </summary>
        <div className="collapsible-body">
          <p className="card-sub" style={{ marginBottom: '0.75rem' }}>
            {lang === 'de'
              ? 'Wissenschaftlicher Vergleich: Das 3.67 MB WebGPU-CNN läuft im Browser ohne GPU (~58 ms), erreicht aber nur 60.7% Tech-6 / 68.7% Wing gegenüber 79.9% / 92.6% unseres Step-3h-GPU-SOTA-Modells.'
              : 'Scientific benchmark: The 3.67 MB browser ONNX CNN runs locally with zero GPU (~58 ms), but scores only 60.7% Tech-6 / 68.7% Wing vs. 79.9% / 92.6% for our Step 3h GPU SOTA model above.'}
          </p>
          <div className="btn-row" style={{ alignItems: 'center' }}>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={onnxLoading || !legacyManifest}
              onClick={handleRunEdgeComparison}
            >
              <Cpu size={14} /> {onnxLoading ? t.runningOnnx : t.runBrowserOnnx}
            </button>
            {onnxRes && (
              <span className="mono badge-soft">
                {onnxRes.backend.toUpperCase()} · {onnxRes.latencyMs.toFixed(1)} ms · Edge Top-1:{' '}
                {Object.entries(onnxRes.techProbs).sort((a, b) => b[1] - a[1])[0][0]} (
                {Math.round(Object.entries(onnxRes.techProbs).sort((a, b) => b[1] - a[1])[0][1] * 100)}%)
              </span>
            )}
          </div>
        </div>
      </details>
    </div>
  );
};
