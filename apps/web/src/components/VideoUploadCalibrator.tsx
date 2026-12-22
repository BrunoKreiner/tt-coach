import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, ChevronDown, Film, FolderOpen, Play, RotateCcw, Undo2, Upload } from 'lucide-react';
import {
  fetchVideoResultApi,
  pollVideoStatusApi,
  previewPlayZoneApi,
  registerLocalVideoApi,
  resolveApiMediaUrl,
  startVideoAnalysisApi,
  uploadVideoApi,
} from '../lib/apiClient';
import type { Lang, SotaClipsBundle, VideoJobStatus } from '../types';

interface Props {
  lang: Lang;
  apiOnline: boolean;
  onAnalysisComplete: (bundle: SotaClipsBundle, cornersPx: number[][]) => void;
}

const CORNER_LABELS_EN = ['1. Top-Left', '2. Top-Right', '3. Bottom-Right', '4. Bottom-Left'];
const CORNER_LABELS_DE = ['1. Oben-Links', '2. Oben-Rechts', '3. Unten-Rechts', '4. Unten-Links'];

export const VideoUploadCalibrator: React.FC<Props> = ({ lang, apiOnline, onAnalysisComplete }) => {
  const isDe = lang === 'de';
  const [mode, setMode] = useState<'local' | 'upload'>('local');
  const [localPath, setLocalPath] = useState('');
  const [job, setJob] = useState<VideoJobStatus | null>(null);
  const [corners, setCorners] = useState<number[][]>([]);
  const [playZonePoly, setPlayZonePoly] = useState<number[][]>([]);
  const [netLine, setNetLine] = useState<number[][]>([]);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameImgRef = useRef<HTMLImageElement | null>(null);

  // Load frame0 image when a video is registered
  useEffect(() => {
    if (!job) return;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = resolveApiMediaUrl(job.frame0_url);
    img.onload = () => {
      frameImgRef.current = img;
      drawCanvas(img, corners, playZonePoly, netLine);
    };
  }, [job?.job_id]);

  // Redraw canvas whenever corners, Play-Zone mask, or Net Line update
  useEffect(() => {
    if (frameImgRef.current) {
      drawCanvas(frameImgRef.current, corners, playZonePoly, netLine);
    }
  }, [corners, playZonePoly, netLine]);

  // Fetch Play-Zone mask + auto-oriented Net Line preview as soon as 4 corners are clicked
  useEffect(() => {
    if (!job || corners.length !== 4) {
      setPlayZonePoly([]);
      setNetLine([]);
      return;
    }
    previewPlayZoneApi(job.video_meta.width, job.video_meta.height, corners)
      .then((res) => {
        setPlayZonePoly(res.play_zone_polygon_px);
        setNetLine(res.net_line_px);
      })
      .catch(() => {
        setPlayZonePoly([]);
        setNetLine([]);
      });
  }, [corners, job]);

  // Poll job status while analyzing
  useEffect(() => {
    if (!job) return;
    const running =
      job.stage === 'queued' ||
      job.stage === 'pass1_mask_trim' ||
      job.stage === 'pass1_ball_track' ||
      job.stage === 'pass2_gpu_sota';
    if (!running) return;

    const timer = window.setInterval(async () => {
      try {
        const next = await pollVideoStatusApi(job.job_id);
        setJob(next);
        if (next.stage === 'ready') {
          window.clearInterval(timer);
          const bundle = await fetchVideoResultApi(next.job_id);
          onAnalysisComplete(bundle, corners);
        } else if (next.stage === 'failed') {
          window.clearInterval(timer);
          setErrorMsg(next.error || 'GPU analysis failed');
        }
      } catch (e) {
        window.clearInterval(timer);
        setErrorMsg(e instanceof Error ? e.message : 'Lost connection to API');
      }
    }, 1200);
    return () => window.clearInterval(timer);
  }, [job?.job_id, job?.stage]);

  const drawCanvas = (img: HTMLImageElement, pts: number[][], poly: number[][], net: number[][]) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const maxW = 680;
    const scale = Math.min(1, maxW / img.naturalWidth);
    const dw = Math.round(img.naturalWidth * scale);
    const dh = Math.round(img.naturalHeight * scale);
    canvas.width = dw;
    canvas.height = dh;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, dw, dh);
    ctx.drawImage(img, 0, 0, dw, dh);

    // Visualize strict Play-Zone mask (dim outside neighboring tables!)
    if (poly.length >= 3) {
      ctx.save();
      ctx.fillStyle = 'rgba(15, 23, 42, 0.52)';
      ctx.beginPath();
      ctx.rect(0, 0, dw, dh);
      ctx.moveTo(poly[0][0] * scale, poly[0][1] * scale);
      for (let i = 1; i < poly.length; i += 1) {
        ctx.lineTo(poly[i][0] * scale, poly[i][1] * scale);
      }
      ctx.closePath();
      ctx.fill('evenodd');

      ctx.strokeStyle = '#10b981';
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(poly[0][0] * scale, poly[0][1] * scale);
      for (let i = 1; i < poly.length; i += 1) {
        ctx.lineTo(poly[i][0] * scale, poly[i][1] * scale);
      }
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    // Draw clicked table corners & quadrilateral
    if (pts.length > 0) {
      ctx.save();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(pts[0][0] * scale, pts[0][1] * scale);
      for (let i = 1; i < pts.length; i += 1) {
        ctx.lineTo(pts[i][0] * scale, pts[i][1] * scale);
      }
      if (pts.length === 4) ctx.closePath();
      ctx.stroke();

      // Draw auto-oriented yellow Net Line so coach can verify table length axis in 1 second
      if (net.length === 2) {
        ctx.strokeStyle = '#facc15';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(net[0][0] * scale, net[0][1] * scale);
        ctx.lineTo(net[1][0] * scale, net[1][1] * scale);
        ctx.stroke();
      }

      pts.forEach(([x, y], idx) => {
        const sx = x * scale;
        const sy = y * scale;
        ctx.fillStyle = '#0ea5e9';
        ctx.beginPath();
        ctx.arc(sx, sy, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 11px sans-serif';
        ctx.fillText(String(idx + 1), sx - 3, sy + 4);
      });
      ctx.restore();
    }
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!job || corners.length >= 4) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const rx = (e.clientX - rect.left) / rect.width;
    const ry = (e.clientY - rect.top) / rect.height;
    const px = Math.round(rx * job.video_meta.width);
    const py = Math.round(ry * job.video_meta.height);
    setCorners((prev) => [...prev, [px, py]]);
  };

  const handleRegisterLocal = async () => {
    if (!localPath.trim()) return;
    setBusy(true);
    setErrorMsg(null);
    setCorners([]);
    try {
      const res = await registerLocalVideoApi(localPath.trim());
      setJob(res);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Failed to open local file');
    } finally {
      setBusy(false);
    }
  };

  const handleFilePick = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setBusy(true);
    setErrorMsg(null);
    setCorners([]);
    try {
      const res = await uploadVideoApi(f);
      setJob(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setBusy(false);
    }
  };

  const handleStartGpu = async () => {
    if (!job || corners.length !== 4) return;
    setErrorMsg(null);
    try {
      const started = await startVideoAnalysisApi(job.job_id, corners);
      setJob(started);
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : 'Failed to launch GPU pipeline');
    }
  };

  const stageLabel = (s: VideoJobStatus['stage']) => {
    const map: Record<VideoJobStatus['stage'], string> = {
      registered: isDe ? 'Bereit für 4-Ecken-Klick' : 'Ready for 4-corner click',
      queued: isDe ? 'In GPU-Warteschlange…' : 'Queued on RTX 3090…',
      pass1_mask_trim: isDe ? '1/3 Totzeit-Filter (Play-Zone Maske)…' : '1/3 Trimming dead time (Play-Zone mask)…',
      pass1_ball_track: isDe ? '2/3 Ball-Tracking & Schlag-Slicing…' : '2/3 Tracking ball & slicing hits…',
      pass2_gpu_sota: isDe ? '3/3 RTX 3090 4-Stream SOTA + XAI…' : '3/3 Running RTX 3090 4-Stream SOTA…',
      ready: isDe ? 'Fertig — Match geladen!' : 'Ready — Match loaded!',
      failed: isDe ? 'Fehler' : 'Failed',
    };
    return map[s] || s;
  };

  const isRunning =
    job &&
    (job.stage === 'queued' ||
      job.stage === 'pass1_mask_trim' ||
      job.stage === 'pass1_ball_track' ||
      job.stage === 'pass2_gpu_sota');

  const cornerLabels = isDe ? CORNER_LABELS_DE : CORNER_LABELS_EN;

  return (
    <details className="card disclosure-card">
      <summary className="disclosure-summary">
        <span className="disclosure-title">
          <Film size={15} />{' '}
          {isDe ? 'Eigenes Match-Video (.mp4) auf RTX 3090 analysieren' : 'Analyze Your Own Match Video (.mp4) on Local GPU'}
        </span>
        <ChevronDown size={15} />
      </summary>

      <div className="disclosure-body" style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
        {!apiOnline && (
          <p className="muted-text" style={{ margin: 0 }}>
            {isDe
              ? 'FastAPI-Backend ist offline. Starte uvicorn lokal auf Port 8000 für echte .mp4-Analyse.'
              : 'FastAPI backend is offline. Start local uvicorn on port 8000 to analyze full-match .mp4 files.'}
          </p>
        )}

        <div className="btn-row" style={{ flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn ${mode === 'local' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setMode('local')}
          >
            <FolderOpen size={14} /> {isDe ? 'Lokaler PC-Pfad (0-Kopie, 20–45 min)' : 'Local PC Path (Zero-Copy, 20–45 min)'}
          </button>
          <button
            type="button"
            className={`btn ${mode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setMode('upload')}
          >
            <Upload size={14} /> {isDe ? 'Datei hochladen (.mp4/.mov)' : 'Upload File (.mp4/.mov)'}
          </button>
        </div>

        {mode === 'local' ? (
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap' }}>
            <input
              type="text"
              className="input-text"
              style={{ flex: 1, minWidth: '240px', padding: '0.45rem 0.65rem', borderRadius: '8px', border: '1px solid #cbd5e1' }}
              placeholder={isDe ? 'z.B. Z:\\tischtennis\\club_match_set1.mp4' : 'e.g. Z:\\tischtennis\\club_match_full.mp4'}
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-primary"
              disabled={!apiOnline || busy || !localPath.trim()}
              onClick={handleRegisterLocal}
            >
              {busy ? (isDe ? 'Lade Frame 1…' : 'Loading Frame 1…') : isDe ? 'Video laden' : 'Load Video'}
            </button>
          </div>
        ) : (
          <div>
            <input type="file" accept=".mp4,.mov,.mkv,.avi,.webm" disabled={!apiOnline || busy} onChange={handleFilePick} />
          </div>
        )}

        {errorMsg && (
          <div className="badge-soft" style={{ color: '#b91c1c', borderColor: '#fecaca', background: '#fef2f2' }}>
            {errorMsg}
          </div>
        )}

        {job && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.7rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
              <span className="mono" style={{ fontSize: '0.82rem' }}>
                <strong>{job.video_name}</strong> · {job.video_meta.width}×{job.video_meta.height} @ {job.video_meta.fps}fps ·{' '}
                {Math.round(job.video_meta.duration_s)}s
              </span>
              <div className="btn-row">
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={corners.length === 0 || Boolean(isRunning)}
                  onClick={() => setCorners((prev) => prev.slice(0, -1))}
                >
                  <Undo2 size={13} /> {isDe ? 'Letzte Ecke' : 'Undo Corner'}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={corners.length === 0 || Boolean(isRunning)}
                  onClick={() => setCorners([])}
                >
                  <RotateCcw size={13} /> {isDe ? 'Zurücksetzen' : 'Reset'}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={corners.length !== 4 || Boolean(isRunning)}
                  onClick={handleStartGpu}
                >
                  <Play size={14} /> {isDe ? 'RTX 3090 Analyse starten' : 'Run GPU Match Analysis'}
                </button>
              </div>
            </div>

            <p className="muted-text" style={{ margin: 0, fontSize: '0.84rem' }}>
              {corners.length < 4
                ? `${isDe ? 'Klicke Tischecke' : 'Click table corner'}: ${cornerLabels[corners.length]}`
                : isDe
                  ? '4 Tischecken gesetzt — grüne Play-Zone schliesst Nachbartische in der Halle aus.'
                  : '4 corners locked — green Play-Zone mask excludes neighboring gym tables.'}
            </p>

            <canvas
              ref={canvasRef}
              onClick={handleCanvasClick}
              style={{
                width: '100%',
                maxWidth: '680px',
                borderRadius: '10px',
                border: '1px solid #cbd5e1',
                cursor: corners.length < 4 ? 'crosshair' : 'default',
              }}
            />

            {(isRunning || job.stage === 'ready') && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }} className="mono">
                  <span>
                    {job.stage === 'ready' && <CheckCircle2 size={14} style={{ display: 'inline', marginRight: 4, color: '#059669' }} />}
                    {stageLabel(job.stage)}
                  </span>
                  <span>
                    {job.progress_pct.toFixed(0)}% · {job.elapsed_s}s
                    {job.n_strokes != null ? ` · ${job.n_rallies ?? 0} rallies / ${job.n_strokes} strokes` : ''}
                  </span>
                </div>
                <div style={{ height: 7, background: '#e2e8f0', borderRadius: 99, overflow: 'hidden' }}>
                  <div
                    style={{
                      width: `${Math.min(100, Math.max(4, job.progress_pct))}%`,
                      height: '100%',
                      background: job.stage === 'ready' ? '#059669' : '#0f766e',
                      transition: 'width 0.3s ease',
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </details>
  );
};
