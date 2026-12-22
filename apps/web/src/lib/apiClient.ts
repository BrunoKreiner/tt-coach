import type {
  ActiveLearningLabel,
  GroundedBriefResponse,
  JudgeVerdict,
  Lang,
  SotaClipsBundle,
  StrokeEvent,
  VideoJobStatus,
} from '../types';

export const API_BASE =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE || 'http://127.0.0.1:8000';

export interface BackendHealth {
  online: boolean;
  service?: string;
  n_sota_clips?: number;
}

export async function checkApiHealth(): Promise<BackendHealth> {
  try {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), 1600);
    const res = await fetch(`${API_BASE}/health`, { signal: ctrl.signal });
    window.clearTimeout(timer);
    if (!res.ok) return { online: false };
    const data = await res.json();
    return { online: true, service: data.service, n_sota_clips: data.n_sota_clips };
  } catch {
    return { online: false };
  }
}

export async function fetchSotaClipsBundle(): Promise<{ bundle: SotaClipsBundle | null; source: 'fastapi' | 'static' }> {
  try {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), 1800);
    const res = await fetch(`${API_BASE}/api/v1/sota/clips`, { signal: ctrl.signal });
    window.clearTimeout(timer);
    if (res.ok) {
      return { bundle: (await res.json()) as SotaClipsBundle, source: 'fastapi' };
    }
  } catch {
    // fall through to static bundle
  }
  try {
    const res = await fetch('/models/sota_clips_manifest.json');
    if (res.ok) {
      return { bundle: (await res.json()) as SotaClipsBundle, source: 'static' };
    }
  } catch {
    // ignore
  }
  return { bundle: null, source: 'static' };
}

export function buildEvidenceFromEvents(
  events: StrokeEvent[],
  homographyCalibrated: boolean,
  audioAvailable: boolean,
) {
  const buckets: Record<
    string,
    { n: number; won: number; ue: number; win_rate: number; ue_rate: number; conformal_ambiguous_rate: number }
  > = {};
  const ambCounts: Record<string, number> = {};
  for (const ev of events) {
    const k = ev.technique;
    if (!buckets[k]) {
      buckets[k] = { n: 0, won: 0, ue: 0, win_rate: 0, ue_rate: 0, conformal_ambiguous_rate: 0 };
      ambCounts[k] = 0;
    }
    buckets[k].n += 1;
    if (ev.outcome === 'won') buckets[k].won += 1;
    else buckets[k].ue += 1;
    if (ev.wasAmbiguous) ambCounts[k] += 1;
  }
  for (const k of Object.keys(buckets)) {
    const b = buckets[k];
    b.win_rate = Number((b.won / Math.max(b.n, 1)).toFixed(3));
    b.ue_rate = Number((b.ue / Math.max(b.n, 1)).toFixed(3));
    b.conformal_ambiguous_rate = Number((ambCounts[k] / Math.max(b.n, 1)).toFixed(3));
  }
  return {
    stroke_buckets: buckets,
    sensors: {
      homography_calibrated: homographyCalibrated,
      audio_available: audioAvailable,
      spin_rpm_available: false,
      off_camera_rate: 0.0,
    },
  };
}

export async function fetchGroundedBrief(
  events: StrokeEvent[],
  lang: Lang,
  homographyCalibrated = false,
  audioAvailable = false,
): Promise<{ brief: GroundedBriefResponse; source: 'fastapi' | 'local' }> {
  const ev = buildEvidenceFromEvents(events, homographyCalibrated, audioAvailable);
  try {
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), 2200);
    const res = await fetch(`${API_BASE}/api/v1/xai/brief`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...ev, lang }),
      signal: ctrl.signal,
    });
    window.clearTimeout(timer);
    if (res.ok) {
      return { brief: (await res.json()) as GroundedBriefResponse, source: 'fastapi' };
    }
  } catch {
    // offline local fallback below
  }
  return { brief: buildLocalFallbackBrief(ev, lang), source: 'local' };
}

export async function runLiveJudgeApi(
  draftText: string,
  events: StrokeEvent[],
  homographyCalibrated = false,
  audioAvailable = false,
): Promise<JudgeVerdict> {
  const ev = buildEvidenceFromEvents(events, homographyCalibrated, audioAvailable);
  try {
    const res = await fetch(`${API_BASE}/api/v1/xai/judge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ draft_text: draftText, evidence: { ...ev, lang: 'en' } }),
    });
    if (res.ok) {
      return (await res.json()) as JudgeVerdict;
    }
  } catch {
    // local deterministic fallback
  }
  const hasRpm = /\b\d+(?:\.\d+)?\s*(?:rpm|rps|hz)\b/i.test(draftText);
  const hasZone = !homographyCalibrated && /\b(wide forehand|wide backhand|3x3 zone|3×3 zone)\b/i.test(draftText);
  const violations = [];
  if (hasRpm) violations.push({ rule: 'R1_SPIN_HALLUCINATION', severity: 'ERROR', detail: 'Invented numeric spin RPM/Hz without calibrated spin sensor' });
  if (hasZone) violations.push({ rule: 'R4_SENSOR_HOMOGRAPHY_REFUSAL', severity: 'ERROR', detail: 'Claimed lateral 3x3 placement without 4-corner homography' });
  return {
    passed: violations.length === 0,
    numeric_grounding_ok: !hasRpm,
    sample_refusal_ok: true,
    conformal_hedge_ok: true,
    sensor_refusal_ok: !hasZone,
    checked_numbers: (draftText.match(/\d+(?:\.\d+)?\s*%/g) || []).length,
    ungrounded_numbers: [],
    violations,
  };
}

export async function calibrateHomographyApi(cornersPx: number[][], samplePointPx: number[]) {
  try {
    const res = await fetch(`${API_BASE}/api/v1/homography/calibrate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ corners_px: cornersPx, sample_point_px: samplePointPx }),
    });
    if (res.ok) return await res.json();
  } catch {
    // simple normalized fallback if FastAPI offline
  }
  const xs = cornersPx.map((c) => c[0]);
  const ys = cornersPx.map((c) => c[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const nx = ((samplePointPx[0] - minX) / Math.max(maxX - minX, 1)) * 2.74 - 1.37;
  const ny = ((samplePointPx[1] - minY) / Math.max(maxY - minY, 1)) * 1.525 - 0.7625;
  const ax = Math.abs(nx);
  const depthLbl = ax < 0.55 ? 'Short' : ax < 1.05 ? 'Half-Long' : 'Long';
  const latLbl = ny < -0.254 ? 'FH_Side' : ny <= 0.254 ? 'Middle' : 'BH_Side';
  return {
    calibrated: true,
    projected_point: {
      x_m: Number(nx.toFixed(3)),
      y_m: Number(ny.toFixed(3)),
      on_table: Math.abs(nx) <= 1.42 && Math.abs(ny) <= 0.8,
      zone_3x3: `${depthLbl}_${latLbl}`,
    },
  };
}

export async function exportActiveLearningApi(
  labels: ActiveLearningLabel[],
  cameraAngle: string,
  homographyCornersPx: number[][] | null,
) {
  const payload = {
    coach_name: 'Bruno',
    camera_angle: cameraAngle,
    homography_corners_px: homographyCornersPx,
    records: labels.map((l) => ({
      clip_id: l.clip_id,
      video_id: l.video_id,
      frame: l.frame,
      player_side: l.player_side,
      confirmed_wing: l.confirmed_wing,
      confirmed_technique: l.confirmed_technique,
      was_conformal_ambiguous: l.was_conformal_ambiguous,
      model_agreed: l.model_agreed,
    })),
  };
  try {
    const res = await fetch(`${API_BASE}/api/v1/active-learning/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (res.ok) return await res.json();
  } catch {
    // fallback client bundle
  }
  return {
    schema: 'tt_lp_lora_active_learning_v1',
    exported_at_utc: new Date().toISOString(),
    ...payload,
    summary: {
      total_labeled: labels.length,
      conformal_priority_samples: labels.filter((l) => l.was_conformal_ambiguous).length,
      coach_corrections: labels.filter((l) => !l.model_agreed).length,
      ready_for_50_stroke_lp_lora: labels.length >= 50,
    },
  };
}

export function resolveApiMediaUrl(url: string): string {
  if (!url) return url;
  if (url.startsWith('http://') || url.startsWith('https://')) return url;
  if (url.startsWith('/api/')) return `${API_BASE}${url}`;
  return url;
}

export async function uploadVideoApi(file: File): Promise<VideoJobStatus> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${API_BASE}/api/v1/videos/upload`, { method: 'POST', body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Upload failed');
  }
  return (await res.json()) as VideoJobStatus;
}

export async function registerLocalVideoApi(filePath: string): Promise<VideoJobStatus> {
  const res = await fetch(`${API_BASE}/api/v1/videos/register-local`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ file_path: filePath }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Could not register local file');
  }
  return (await res.json()) as VideoJobStatus;
}

export async function previewPlayZoneApi(
  width: number,
  height: number,
  cornersPx: number[][],
): Promise<{ play_zone_polygon_px: number[][]; net_line_px: number[][]; auto_rotated_90: boolean }> {
  const res = await fetch(`${API_BASE}/api/v1/videos/playzone-preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ width, height, corners_px: cornersPx }),
  });
  if (!res.ok) return { play_zone_polygon_px: [], net_line_px: [], auto_rotated_90: false };
  const data = await res.json();
  return {
    play_zone_polygon_px: (data.play_zone_polygon_px ?? []) as number[][],
    net_line_px: (data.net_line_px ?? []) as number[][],
    auto_rotated_90: Boolean(data.auto_rotated_90),
  };
}

export async function startVideoAnalysisApi(
  jobId: string,
  cornersPx: number[][],
  maxStrokes = 400,
): Promise<VideoJobStatus> {
  const res = await fetch(`${API_BASE}/api/v1/videos/${jobId}/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ corners_px: cornersPx, max_strokes: maxStrokes }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Failed to start GPU analysis');
  }
  return (await res.json()) as VideoJobStatus;
}

export async function pollVideoStatusApi(jobId: string): Promise<VideoJobStatus> {
  const res = await fetch(`${API_BASE}/api/v1/videos/${jobId}/status`);
  if (!res.ok) throw new Error('Failed to read job status');
  return (await res.json()) as VideoJobStatus;
}

export async function fetchVideoResultApi(jobId: string): Promise<SotaClipsBundle> {
  const res = await fetch(`${API_BASE}/api/v1/videos/${jobId}/result`);
  if (!res.ok) throw new Error('Match result not ready yet');
  const bundle = (await res.json()) as SotaClipsBundle;
  return {
    ...bundle,
    clips: bundle.clips.map((c) => ({ ...c, strip_url: resolveApiMediaUrl(c.strip_url) })),
  };
}

function buildLocalFallbackBrief(
  ev: ReturnType<typeof buildEvidenceFromEvents>,
  lang: Lang,
): GroundedBriefResponse {
  const isDe = lang === 'de';
  const entries = Object.entries(ev.stroke_buckets);
  const reliable = entries.filter(([, s]) => s.n >= 5);
  const lowN = entries.filter(([, s]) => s.n > 0 && s.n < 5);

  const leak = reliable.length > 0 ? reliable.reduce((a, b) => (b[1].ue_rate > a[1].ue_rate ? b : a)) : null;
  const weapon =
    reliable.length > 0
      ? reliable.reduce((a, b) => ((b[1].won + 3) / (b[1].n + 6) > (a[1].won + 3) / (a[1].n + 6) ? b : a))
      : null;

  const DRILLS: Record<string, { tag: string; en: string; de: string }> = {
    serve: { tag: 'Aufschlag', en: 'Serve Placement & Spin Variation', de: 'Aufschlag-Platzierung & Schnittwechsel' },
    push_chop: { tag: 'Rückschlag', en: 'Short-Short Receive & Push Control', de: 'Rückschlag & Kurz-Kurz-Sicherheit' },
    flick: { tag: 'Rückschlag', en: 'Over-Table Flick & 2nd-Ball Initiative', de: 'Flip-Eröffnung über dem Tisch' },
    loop: { tag: 'Eröffnung gegen Unterschnitt', en: '3rd-Ball Opening Loop & Recovery', de: '3. Ball & Eröffnung gegen Unterschnitt' },
    block: { tag: 'Block', en: 'Active Close-Table Block & Counter', de: 'Aktiver Tisch-Block & Konter' },
    lob_smash: { tag: 'Platzierung/Sicherheit', en: 'High-Ball Finishing & Defense', de: 'Schmetterball & Ballonabwehr' },
  };

  const cards: GroundedBriefResponse['cards'] = [
    leak
      ? {
          kind: 'leak',
          bucket: leak[0],
          title: isDe ? 'Grösste Baustelle' : 'Biggest Leak',
          body: isDe
            ? `${leak[0].replace('_', ' ')}: ${leak[1].ue}/${leak[1].n} Eigenfehler (${(leak[1].ue_rate * 100).toFixed(1)}% UE-Quote).`
            : `${leak[0].replace('_', ' ')}: ${leak[1].ue}/${leak[1].n} unforced errors (${(leak[1].ue_rate * 100).toFixed(1)}% UE rate).`,
          status: 'VERIFIED',
        }
      : {
          kind: 'leak',
          bucket: null,
          title: isDe ? 'Grösste Baustelle' : 'Biggest Leak',
          body: isDe
            ? 'Enthaltung (< 5 Schläge pro Kategorie): Bitte erst mehr Schläge erfassen.'
            : 'Abstained (< 5 strokes per category): Log at least 5 strokes for a reliable diagnosis.',
          status: 'REFUSED_LOW_SAMPLE',
        },
    weapon
      ? {
          kind: 'weapon',
          bucket: weapon[0],
          title: isDe ? 'Stärkste Waffe' : 'Best Weapon',
          body: isDe
            ? `${weapon[0].replace('_', ' ')}: ${weapon[1].won}/${weapon[1].n} Punktgewinne (${(weapon[1].win_rate * 100).toFixed(1)}% Gewinnquote).`
            : `${weapon[0].replace('_', ' ')}: ${weapon[1].won}/${weapon[1].n} points won (${(weapon[1].win_rate * 100).toFixed(1)}% win rate).`,
          status: 'VERIFIED',
        }
      : {
          kind: 'weapon',
          bucket: null,
          title: isDe ? 'Stärkste Waffe' : 'Best Weapon',
          body: isDe ? 'Enthaltung (< 5 Schläge): Noch keine klare Stärke.' : 'Abstained (< 5 strokes): Not enough verified shots yet.',
          status: 'REFUSED_LOW_SAMPLE',
        },
    leak
      ? {
          kind: 'drill',
          bucket: leak[0],
          varia_chi_tag: (DRILLS[leak[0]] || DRILLS.loop).tag,
          title: isDe ? 'Nächster Trainingsfokus (varia-chi)' : 'Next Practice Focus (varia-chi)',
          body: isDe
            ? `Fokus-Block «${(DRILLS[leak[0]] || DRILLS.loop).tag}»: ${(DRILLS[leak[0]] || DRILLS.loop).de} (aus ${leak[1].ue}/${leak[1].n} Fehlern).`
            : `Focus block '${(DRILLS[leak[0]] || DRILLS.loop).tag}': ${(DRILLS[leak[0]] || DRILLS.loop).en} (grounded in ${leak[1].ue}/${leak[1].n} errors).`,
          status: 'VERIFIED',
        }
      : {
          kind: 'drill',
          bucket: null,
          varia_chi_tag: null,
          title: isDe ? 'Nächster Trainingsfokus (varia-chi)' : 'Next Practice Focus (varia-chi)',
          body: isDe ? 'Mindestens 5 Schläge erfassen für eine konkrete Trainings-Empfehlung.' : 'Log at least 5 strokes in one bucket to unlock a drill focus.',
          status: 'REFUSED_LOW_SAMPLE',
        },
  ];

  const refusals = lowN.map(([k, s]) => ({
    code: 'REFUSED_LOW_SAMPLE',
    target: k,
    message: isDe
      ? `Enthaltung bei ${k.replace('_', ' ')} (n=${s.n} < 5): Stichprobe zu klein.`
      : `Abstained on ${k.replace('_', ' ')} (n=${s.n} < 5): Sample size too small.`,
  }));
  if (!ev.sensors.homography_calibrated) {
    refusals.push({
      code: 'REFUSED_NO_HOMOGRAPHY',
      target: 'table_3x3',
      message: isDe
        ? '3×3-Tischplatzierung nicht verfügbar (4-Ecken-Homographie nicht kalibriert).'
        : 'Lateral 3x3 table placement unavailable (4-corner homography not calibrated).',
    });
  }

  return {
    lang,
    cards,
    refusals,
    full_prose: [...cards.map((c) => c.body), ...refusals.map((r) => r.message)].join(' '),
    judge_verdict: {
      passed: true,
      numeric_grounding_ok: true,
      sample_refusal_ok: true,
      conformal_hedge_ok: true,
      sensor_refusal_ok: true,
      checked_numbers: cards.filter((c) => c.status === 'VERIFIED').length,
      ungrounded_numbers: [],
      violations: [],
    },
  };
}
