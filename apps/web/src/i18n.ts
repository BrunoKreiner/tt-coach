import type { Lang, OppReach, RallyPhase, TechClass, Wing } from './types';

export const TECH_LABELS: Record<Lang, Record<TechClass, string>> = {
  en: {
    serve: 'Serve',
    push_chop: 'Push / Chop',
    flick: 'Flick (Chiquita)',
    loop: 'Topspin Loop',
    block: 'Block / Counter',
    lob_smash: 'Lob / Smash',
  },
  de: {
    serve: 'Aufschlag',
    push_chop: 'Schupf / Abwehr',
    flick: 'Flip (Banane)',
    loop: 'Topspin',
    block: 'Block / Konter',
    lob_smash: 'Ballonabwehr / Schuss',
  },
};

export const WING_LABELS: Record<Lang, Record<Wing, string>> = {
  en: { forehand: 'Forehand (FH)', backhand: 'Backhand (BH)' },
  de: { forehand: 'Vorhand (VH)', backhand: 'Rückhand (RH)' },
};

export const WING_SHORT: Record<Lang, Record<Wing, string>> = {
  en: { forehand: 'FH', backhand: 'BH' },
  de: { forehand: 'VH', backhand: 'RH' },
};

export const PHASE_LABELS: Record<Lang, Record<RallyPhase, string>> = {
  en: {
    serve: '1st (Serve)',
    receive: '2nd (Receive)',
    third_ball: '3rd Ball',
    fourth_ball: '4th Ball',
    rally_5plus: 'Rally 5+',
  },
  de: {
    serve: 'Aufschlag',
    receive: 'Rückschlag',
    third_ball: '3. Ball',
    fourth_ball: '4. Ball',
    rally_5plus: 'Ballwechsel 5+',
  },
};

export const REACH_LABELS: Record<Lang, Record<OppReach, string>> = {
  en: {
    in_position: 'Opponent In Position (<0.35m)',
    stretched: 'Opponent Stretched (0.35–0.85m)',
    out_of_position: 'Out of Position (>0.85m)',
  },
  de: {
    in_position: 'Gegner steht gut (<0.35m)',
    stretched: 'Gegner gestreckt (0.35–0.85m)',
    out_of_position: 'Gegner ausgespielt (>0.85m)',
  },
};

export const UI_COPY: Record<Lang, Record<string, string>> = {
  en: {
    appTitle: 'TT-Coach',
    appSubtitle: 'Sideline Match & Video Workbench',
    tabLogger: 'Live 1-Tap Sheet',
    tabVideo: 'AI Video Auto-Labeler',
    tabReport: 'Coaching Summary',
    loadDemo: 'Load Demo Match',
    clearMatch: 'Reset',
    undoLast: 'Undo',
    wonBtn: '+ Won',
    ueBtn: '+ Error (UE)',
    sheetTitle: 'Live Match Tally',
    sheetSubtitle: 'Tap + or − on any stroke. Click a stroke name to see set stats.',
    optionalDrawer: 'Between-Set Notes & Optional Placement Log',
    setNotesTitle: 'Set Feel & Coaching Notes',
    setNotesPlaceholder: 'e.g. Hesitating on opening against short backspin; rushing BH block...',
    recentLog: 'Recent Logged Shots',
    sotaTitle: 'Step 3h SOTA Auto-Labeler & Biomechanical XAI',
    sotaSubtitle: 'Dual-Crop VideoMAE + ViTPose TemPose-TT v2 + 2D Ball Triad · 1-tap Conformal active learning for your club videos.',
    acceptAuto: 'Accept Auto-Label',
    confirmLabel: 'Save Corrected Label',
    exportDataset: 'Export LP-LoRA Dataset JSON',
    homographyDrawer: '4-Corner ITTF Table Calibration (for your 40° Club Videos)',
    edgeCompareDrawer: 'Edge Compression Comparison (Why 3.67 MB Browser ONNX Trails GPU SOTA)',
    runBrowserOnnx: 'Run 3.67 MB Browser ONNX Benchmark',
    runningOnnx: 'Running Browser ONNX...',
    briefTitle: 'Match Summary',
    briefSubtitle: 'Click any card to inspect the underlying stats and verification.',
    techDrawer: 'Technical / ML Details, Grounding Judge & varia-chi JSON',
    judgeTestTitle: 'Live Grounding & Refusal Judge Sandbox',
    runJudgeBtn: 'Run Grounding Judge',
    copyJson: 'Copy Plan JSON',
    downloadJson: 'Download JSON',
    openVariaChi: 'Open varia-chi Training Log',
  },
  de: {
    appTitle: 'TT-Coach',
    appSubtitle: 'Match- & Video-Workbench',
    tabLogger: '1-Tap Strichliste',
    tabVideo: 'KI Video-Auto-Labeler',
    tabReport: 'Coaching-Zusammenfassung',
    loadDemo: 'Demo-Match laden',
    clearMatch: 'Zurücksetzen',
    undoLast: 'Rückgängig',
    wonBtn: '+ Punkt',
    ueBtn: '+ Fehler (UE)',
    sheetTitle: 'Live Strichliste',
    sheetSubtitle: 'Einfach + oder − tippen. Auf einen Schlag klicken für Details.',
    optionalDrawer: 'Satznotizen & optionale Platzierungsdetails',
    setNotesTitle: 'Satzgefühl & Trainer-Notizen',
    setNotesPlaceholder: 'z.B. Zu passiv bei Eröffnung auf kurzen Unterschnitt; RH-Block zu hektisch...',
    recentLog: 'Zuletzt erfasste Schläge',
    sotaTitle: 'Step 3h SOTA Auto-Labeler & Biomechanik-XAI',
    sotaSubtitle: 'Dual-Crop VideoMAE + ViTPose TemPose-TT v2 + 2D Ball-Triade · 1-Tap Active Learning für deine Vereinsvideos.',
    acceptAuto: 'Auto-Label übernehmen',
    confirmLabel: 'Korrektur speichern',
    exportDataset: 'LP-LoRA Datensatz-JSON exportieren',
    homographyDrawer: '4-Ecken ITTF-Tischkalibrierung (für deine 40°-Vereinsvideos)',
    edgeCompareDrawer: 'Edge-Kompressionsvergleich (Warum 3.67 MB Browser-ONNX schwächer ist)',
    runBrowserOnnx: '3.67 MB Browser-ONNX Vergleich starten',
    runningOnnx: 'Berechne Browser-ONNX...',
    briefTitle: 'Match-Zusammenfassung',
    briefSubtitle: 'Auf eine Karte klicken, um Zahlen und Prüfung anzuzeigen.',
    techDrawer: 'Technik / ML-Details, Grounding-Judge & varia-chi JSON',
    judgeTestTitle: 'Live Grounding- & Refusal-Judge Sandbox',
    runJudgeBtn: 'Grounding-Judge prüfen',
    copyJson: 'Plan-JSON kopieren',
    downloadJson: 'JSON herunterladen',
    openVariaChi: 'varia-chi Trainingslog öffnen',
  },
};
