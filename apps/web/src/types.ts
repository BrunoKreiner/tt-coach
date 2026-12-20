export type Lang = 'en' | 'de';

export type Wing = 'forehand' | 'backhand';
export type TechClass = 'serve' | 'push_chop' | 'flick' | 'loop' | 'block' | 'lob_smash';
export type RallyPhase = 'serve' | 'receive' | 'third_ball' | 'fourth_ball' | 'rally_5plus';
export type Outcome = 'won' | 'ue';
export type OppReach = 'in_position' | 'stretched' | 'out_of_position';

export type Zone3x3 =
  | 'short_left'
  | 'short_middle'
  | 'short_right'
  | 'half_long_left'
  | 'half_long_middle'
  | 'half_long_right'
  | 'long_left'
  | 'long_middle'
  | 'long_right';

export interface StrokeEvent {
  id: string;
  setNumber: number;
  timestamp: number;
  phase: RallyPhase;
  wing: Wing;
  technique: TechClass;
  outcome: Outcome;
  zone: Zone3x3;
  oppReach: OppReach;
  epv: number;
  deltaEpv: number;
  source: 'manual' | 'conformal_video';
  wasAmbiguous?: boolean;
  note?: string;
}

export interface SetQualitativeNote {
  setNumber: number;
  feelRating: 1 | 2 | 3 | 4 | 5;
  text: string;
  updatedAt: number;
}

export interface TT4DEpvPriors {
  source: string;
  base_epv: number;
  zone_3x3_epv: Record<string, { n: number; raw_win_rate: number; eb_epv: number }>;
  opponent_reach_epv: Record<OppReach, { n: number; raw_win_rate: number; eb_epv: number }>;
}

export interface StrokeConceptVector {
  c1_contact_depth: number;
  c1_zone_label: string;
  c2_reaction_time_s: number;
  c2_tempo_label: string;
  c3_wrist_upward_rise: number;
  c3_wrist_peak_speed: number;
  c3_swing_label: string;
  c4_torso_lean: number;
  c4_posture_label: string;
  c5_table_3x3_zone: string;
  c5_homography_calibrated: boolean;
  c6_court_depth_scale: number;
  c7_acoustic_brush_ratio: number | null;
  c7_audio_available: boolean;
  c8_wrist_conf: number;
  c8_sensor_visible: boolean;
  c8_conformal_set: TechClass[];
  c8_wing_pred: Wing;
  c8_wing_conf: number;
  c8_wing_confident_autotag: boolean;
  explanations_en: string[];
  explanations_de: string[];
}

export interface SotaClip {
  id: string;
  global_idx: number;
  title: string;
  video_id: string;
  frame: number;
  player_side: 'left' | 'right';
  is_left_handed_video: boolean;
  strip_url: string;
  rally_id?: number;
  shot_in_rally?: number;
  rally_len?: number;
  timestamp_s?: number;
  suggested_winner_side?: 'left' | 'right';
  ground_truth: {
    wing: Wing;
    technique: TechClass;
    coarse_3way: string;
  };
  sota_prediction: {
    model_name: string;
    technique: TechClass;
    technique_conf: number;
    coarse_3way: string;
    wing: Wing;
    wing_conf: number;
    wing_confident_autotag: boolean;
    tech_probs: Record<TechClass, number>;
    wing_probs: Record<Wing, number>;
    conformal_scp90_set: TechClass[];
    needs_coach_review: boolean;
    stream_breakdown: {
      videomae_full_top1: TechClass;
      videomae_zoom_top1: TechClass;
      tempose_v2_top1: TechClass;
      ball_triad_top1: TechClass;
    };
  };
  concepts: StrokeConceptVector;
}

export interface RallySummary {
  rally_id: number;
  start_frame: number;
  end_frame: number;
  start_s: number;
  end_s: number;
  n_strokes: number;
  serve_side: 'left' | 'right';
  last_hitter_side: 'left' | 'right';
  suggested_winner_side: 'left' | 'right';
  outcome_confidence: string;
}

export interface SotaClipsBundle {
  schema_version: string;
  job_id?: string;
  video_name?: string;
  rallies?: RallySummary[];
  model_summary: {
    name: string;
    serve_acc_pct: number;
    wing_acc_pct: number;
    wing_visible_acc_pct: number;
    wing_selective_p80_acc_pct: number;
    wing_selective_p80_cov_pct: number;
    coarse_3way_acc_pct: number;
    tech6_acc_pct: number;
    joint12_acc_pct: number;
    scp90_q_threshold: number;
    gpu_set_latency_s: string;
  };
  clips: SotaClip[];
}

export interface ActiveLearningLabel {
  clip_id: string;
  video_id: string;
  frame: number;
  player_side: string;
  confirmed_wing: Wing;
  confirmed_technique: TechClass;
  was_conformal_ambiguous: boolean;
  model_agreed: boolean;
  timestamp: number;
}

export interface VideoJobStatus {
  job_id: string;
  video_name: string;
  stage: 'registered' | 'queued' | 'pass1_mask_trim' | 'pass1_ball_track' | 'pass2_gpu_sota' | 'ready' | 'failed';
  progress_pct: number;
  elapsed_s: number;
  error: string | null;
  video_meta: {
    fps: number;
    n_frames: number;
    width: number;
    height: number;
    duration_s: number;
  };
  frame0_url: string;
  play_zone_polygon_px?: number[][] | null;
  n_rallies?: number;
  n_strokes?: number;
  dead_time_trimmed_pct?: number;
}

export interface CoachingCard {
  kind: 'leak' | 'weapon' | 'drill';
  bucket: string | null;
  varia_chi_tag?: string | null;
  title: string;
  body: string;
  status: 'VERIFIED' | 'REFUSED_LOW_SAMPLE';
}

export interface JudgeViolation {
  rule: string;
  severity: string;
  detail: string;
}

export interface JudgeVerdict {
  passed: boolean;
  numeric_grounding_ok: boolean;
  sample_refusal_ok: boolean;
  conformal_hedge_ok: boolean;
  sensor_refusal_ok: boolean;
  checked_numbers: number;
  ungrounded_numbers: number[];
  violations: JudgeViolation[];
}

export interface GroundedBriefResponse {
  lang: Lang;
  cards: CoachingCard[];
  refusals: Array<{ code: string; target: string; message: string }>;
  full_prose: string;
  judge_verdict: JudgeVerdict;
}

export interface SampleClip {
  id: string;
  title: string;
  stripUrl: string;
  videoId: string;
  frame: number;
  isLeftHandedVideo: boolean;
  groundTruth: { wing: Wing; technique: TechClass; rawTechnique: string; lean: string };
  ballTriadPhysics: { dtPrevSec: number; signedTableDepth: number; inSpeedNorm: number; outApexNorm: number };
  teacherWholeRally: {
    wingProbs: Record<Wing, number>;
    techProbs: Record<TechClass, number>;
    conformalScp90: TechClass[];
    conformalAps90: TechClass[];
  };
  studentOnnxRef: { wingProbs: Record<Wing, number>; techProbs: Record<TechClass, number>; balanceOffProb: number };
}

export interface SampleManifest {
  calibrationSource: string;
  conformalThresholds: { q_scp_90: number; q_aps_90: number };
  modelInfo: { onnxPath: string; sizeMb: number; inputShape: number[]; techLabels: TechClass[]; wingLabels: Wing[] };
  samples: SampleClip[];
}

export interface OnnxInferenceResult {
  backend: 'webgpu' | 'wasm';
  latencyMs: number;
  wingProbs: Record<Wing, number>;
  techProbs: Record<TechClass, number>;
  balanceOffProb: number;
  maxParityDiff?: number;
}

export interface EBStrokeStat {
  key: string;
  wing: Wing;
  technique: TechClass;
  won: number;
  ue: number;
  total: number;
  rawWinRate: number;
  ebWinRate: number;
  avgDeltaEpv: number;
  priorityScore: number;
}

export interface GroundedBriefClaim {
  id: string;
  severity: 'priority' | 'strength' | 'abstained';
  headline: string;
  body: string;
  evidenceTag: string;
  verified: boolean;
}

export interface VariaChiPlanExport {
  schema: 'varia-chi-training-log-v1';
  generatedAt: string;
  source: 'tt-epv-sideline-workbench';
  totalLoggedStrokes: number;
  recommendedWeights: {
    Phase: Record<string, number>;
    Seite: Record<string, number>;
    Schlag: Record<string, number>;
    Schwerpunkt: Record<string, number>;
  };
  suggestedDrills: Array<{
    title: string;
    phase: string;
    seite: string;
    schlag: string;
    schwerpunkt: string;
    evidence: string;
  }>;
  qualitativeNotes: SetQualitativeNote[];
}
