-- TT-Coach SOTA & Grounded XAI Relational Schema (Neon / Supabase Postgres Free Tier)
-- Clean-room ANSI-compatible DDL (also verified against SQLite in CI unit tests)

CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    recorded_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    player_name TEXT NOT NULL,
    opponent_name TEXT,
    camera_angle TEXT NOT NULL DEFAULT '40deg_rear_corner',
    homography_calibrated BOOLEAN NOT NULL DEFAULT FALSE,
    audio_available BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS homography_calibrations (
    calibration_id TEXT PRIMARY KEY,
    match_id TEXT NOT NULL REFERENCES matches(match_id) ON DELETE CASCADE,
    corners_px_json TEXT NOT NULL,
    homography_matrix_json TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS stroke_events (
    event_id TEXT PRIMARY KEY,
    match_id TEXT NOT NULL REFERENCES matches(match_id) ON DELETE CASCADE,
    set_number INTEGER NOT NULL CHECK (set_number BETWEEN 1 AND 7),
    frame_idx INTEGER,
    phase TEXT NOT NULL,
    wing TEXT NOT NULL CHECK (wing IN ('forehand', 'backhand')),
    technique TEXT NOT NULL CHECK (technique IN ('serve', 'push_chop', 'flick', 'loop', 'block', 'lob_smash')),
    outcome TEXT NOT NULL CHECK (outcome IN ('won', 'ue')),
    zone_3x3 TEXT,
    epv REAL,
    delta_epv REAL,
    conformal_set_json TEXT,
    concepts_json TEXT,
    source TEXT NOT NULL CHECK (source IN ('manual', 'conformal_video')),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS active_learning_labels (
    label_id TEXT PRIMARY KEY,
    match_id TEXT REFERENCES matches(match_id) ON DELETE SET NULL,
    clip_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    player_side TEXT NOT NULL CHECK (player_side IN ('left', 'right')),
    confirmed_wing TEXT NOT NULL CHECK (confirmed_wing IN ('forehand', 'backhand')),
    confirmed_technique TEXT NOT NULL CHECK (confirmed_technique IN ('serve', 'push_chop', 'flick', 'loop', 'block', 'lob_smash')),
    was_conformal_ambiguous BOOLEAN NOT NULL DEFAULT FALSE,
    model_agreed BOOLEAN NOT NULL DEFAULT TRUE,
    exported_for_lp_lora BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS coaching_brief_audits (
    audit_id TEXT PRIMARY KEY,
    match_id TEXT REFERENCES matches(match_id) ON DELETE SET NULL,
    lang TEXT NOT NULL CHECK (lang IN ('en', 'de')),
    passed BOOLEAN NOT NULL,
    checked_numbers INTEGER NOT NULL DEFAULT 0,
    ungrounded_count INTEGER NOT NULL DEFAULT 0,
    violations_json TEXT NOT NULL DEFAULT '[]',
    brief_prose TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stroke_events_match ON stroke_events(match_id, set_number);
CREATE INDEX IF NOT EXISTS idx_al_labels_lora ON active_learning_labels(exported_for_lp_lora, was_conformal_ambiguous);
