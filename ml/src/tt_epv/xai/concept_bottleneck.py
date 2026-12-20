"""
Deterministic Biomechanical Concept Bottleneck (`C1-C8`) for Table Tennis Coaching XAI
======================================================================================
Extracts 8 directly measurable, coach-verifiable physical concepts per stroke from our
locked Step 3h SOTA pipeline (`ViTPose-Base` + `2D Ball Triad` + `Calibrated Dual-Crop`):

  C1: Contact depth vs. table endline (`d_k`: over-table <0.85 vs. behind-endline >1.05)
  C2: Inter-hit reaction time (`dt_prev` s: hurried close-table <=0.35s vs. full-load >0.42s)
  C3: Dominant wrist upward swing & peak speed (`ViTPose` kinematics)
  C4: Torso lean & balance posture (`forward` / `neutral` / `back_heavy`)
  C5: 3x3 ITTF Table Placement Zone (requires 4-corner homography; explicit sensor refusal on 90° side view!)
  C6: Player court depth scale (`torso_h` proxy for close-table vs. mid-distance)
  C7: Acoustic brush-vs-flat energy ratio (requires 48 kHz audio; explicit sensor refusal when silent!)
  C8: Tactical EPV prior + Split Conformal (`SCP 90%`) uncertainty & Wing confidence

Also fits a transparent Logistic Concept-Bottleneck Explainer (`[C1..C4, C6] -> Tech-6`)
strictly on `train/game_1,2,3,5` to quantify Concept-to-Neural fidelity on unseen `test_1..7`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class StrokeConceptVector:
    c1_contact_depth: float
    c1_zone_label: str
    c2_reaction_time_s: float
    c2_tempo_label: str
    c3_wrist_upward_rise: float
    c3_wrist_peak_speed: float
    c3_swing_label: str
    c4_torso_lean: float
    c4_posture_label: str
    c5_table_3x3_zone: str
    c5_homography_calibrated: bool
    c6_court_depth_scale: float
    c7_acoustic_brush_ratio: float | None
    c7_audio_available: bool
    c8_wrist_conf: float
    c8_sensor_visible: bool
    c8_conformal_set: list[str]
    c8_wing_pred: str
    c8_wing_conf: float
    c8_wing_confident_autotag: bool
    explanations_en: list[str]
    explanations_de: list[str]


def compute_stroke_concepts(
    ball_feat_14: np.ndarray,
    pose_sum_8: np.ndarray,
    conformal_set: list[str],
    wing_pred: str,
    wing_conf: float,
    homography_zone: str | None = None,
    acoustic_brush_ratio: float | None = None,
) -> StrokeConceptVector:
    """Builds the deterministic, coach-verifiable C1-C8 concept vector and EN/DE physical reasons."""
    is_rally_start = bool(ball_feat_14[0] > 0.5)
    dt_prev = float(ball_feat_14[4])
    has_ball = bool(ball_feat_14[7] > 0.5)
    signed_depth = float(ball_feat_14[8])

    lean = float(pose_sum_8[0])
    max_spd = float(pose_sum_8[1])
    swing_up = float(pose_sum_8[3])
    wconf = float(pose_sum_8[6])
    depth_scale = float(pose_sum_8[7])
    sensor_visible = wconf >= 0.30

    # C1: Contact Depth vs. Endline
    if not has_ball:
        c1_lbl = "ball_occluded"
    elif signed_depth < 0.85:
        c1_lbl = "over_table"
    elif signed_depth <= 1.05:
        c1_lbl = "at_endline"
    else:
        c1_lbl = "behind_endline"

    # C2: Inter-Hit Reaction Time
    if is_rally_start or dt_prev >= 1.50:
        c2_lbl = "rally_start_serve_window"
    elif dt_prev <= 0.35:
        c2_lbl = "hurried_close_table"
    elif dt_prev <= 0.55:
        c2_lbl = "standard_rally_tempo"
    else:
        c2_lbl = "deep_high_arc_tempo"

    # C3: Dominant Wrist Kinematics
    if not sensor_visible:
        c3_lbl = "wrist_occluded"
    elif swing_up > 0.18 and max_spd > 0.25:
        c3_lbl = "upward_topspin_brush"
    elif max_spd < 0.18:
        c3_lbl = "compact_flat_control"
    elif swing_up < -0.15:
        c3_lbl = "downward_slice_or_smash"
    else:
        c3_lbl = "forward_drive_transfer"

    # C4: Torso Lean & Balance
    if not sensor_visible:
        c4_lbl = "posture_unavailable"
    elif lean > 0.28:
        c4_lbl = "forward_over_table"
    elif lean < -0.05:
        c4_lbl = "back_heavy_off_balance"
    else:
        c4_lbl = "balanced_athletic"

    # C5 & C7: Explicit sensor-availability gates (zero hallucinated placement or RPM!)
    c5_ok = homography_zone is not None
    c5_val = homography_zone if c5_ok else "UNAVAILABLE_SIDE_VIEW_NO_HOMOGRAPHY"
    c7_ok = acoustic_brush_ratio is not None

    # Build concise, strictly verified EN & DE physical reason chips
    en: list[str] = []
    de: list[str] = []
    if c2_lbl == "rally_start_serve_window":
        en.append("Rally-opening timing (>1.5s gap) — strong serve signature")
        de.append("Ballwechsel-Start (>1.5s Pause) — klares Aufschlag-Signal")
    elif c2_lbl == "hurried_close_table":
        en.append(f"Fast return ({dt_prev:.2f}s reaction time) — typical close-table block/counter tempo")
        de.append(f"Schnelle Reaktion ({dt_prev:.2f}s) — typisches Tisch-Block-/Konter-Tempo")
    else:
        en.append(f"Loaded rally tempo ({dt_prev:.2f}s reaction time)")
        de.append(f"Ausreichend Ausholzeit ({dt_prev:.2f}s Reaktionszeit)")

    if c1_lbl == "over_table":
        en.append(f"Contact over the table (depth {signed_depth:.2f}) — favors Push or Flick")
        de.append(f"Treffpunkt über dem Tisch (Tiefe {signed_depth:.2f}) — spricht für Schupf/Flip")
    elif c1_lbl == "behind_endline":
        en.append(f"Contact behind endline (depth {signed_depth:.2f}) — full topspin/loop space")
        de.append(f"Treffpunkt hinter der Grundlinie (Tiefe {signed_depth:.2f}) — Raum für Topspin")
    elif c1_lbl == "at_endline":
        en.append(f"Contact near endline (depth {signed_depth:.2f})")
        de.append(f"Treffpunkt an der Grundlinie (Tiefe {signed_depth:.2f})")

    if not sensor_visible:
        en.append(f"Player partially off-camera (wrist conf {wconf:.2f}) — posture cues withheld")
        de.append(f"Spieler teilweise außerhalb des Bildes (Conf {wconf:.2f}) — Haltung unterdrückt")
    else:
        if c3_lbl == "upward_topspin_brush":
            en.append(f"Upward wrist acceleration (rise {swing_up:+.2f}, speed {max_spd:.2f}) — topspin brush")
            de.append(f"Aufwärts-Handgelenkszug (Rise {swing_up:+.2f}, Speed {max_spd:.2f}) — Topspin-Zug")
        elif c3_lbl == "compact_flat_control":
            en.append(f"Compact wrist motion (speed {max_spd:.2f}) — flat block or control push")
            de.append(f"Kompakte Armbewegung (Speed {max_spd:.2f}) — Block oder kontrollierter Schupf")
        if c4_lbl == "back_heavy_off_balance":
            en.append("Torso leaning back — recovery balance risk")
            de.append("Oberkörper nach hinten gelehnt — Balance-Risiko")

    if len(conformal_set) >= 2:
        en.append(f"Conformal boundary ({' / '.join(conformal_set)}) — 1-tap coach check recommended")
        de.append(f"Grenzschlag ({' / '.join(conformal_set)}) — 1-Tap-Bestätigung empfohlen")

    return StrokeConceptVector(
        c1_contact_depth=round(signed_depth, 3),
        c1_zone_label=c1_lbl,
        c2_reaction_time_s=round(dt_prev, 3),
        c2_tempo_label=c2_lbl,
        c3_wrist_upward_rise=round(swing_up, 3),
        c3_wrist_peak_speed=round(max_spd, 3),
        c3_swing_label=c3_lbl,
        c4_torso_lean=round(lean, 3),
        c4_posture_label=c4_lbl,
        c5_table_3x3_zone=c5_val,
        c5_homography_calibrated=c5_ok,
        c6_court_depth_scale=round(depth_scale, 3),
        c7_acoustic_brush_ratio=round(acoustic_brush_ratio, 3) if c7_ok else None,
        c7_audio_available=c7_ok,
        c8_wrist_conf=round(wconf, 3),
        c8_sensor_visible=sensor_visible,
        c8_conformal_set=conformal_set,
        c8_wing_pred=wing_pred,
        c8_wing_conf=round(wing_conf, 3),
        c8_wing_confident_autotag=bool(wing_conf >= 0.80 and sensor_visible),
        explanations_en=en,
        explanations_de=de,
    )


def evaluate_concept_bottleneck_fidelity() -> dict[str, Any]:
    """
    Fits a transparent linear Concept Bottleneck Model (`[C1..C4, C6] -> Tech-6`) on `train`
    and measures standalone concept accuracy + Concept-to-Neural fidelity against Step 3h SOTA.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    from tt_epv.vision.distill_videomae_to_mobile import MANIFEST_PATH, TECH_TO_IDX
    from tt_epv.vision.extract_vitpose_2d import POSE_NPZ
    from tt_epv.vision.step3e_whole_rally_context import extract_whole_rally_features
    from tt_epv.vision.step3h_dual_crop_sota import fuse_log_pool
    from tt_epv.vision.step3i_two_player_rally_context import PROBS_CACHE_NPZ, _extract_pose_summary_8

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    kpts_all = np.load(POSE_NPZ)["keypoints"]
    ball_feats, _ = extract_whole_rally_features(manifest)
    pose_sum8 = _extract_pose_summary_8(kpts_all, manifest)

    # 12 purely interpretable physical concept scalars (zero black-box neural embeddings!)
    X_cbm = np.column_stack(
        [
            ball_feats[:, 0],   # is_rally_start
            ball_feats[:, 4],   # dt_prev
            ball_feats[:, 5],   # dt_next
            ball_feats[:, 8],   # signed_depth (C1)
            ball_feats[:, 9],   # height_above_table
            ball_feats[:, 10],  # in_vx
            ball_feats[:, 12],  # out_vx
            ball_feats[:, 13],  # out_apex
            pose_sum8[:, 0],    # torso lean (C4)
            pose_sum8[:, 1],    # wrist peak speed (C3)
            pose_sum8[:, 3],    # wrist upward rise (C3)
            pose_sum8[:, 7],    # depth scale (C6)
        ]
    )
    train_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "train" and r["video_id"] != "train/game_4"]
    test_idx = [i for i, r in enumerate(manifest) if r["official_split"] == "test"]
    y_tr = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in train_idx])
    y_te = np.array([TECH_TO_IDX[manifest[i]["technique"]] for i in test_idx])

    cbm = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=1000))]).fit(X_cbm[train_idx], y_tr)
    pred_cbm = cbm.predict(X_cbm[test_idx])

    fidelity = None
    if PROBS_CACHE_NPZ.exists():
        p = np.load(PROBS_CACHE_NPZ)
        pt_sota = fuse_log_pool([p["pt_full"][test_idx], p["pt_zoom"][test_idx], p["pt_pose"][test_idx], p["pt_ball"][test_idx]], [1.0, 1.0, 1.0, 0.5])
        pred_sota = pt_sota.argmax(1)
        fidelity = round(float(accuracy_score(pred_sota, pred_cbm)) * 100.0, 2)

    return {
        "cbm_feature_count": int(X_cbm.shape[1]),
        "cbm_standalone_tech6_acc_pct": round(float(accuracy_score(y_te, pred_cbm)) * 100.0, 2),
        "cbm_standalone_macro_f1_pct": round(float(f1_score(y_te, pred_cbm, average="macro", zero_division=0)) * 100.0, 2),
        "cbm_serve_f1_pct": round(float(f1_score(y_te == 0, pred_cbm == 0)) * 100.0, 2),
        "concept_to_sota_fidelity_pct": fidelity,
    }


def concept_to_dict(c: StrokeConceptVector) -> dict[str, Any]:
    return asdict(c)
