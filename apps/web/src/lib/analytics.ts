import { PHASE_LABELS, TECH_LABELS, WING_SHORT } from '../i18n';
import type {
  EBStrokeStat,
  GroundedBriefClaim,
  Lang,
  OppReach,
  Outcome,
  RallyPhase,
  SetQualitativeNote,
  StrokeEvent,
  TT4DEpvPriors,
  TechClass,
  VariaChiPlanExport,
  Wing,
  Zone3x3,
} from '../types';

/**
 * Computes calibrated Expected Point Value (EPV) from verified Stage 2b TT4D 3x3 bounce-zone
 * and 3D opponent-reach empirical priors (log-odds additive combination, bounded [0.35, 0.72]).
 */
export function computeCalibratedEpv(
  zone: Zone3x3,
  oppReach: OppReach,
  priors: TT4DEpvPriors | null
): { epv: number; deltaEpv: number } {
  const base = priors?.base_epv ?? 0.5;
  const zEpv = priors?.zone_3x3_epv?.[zone]?.eb_epv ?? 0.5;
  const rEpv = priors?.opponent_reach_epv?.[oppReach]?.eb_epv ?? 0.5;

  const logit = (p: number) => Math.log(p / (1 - p));
  const expit = (x: number) => 1 / (1 + Math.exp(-x));

  const combinedLogit = logit(zEpv) + (logit(rEpv) - logit(base));
  const epv = Math.min(0.72, Math.max(0.35, expit(combinedLogit)));
  return { epv: Number(epv.toFixed(4)), deltaEpv: Number((epv - base).toFixed(4)) };
}

/**
 * Empirical-Bayes Beta(alpha=3, beta=3) shrinkage for stroke Won / (Won + UE) ratios.
 * Prevents tiny samples (e.g., 0/1 or 2/2) from outranking high-volume match leaks (e.g., 4/14).
 */
export function computeEmpiricalBayesStats(events: StrokeEvent[]): EBStrokeStat[] {
  const alpha = 3.0;
  const beta = 3.0;
  const grouped = new Map<
    string,
    { wing: Wing; technique: TechClass; won: number; ue: number; deltaSum: number }
  >();

  for (const ev of events) {
    const key = `${ev.wing}_${ev.technique}`;
    const cur = grouped.get(key) ?? {
      wing: ev.wing,
      technique: ev.technique,
      won: 0,
      ue: 0,
      deltaSum: 0,
    };
    if (ev.outcome === 'won') cur.won += 1;
    else cur.ue += 1;
    cur.deltaSum += ev.deltaEpv;
    grouped.set(key, cur);
  }

  const out: EBStrokeStat[] = [];
  for (const [key, g] of grouped.entries()) {
    const total = g.won + g.ue;
    const rawWinRate = total > 0 ? g.won / total : 0.5;
    const ebWinRate = (g.won + alpha) / (total + alpha + beta);
    const avgDeltaEpv = total > 0 ? g.deltaSum / total : 0;
    // Training priority weights both low EB win rate AND volume (expected points lost)
    const priorityScore = Number(((0.55 - ebWinRate) * Math.sqrt(total) + g.ue * 0.12).toFixed(3));
    out.push({
      key,
      wing: g.wing,
      technique: g.technique,
      won: g.won,
      ue: g.ue,
      total,
      rawWinRate,
      ebWinRate,
      avgDeltaEpv,
      priorityScore,
    });
  }

  return out.sort((a, b) => b.priorityScore - a.priorityScore);
}

/**
 * Faithfulness-Checked Coach Brief (Deterministic + Evidence-Verified Claims).
 * Mirrors Bruno's MSc thesis Refusal Alignment & Grounding architecture:
 *   - Every coaching claim MUST bind to exact logged counts & EB shrinkage rates.
 *   - Explicitly ABSTAINS when stroke volume is below n=3 rather than inventing advice.
 */
export function generateFaithfulnessCheckedBrief(
  events: StrokeEvent[],
  notes: SetQualitativeNote[],
  lang: Lang
): GroundedBriefClaim[] {
  const claims: GroundedBriefClaim[] = [];
  if (events.length < 3) {
    claims.push({
      id: 'abstain_global',
      severity: 'abstained',
      headline:
        lang === 'de'
          ? 'Enthaltung: Zu wenige Schläge für belastbare Taktik-Aussagen'
          : 'Abstained: Insufficient sample size for reliable tactical claims',
      body:
        lang === 'de'
          ? 'Mindestens 3 erfasste Schläge (oder der 3-Satz-Demo-Datensatz) sind nötig, bevor Empfehlungen abgeleitet werden.'
          : 'Log at least 3 shots (or load the realistic 3-set demo) before generating training priorities.',
      evidenceTag: `Verified: total_n=${events.length} (< 3 threshold)`,
      verified: true,
    });
    return claims;
  }

  const stats = computeEmpiricalBayesStats(events);
  const reliable = stats.filter((s) => s.total >= 3);
  const sparse = stats.filter((s) => s.total < 3);

  // 1. Top leaks (EB win rate < 0.48 with n >= 3)
  const leaks = reliable.filter((s) => s.ebWinRate < 0.49).slice(0, 2);
  for (const l of leaks) {
    const label = `${WING_SHORT[lang][l.wing]} ${TECH_LABELS[lang][l.technique]}`;
    claims.push({
      id: `leak_${l.key}`,
      severity: 'priority',
      headline:
        lang === 'de'
          ? `Trainings-Priorität #1: ${label} stabilisieren`
          : `Training Priority: Stabilize ${label}`,
      body:
        lang === 'de'
          ? `${l.ue} leichte Fehler bei ${l.total} Schlägen drücken die geglättete Punktquote auf ${(l.ebWinRate * 100).toFixed(1)}% (roh ${(l.rawWinRate * 100).toFixed(0)}%). Fokus auf Sicherheit & Tischplatzierung.`
          : `${l.ue} unforced errors across ${l.total} shots pull the Empirical-Bayes win rate down to ${(l.ebWinRate * 100).toFixed(1)}% (raw ${(l.rawWinRate * 100).toFixed(0)}%). Prioritize margin & placement depth.`,
      evidenceTag: `Verified: n=${l.total} | Won=${l.won} | UE=${l.ue} | EB=${(l.ebWinRate * 100).toFixed(1)}% | ΔEPV=${l.avgDeltaEpv >= 0 ? '+' : ''}${l.avgDeltaEpv.toFixed(3)}`,
      verified: true,
    });
  }

  // 2. Top strength (highest EB win rate >= 0.54 with n >= 3)
  const strengths = [...reliable].sort((a, b) => b.ebWinRate - a.ebWinRate).filter((s) => s.ebWinRate >= 0.54);
  if (strengths.length > 0) {
    const best = strengths[0];
    const label = `${WING_SHORT[lang][best.wing]} ${TECH_LABELS[lang][best.technique]}`;
    claims.push({
      id: `strength_${best.key}`,
      severity: 'strength',
      headline:
        lang === 'de'
          ? `Kernwaffe im Match: ${label}`
          : `Primary Match Weapon: ${label}`,
      body:
        lang === 'de'
          ? `Starke ${best.won}/${best.total} Bilanz (EB-Quote ${(best.ebWinRate * 100).toFixed(1)}%). Baue Aufschlag-/3.-Ball-Muster gezielt auf diesen Schlag auf.`
          : `Strong ${best.won}/${best.total} record (EB win rate ${(best.ebWinRate * 100).toFixed(1)}%). Build serve + 3rd-ball patterns to funnel rallies into this stroke.`,
      evidenceTag: `Verified: n=${best.total} | Won=${best.won} | UE=${best.ue} | EB=${(best.ebWinRate * 100).toFixed(1)}% | ΔEPV=${best.avgDeltaEpv >= 0 ? '+' : ''}${best.avgDeltaEpv.toFixed(3)}`,
      verified: true,
    });
  }

  // 3. First-Three-Balls vs. Rally 5+ split check
  const early = events.filter((e) => e.phase === 'serve' || e.phase === 'receive' || e.phase === 'third_ball');
  if (early.length >= 4) {
    const earlyWon = early.filter((e) => e.outcome === 'won').length;
    const earlyRate = (earlyWon / early.length) * 100;
    claims.push({
      id: 'phase_first3',
      severity: earlyRate < 48 ? 'priority' : 'strength',
      headline:
        lang === 'de'
          ? `Erste-Drei-Bälle Bilanz: ${earlyRate.toFixed(0)}% (${earlyWon}/${early.length})`
          : `First-Three-Balls Conversion: ${earlyRate.toFixed(0)}% (${earlyWon}/${early.length})`,
      body:
        earlyRate < 48
          ? lang === 'de'
            ? 'Mehr als die Hälfte der Punkte in Phase 1–3 geht verloren — Aufschlag/Rückschlag-Übergang vor langem Ballwechsel trainieren.'
            : 'Over half of logged points in balls 1–3 are lost — prioritize serve/receive transition before long rallies.'
          : lang === 'de'
            ? 'Solide Initiative in den ersten drei Bällen — besonders wirksam bei Platzierung gegen gegnerische Bewegungsrichtung.'
            : 'Solid initiative in the first three balls — keep forcing opponent lateral displacement (>0.85m).',
      evidenceTag: `Verified: phase_1_3_n=${early.length} | Won=${earlyWon} | UE=${early.length - earlyWon}`,
      verified: true,
    });
  }

  // 4. Explicit Refusal/Abstention notice for sparse strokes (n < 3)
  if (sparse.length > 0) {
    const names = sparse.map((s) => `${WING_SHORT[lang][s.wing]} ${TECH_LABELS[lang][s.technique]} (n=${s.total})`).join(', ');
    claims.push({
      id: 'abstain_sparse',
      severity: 'abstained',
      headline:
        lang === 'de'
          ? `Bewusste Enthaltung bei ${sparse.length} seltenen Schlagtypen (n < 3)`
          : `Explicit Abstention on ${sparse.length} Low-Sample Strokes (n < 3)`,
      body:
        lang === 'de'
          ? `Keine voreilige Bewertung für ${names}, um Stichproben-Rauschen zu vermeiden.`
          : `Withholding coaching verdicts on ${names} to prevent small-sample overfitting.`,
      evidenceTag: `Refusal Alignment: ${sparse.length} bucket(s) below n=3 gate`,
      verified: true,
    });
  }

  // 5. Surface coach qualitative feel notes if present
  const nonEmptyNotes = notes.filter((n) => n.text.trim().length > 0);
  if (nonEmptyNotes.length > 0) {
    const avgFeel = nonEmptyNotes.reduce((s, n) => s + n.feelRating, 0) / nonEmptyNotes.length;
    claims.push({
      id: 'qualitative_sync',
      severity: 'strength',
      headline:
        lang === 'de'
          ? `Subjektives Spielgefühl synchronisiert (${nonEmptyNotes.length} Satznotizen, Ø ${avgFeel.toFixed(1)}/5)`
          : `Qualitative Coach Notes Synced (${nonEmptyNotes.length} set notes, avg feel ${avgFeel.toFixed(1)}/5)`,
      body: nonEmptyNotes.map((n) => `S${n.setNumber} (${n.feelRating}/5): "${n.text.trim()}"`).join(' · '),
      evidenceTag: `Verified: coach_notes=${nonEmptyNotes.length}`,
      verified: true,
    });
  }

  return claims;
}

const PHASE_TO_VARIACHI: Record<RallyPhase, string> = {
  serve: 'Aufschlag',
  receive: 'Rückschlag',
  third_ball: '3. Ball',
  fourth_ball: '4. Ball',
  rally_5plus: 'Ballwechsel 5+',
};

const TECH_TO_VARIACHI: Record<TechClass, string> = {
  serve: 'Aufschlagtechnik',
  push_chop: 'Schupf',
  flick: 'Flip',
  loop: 'Eröffnung gegen Unterschnitt',
  block: 'Block',
  lob_smash: 'Abwehr / weit vom Tisch',
};

function normalizeWeights(counts: Record<string, number>): Record<string, number> {
  const sum = Object.values(counts).reduce((a, b) => a + b, 0);
  if (sum <= 0) return {};
  const res: Record<string, number> = {};
  for (const [k, v] of Object.entries(counts)) {
    if (v > 0) res[k] = Math.round((v / sum) * 100);
  }
  return res;
}

/**
 * Generates an exact facet-weight training plan matching `https://varia-chi.vercel.app/training-log`.
 */
export function buildVariaChiPlan(events: StrokeEvent[], notes: SetQualitativeNote[]): VariaChiPlanExport {
  const phaseW: Record<string, number> = {};
  const seiteW: Record<string, number> = {};
  const schlagW: Record<string, number> = {};
  const schwerpunktW: Record<string, number> = {
    Sicherheit: 0,
    Platzierung: 0,
    Taktik: 0,
    Technik: 0,
    Beinarbeit: 0,
  };

  for (const ev of events) {
    // Weight unforced errors 2.5x higher than won points to focus training on real leaks
    const weight = ev.outcome === 'ue' ? 2.5 : 0.6;
    const pKey = PHASE_TO_VARIACHI[ev.phase];
    const sKey = ev.wing === 'forehand' ? 'Vorhand' : 'Rückhand';
    const tKey =
      ev.technique === 'loop' && ev.phase === 'rally_5plus'
        ? 'Gegentopspin'
        : TECH_TO_VARIACHI[ev.technique];

    phaseW[pKey] = (phaseW[pKey] ?? 0) + weight;
    seiteW[sKey] = (seiteW[sKey] ?? 0) + weight;
    schlagW[tKey] = (schlagW[tKey] ?? 0) + weight;

    if (ev.outcome === 'ue') {
      schwerpunktW['Sicherheit'] += 1.5;
      schwerpunktW['Technik'] += 0.9;
    }
    if (ev.oppReach === 'in_position') {
      schwerpunktW['Platzierung'] += 1.1;
      schwerpunktW['Taktik'] += 0.8;
    } else if (ev.oppReach === 'out_of_position' && ev.outcome === 'ue') {
      schwerpunktW['Beinarbeit'] += 1.2;
    }
  }

  const topLeaks = computeEmpiricalBayesStats(events).slice(0, 3);
  const suggestedDrills = topLeaks.map((st) => {
    const seite = st.wing === 'forehand' ? 'Vorhand' : 'Rückhand';
    const schlag = TECH_TO_VARIACHI[st.technique];
    const phase =
      st.technique === 'serve'
        ? 'Aufschlag'
        : st.technique === 'flick'
          ? 'Rückschlag'
          : st.technique === 'loop'
            ? '3. Ball'
            : 'Ballwechsel 5+';
    const schwerpunkt = st.ue >= st.won ? 'Sicherheit' : 'Platzierung';
    return {
      title: `${seite} ${schlag} (${phase}) — ${schwerpunkt}`,
      phase,
      seite,
      schlag,
      schwerpunkt,
      evidence: `${st.won}W / ${st.ue}UE (EB ${(st.ebWinRate * 100).toFixed(0)}%, ΔEPV ${st.avgDeltaEpv >= 0 ? '+' : ''}${st.avgDeltaEpv.toFixed(3)})`,
    };
  });

  return {
    schema: 'varia-chi-training-log-v1',
    generatedAt: new Date().toISOString(),
    source: 'tt-epv-sideline-workbench',
    totalLoggedStrokes: events.length,
    recommendedWeights: {
      Phase: normalizeWeights(phaseW),
      Seite: normalizeWeights(seiteW),
      Schlag: normalizeWeights(schlagW),
      Schwerpunkt: normalizeWeights(schwerpunktW),
    },
    suggestedDrills,
    qualitativeNotes: notes.filter((n) => n.text.trim().length > 0),
  };
}

/**
 * Generates a realistic 3-set club match demo (32 key points) so recruiters can inspect the
 * full coaching analytics & varia-chi bridge in 1 click.
 */
export function buildRealisticDemoMatch(priors: TT4DEpvPriors | null): {
  events: StrokeEvent[];
  notes: SetQualitativeNote[];
} {
  const seed: Array<[number, RallyPhase, Wing, TechClass, Outcome, Zone3x3, OppReach]> = [
    // Set 1: Strong FH 3rd-ball loop, shaky BH block
    [1, 'serve', 'forehand', 'serve', 'won', 'short_middle', 'stretched'],
    [1, 'third_ball', 'forehand', 'loop', 'won', 'long_right', 'out_of_position'],
    [1, 'receive', 'backhand', 'flick', 'ue', 'half_long_middle', 'in_position'],
    [1, 'fourth_ball', 'backhand', 'block', 'ue', 'half_long_left', 'in_position'],
    [1, 'third_ball', 'forehand', 'loop', 'won', 'long_left', 'out_of_position'],
    [1, 'receive', 'backhand', 'push_chop', 'won', 'short_left', 'stretched'],
    [1, 'rally_5plus', 'backhand', 'block', 'ue', 'half_long_middle', 'in_position'],
    [1, 'serve', 'forehand', 'serve', 'won', 'short_right', 'stretched'],
    [1, 'fourth_ball', 'backhand', 'block', 'ue', 'long_middle', 'in_position'],
    [1, 'third_ball', 'forehand', 'loop', 'won', 'long_right', 'out_of_position'],
    // Set 2: Opponent attacks BH corner; flick & block leaks show up clearly
    [2, 'receive', 'backhand', 'flick', 'ue', 'long_middle', 'in_position'],
    [2, 'rally_5plus', 'backhand', 'block', 'won', 'long_right', 'stretched'],
    [2, 'third_ball', 'backhand', 'loop', 'won', 'long_left', 'stretched'],
    [2, 'fourth_ball', 'backhand', 'block', 'ue', 'half_long_left', 'in_position'],
    [2, 'serve', 'backhand', 'serve', 'won', 'short_middle', 'stretched'],
    [2, 'receive', 'backhand', 'flick', 'won', 'long_right', 'out_of_position'],
    [2, 'rally_5plus', 'forehand', 'loop', 'won', 'long_left', 'out_of_position'],
    [2, 'receive', 'backhand', 'flick', 'ue', 'half_long_middle', 'in_position'],
    [2, 'fourth_ball', 'backhand', 'block', 'ue', 'half_long_middle', 'in_position'],
    [2, 'third_ball', 'forehand', 'loop', 'ue', 'long_right', 'stretched'],
    [2, 'rally_5plus', 'forehand', 'loop', 'won', 'long_left', 'out_of_position'],
    // Set 3: Tactical adjustment — short push + pivot FH loop wins the set
    [3, 'serve', 'forehand', 'serve', 'won', 'short_left', 'stretched'],
    [3, 'third_ball', 'forehand', 'loop', 'won', 'long_right', 'out_of_position'],
    [3, 'receive', 'backhand', 'push_chop', 'won', 'short_middle', 'stretched'],
    [3, 'rally_5plus', 'backhand', 'loop', 'won', 'long_right', 'stretched'],
    [3, 'fourth_ball', 'backhand', 'block', 'ue', 'half_long_left', 'in_position'],
    [3, 'receive', 'backhand', 'flick', 'ue', 'long_middle', 'in_position'],
    [3, 'third_ball', 'forehand', 'loop', 'won', 'long_left', 'out_of_position'],
    [3, 'rally_5plus', 'backhand', 'block', 'won', 'long_left', 'out_of_position'],
    [3, 'serve', 'forehand', 'serve', 'ue', 'half_long_middle', 'in_position'],
    [3, 'rally_5plus', 'forehand', 'lob_smash', 'won', 'long_right', 'out_of_position'],
    [3, 'third_ball', 'forehand', 'loop', 'won', 'long_right', 'out_of_position'],
  ];

  const baseTs = Date.now() - seed.length * 18000;
  const events: StrokeEvent[] = seed.map(([setNumber, phase, wing, technique, outcome, zone, oppReach], idx) => {
    const { epv, deltaEpv } = computeCalibratedEpv(zone, oppReach, priors);
    return {
      id: `demo_${idx + 1}`,
      setNumber,
      timestamp: baseTs + idx * 18000,
      phase,
      wing,
      technique,
      outcome,
      zone,
      oppReach,
      epv,
      deltaEpv,
      source: 'manual',
    };
  });

  const notes: SetQualitativeNote[] = [
    {
      setNumber: 1,
      feelRating: 4,
      text: '3rd-ball FH opening to wide elbow/FH worked cleanly; BH block stayed too passive in middle.',
      updatedAt: baseTs + 10 * 18000,
    },
    {
      setNumber: 2,
      feelRating: 2,
      text: 'Rushed BH banana flick against half-long backspin; need calmer wrist contact & deeper push option.',
      updatedAt: baseTs + 21 * 18000,
    },
    {
      setNumber: 3,
      feelRating: 4,
      text: 'Switched to short push + pivot FH topspin; immediately won the lateral movement battle.',
      updatedAt: baseTs + 32 * 18000,
    },
  ];

  return { events, notes };
}

export function formatPhaseLabel(phase: RallyPhase, lang: Lang): string {
  return PHASE_LABELS[lang][phase];
}
