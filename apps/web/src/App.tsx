import React, { useEffect, useState } from 'react';
import { Activity, ClipboardList, Cpu, Globe } from 'lucide-react';
import { CourtsideLogger } from './components/CourtsideLogger';
import { MatchReportBridge } from './components/MatchReportBridge';
import { VideoOnnxLab } from './components/VideoOnnxLab';
import { UI_COPY } from './i18n';
import { buildRealisticDemoMatch } from './lib/analytics';
import { checkApiHealth, fetchSotaClipsBundle } from './lib/apiClient';
import type {
  ActiveLearningLabel,
  Lang,
  SampleManifest,
  SetQualitativeNote,
  SotaClipsBundle,
  StrokeEvent,
  TT4DEpvPriors,
} from './types';

type TabId = 'logger' | 'video' | 'report';

const STORAGE_EVENTS_KEY = 'tt_epv_events_v2';
const STORAGE_NOTES_KEY = 'tt_epv_notes_v2';
const STORAGE_AL_KEY = 'tt_al_labels_v1';

export const App: React.FC = () => {
  const [lang, setLang] = useState<Lang>('en');
  const [tab, setTab] = useState<TabId>('logger');
  const [priors, setPriors] = useState<TT4DEpvPriors | null>(null);
  const [legacyManifest, setLegacyManifest] = useState<SampleManifest | null>(null);
  const [sotaBundle, setSotaBundle] = useState<SotaClipsBundle | null>(null);
  const [sotaSource, setSotaSource] = useState<'fastapi' | 'static'>('static');
  const [apiOnline, setApiOnline] = useState(false);
  const [homographyCalibrated, setHomographyCalibrated] = useState(false);

  const [events, setEvents] = useState<StrokeEvent[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_EVENTS_KEY);
      return raw ? (JSON.parse(raw) as StrokeEvent[]) : [];
    } catch {
      return [];
    }
  });

  const [notes, setNotes] = useState<SetQualitativeNote[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_NOTES_KEY);
      return raw ? (JSON.parse(raw) as SetQualitativeNote[]) : [];
    } catch {
      return [];
    }
  });

  const [activeLabels, setActiveLabels] = useState<ActiveLearningLabel[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_AL_KEY);
      return raw ? (JSON.parse(raw) as ActiveLearningLabel[]) : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    checkApiHealth().then((h) => setApiOnline(h.online));
    fetchSotaClipsBundle().then(({ bundle, source }) => {
      setSotaBundle(bundle);
      setSotaSource(source);
    });

    fetch('/models/tt4d_epv_priors.json')
      .then((r) => r.json())
      .then((d: TT4DEpvPriors) => setPriors(d))
      .catch(() => {});

    fetch('/samples/sample_clips_manifest.json')
      .then((r) => r.json())
      .then((d: SampleManifest) => setLegacyManifest(d))
      .catch(() => {});
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_EVENTS_KEY, JSON.stringify(events));
    } catch {
      // ignore
    }
  }, [events]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_NOTES_KEY, JSON.stringify(notes));
    } catch {
      // ignore
    }
  }, [notes]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_AL_KEY, JSON.stringify(activeLabels));
    } catch {
      // ignore
    }
  }, [activeLabels]);

  const handleAddEvent = (ev: StrokeEvent) => setEvents((prev) => [...prev, ev]);
  const handleUpsertEvent = (ev: StrokeEvent) => {
    setEvents((prev) => {
      const idx = prev.findIndex((item) => item.id === ev.id);
      if (idx === -1) return [...prev, ev];
      const next = prev.slice();
      next[idx] = ev;
      return next;
    });
  };
  const handleUndo = () => setEvents((prev) => prev.slice(0, -1));
  const handleClear = () => {
    setEvents([]);
    setNotes([]);
  };
  const handleLoadDemo = () => {
    const demo = buildRealisticDemoMatch(priors);
    setEvents(demo.events);
    setNotes(demo.notes);
  };
  const handleSaveNote = (note: SetQualitativeNote) => {
    setNotes((prev) => {
      const rest = prev.filter((n) => n.setNumber !== note.setNumber);
      return [...rest, note].sort((a, b) => a.setNumber - b.setNumber);
    });
  };
  const handleSaveActiveLabel = (lbl: ActiveLearningLabel) => {
    setActiveLabels((prev) => [...prev.filter((x) => x.clip_id !== lbl.clip_id), lbl]);
  };

  const t = UI_COPY[lang];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">TT</div>
            <div>
              <h1 className="brand-title">{t.appTitle}</h1>
              <p className="brand-sub">{t.appSubtitle}</p>
            </div>
          </div>

          <div className="topbar-actions">
            <span className={`mono status-chip ${apiOnline ? 'chip-live' : ''}`} title="Step 3h Dual-Crop SOTA Backend">
              {apiOnline ? '● Live' : '○ Local'}
            </span>
            <button
              type="button"
              className="btn btn-lang"
              onClick={() => setLang((l) => (l === 'en' ? 'de' : 'en'))}
            >
              <Globe size={14} /> {lang === 'en' ? 'DE' : 'EN'}
            </button>
          </div>
        </div>

        <nav className="tab-nav">
          <button
            type="button"
            className={`tab-btn ${tab === 'logger' ? 'active' : ''}`}
            onClick={() => setTab('logger')}
          >
            <Activity size={16} /> {t.tabLogger}
            {events.length > 0 && <span className="tab-count mono">{events.length}</span>}
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'video' ? 'active' : ''}`}
            onClick={() => setTab('video')}
          >
            <Cpu size={16} /> {t.tabVideo}
            {activeLabels.length > 0 && <span className="tab-count mono">{activeLabels.length}</span>}
          </button>
          <button
            type="button"
            className={`tab-btn ${tab === 'report' ? 'active' : ''}`}
            onClick={() => setTab('report')}
          >
            <ClipboardList size={16} /> {t.tabReport}
          </button>
        </nav>
      </header>

      <main className="main-container">
        {tab === 'logger' && (
          <CourtsideLogger
            lang={lang}
            events={events}
            notes={notes}
            priors={priors}
            onAddEvent={handleAddEvent}
            onUndo={handleUndo}
            onLoadDemo={handleLoadDemo}
            onClear={handleClear}
            onSaveNote={handleSaveNote}
          />
        )}
        {tab === 'video' && (
          <VideoOnnxLab
            lang={lang}
            apiOnline={apiOnline}
            sotaBundle={sotaBundle}
            sotaSource={sotaSource}
            legacyManifest={legacyManifest}
            priors={priors}
            activeLabels={activeLabels}
            homographyCalibrated={homographyCalibrated}
            onSaveActiveLabel={handleSaveActiveLabel}
            onPushToMatch={handleUpsertEvent}
            onHomographyCalibrated={() => setHomographyCalibrated(true)}
            onLoadAnalyzedBundle={(bundle) => {
              setSotaBundle(bundle);
              setSotaSource('fastapi');
              setHomographyCalibrated(true);
            }}
          />
        )}
        {tab === 'report' && (
          <MatchReportBridge
            lang={lang}
            events={events}
            notes={notes}
            homographyCalibrated={homographyCalibrated}
            onLoadDemo={handleLoadDemo}
            onNavigateTab={setTab}
          />
        )}
      </main>

      <footer className="footer">
        <span className="mono">TT-Coach · Clean-Room MIT/Apache-2.0</span>
      </footer>
    </div>
  );
};
