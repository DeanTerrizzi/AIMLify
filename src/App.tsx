import { lazy, Suspense, useEffect, useRef } from 'react';
import { Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { LoaderCircle } from 'lucide-react';
import { Sidebar } from './components/layout/Sidebar';
import { BottomNav, MobileHeader } from './components/layout/MobileNav';
import { ErrorBoundary, PageProblem } from './components/ErrorBoundary';
import { Toasts } from './components/Toasts';
import { LevelUpModal } from './components/LevelUpModal';
import { UpdateBanner } from './components/UpdateBanner';
import { WhatsNewCard } from './components/WhatsNewCard';
import { RELEASES, whatsNewStep } from './content/releases';
import { configureFx } from './lib/fx';
import { isMac, onCommand, onNavigate, onUpdateStatus, appInfo, checkForUpdatesQuietly } from './lib/platform';
import { initNativeShell } from './lib/native';
import { startReminders } from './lib/reminders';
import { isWebVersion, protectProgress } from './lib/web';
import { useApplyTheme } from './lib/theme';
import { cn } from './lib/util';
import { useProgress } from './store/progress';
import { useUI } from './store/ui';
import { Onboarding } from './pages/Onboarding';
import { Home } from './pages/Home';

const Learn = lazy(() => import('./pages/Learn').then((m) => ({ default: m.Learn })));
const TrackPage = lazy(() => import('./pages/TrackPage').then((m) => ({ default: m.TrackPage })));
const LessonPage = lazy(() => import('./pages/LessonPage').then((m) => ({ default: m.LessonPage })));
const Practice = lazy(() => import('./pages/Practice').then((m) => ({ default: m.Practice })));
const ProblemPage = lazy(() => import('./pages/ProblemPage').then((m) => ({ default: m.ProblemPage })));
const Labs = lazy(() => import('./pages/Labs').then((m) => ({ default: m.Labs })));
const LabPage = lazy(() => import('./pages/LabPage').then((m) => ({ default: m.LabPage })));
const Interview = lazy(() => import('./pages/Interview').then((m) => ({ default: m.Interview })));
const NapkinMath = lazy(() => import('./pages/NapkinMath').then((m) => ({ default: m.NapkinMath })));
const TrainingDoctor = lazy(() => import('./pages/TrainingDoctor').then((m) => ({ default: m.TrainingDoctor })));
const MockInterview = lazy(() => import('./pages/MockInterview').then((m) => ({ default: m.MockInterview })));
const Gauntlet = lazy(() => import('./pages/Gauntlet').then((m) => ({ default: m.Gauntlet })));
const ShapeSprint = lazy(() => import('./pages/ShapeSprint').then((m) => ({ default: m.ShapeSprint })));
const Flashcards = lazy(() => import('./pages/Flashcards').then((m) => ({ default: m.Flashcards })));
const FlashcardReview = lazy(() => import('./pages/FlashcardReview').then((m) => ({ default: m.FlashcardReview })));
const Projects = lazy(() => import('./pages/Projects').then((m) => ({ default: m.Projects })));
const ProjectPage = lazy(() => import('./pages/ProjectPage').then((m) => ({ default: m.ProjectPage })));
const ProjectStep = lazy(() => import('./pages/ProjectStep').then((m) => ({ default: m.ProjectStep })));
const ProjectFinish = lazy(() => import('./pages/ProjectFinish').then((m) => ({ default: m.ProjectFinish })));
const Exams = lazy(() => import('./pages/Exams').then((m) => ({ default: m.Exams })));
const ExamPage = lazy(() => import('./pages/ExamPage').then((m) => ({ default: m.ExamPage })));
const Profile = lazy(() => import('./pages/Profile').then((m) => ({ default: m.Profile })));
const Settings = lazy(() => import('./pages/Settings').then((m) => ({ default: m.Settings })));
const WhatsNew = lazy(() => import('./pages/WhatsNew').then((m) => ({ default: m.WhatsNew })));
const CodingRound = lazy(() => import('./pages/CodingRound').then((m) => ({ default: m.CodingRound })));
const InterviewLoop = lazy(() => import('./pages/InterviewLoop').then((m) => ({ default: m.InterviewLoop })));
const Path = lazy(() => import('./pages/Path').then((m) => ({ default: m.Path })));
const Library = lazy(() => import('./pages/Library').then((m) => ({ default: m.Library })));
const Glossary = lazy(() => import('./pages/Glossary').then((m) => ({ default: m.Glossary })));
// The search index pulls in the glossary, so the palette loads on first use (and is prefetched shortly after start-up).
const loadSearchPalette = () => import('./components/SearchPalette');
const SearchPalette = lazy(() => loadSearchPalette().then((m) => ({ default: m.SearchPalette })));
const Notes = lazy(() => import('./pages/Notes').then((m) => ({ default: m.Notes })));
const CheatSheet = lazy(() => import('./pages/CheatSheet').then((m) => ({ default: m.CheatSheet })));
const NotFound = lazy(() => import('./pages/NotFound').then((m) => ({ default: m.NotFound })));

function PageFallback() {
  return (
    <div className="grid h-[60vh] place-items-center text-muted">
      <LoaderCircle className="h-7 w-7 animate-spin" />
    </div>
  );
}

export function App() {
  useApplyTheme();
  const onboarded = useProgress((s) => s.profile.onboarded);
  const settings = useProgress((s) => s.settings);
  const lastSeenVersion = useProgress((s) => s.lastSeenVersion);
  const markVersionSeen = useProgress((s) => s.markVersionSeen);
  const searchOpen = useUI((s) => s.searchOpen);
  const navigate = useNavigate();
  // `navigate` is a new function after every page change; what runs once at start-up reads the current one here.
  const navigateRef = useRef(navigate);
  const location = useLocation();
  const mainRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    navigateRef.current = navigate;
  }, [navigate]);

  useEffect(() => {
    configureFx({ sound: settings.sound, motion: !settings.reduceMotion, confetti: settings.confetti });
    document.documentElement.classList.toggle('reduce-motion', settings.reduceMotion);
  }, [settings]);

  useEffect(() => {
    mainRef.current?.scrollTo({ top: 0 });
  }, [location.pathname]);

  // The mobile smoke tests wait for this line to confirm the app started.
  useEffect(() => {
    console.info('[aimlify] ready');
    if (import.meta.env.VITE_AIML_SELFTEST === '1') void import('./lib/selftest').then((m) => m.runSelfTest());
  }, []);

  useEffect(() => {
    const offNav = onNavigate((route) => navigateRef.current(route));
    const offCmd = onCommand((name) => {
      if (name === 'search') useUI.getState().setSearchOpen(true);
    });
    const offUpd = onUpdateStatus((s) => useUI.getState().setUpdate(s));
    // iOS/Android: hardware back closes the search or the what's-new card first; the apps also check GitHub for new releases.
    void initNativeShell(() => {
      if (useUI.getState().whatsNew) {
        useUI.getState().showWhatsNew(null);
        return true;
      }
      if (useUI.getState().searchOpen) {
        useUI.getState().setSearchOpen(false);
        return true;
      }
      return false;
    });
    const stopReminders = startReminders((route) => navigateRef.current(route));
    const updateTimer = setTimeout(() => {
      void checkForUpdatesQuietly().then((s) => s && useUI.getState().setUpdate(s));
    }, 5000);
    const searchTimer = setTimeout(() => void loadSearchPalette(), 3000);
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        useUI.getState().setSearchOpen(true);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      offNav();
      offCmd();
      offUpd();
      stopReminders();
      clearTimeout(updateTimer);
      clearTimeout(searchTimer);
      window.removeEventListener('keydown', onKey);
    };
  }, []);

  // After an update, show what's new once: a short card for feature releases, a quiet note for fixes.
  useEffect(() => {
    if (!onboarded) return;
    const step = whatsNewStep(lastSeenVersion, appInfo.version);
    if (step.kind === 'none') return;
    markVersionSeen(appInfo.version);
    if (appInfo.isScreenshot) return;
    if (step.kind === 'card') useUI.getState().showWhatsNew(step.release);
    else if (step.kind === 'toast') useUI.getState().pushToast({ kind: 'info', title: `Updated to ${appInfo.version}`, body: 'Fixes and improvements. See What’s new for details.' });
  }, [onboarded, lastSeenVersion, markVersionSeen]);

  // From here on there's progress to lose.
  useEffect(() => {
    if (isWebVersion && onboarded) void protectProgress().catch(() => undefined);
  }, [onboarded]);

  // Lets the screenshot tour show the card (window.__amShowWhatsNew()).
  useEffect(() => {
    if (appInfo.isScreenshot) window.__amShowWhatsNew = () => useUI.getState().showWhatsNew(RELEASES[RELEASES.length - 1]);
  }, []);

  if (!onboarded) {
    return (
      <>
        <Onboarding />
        <Toasts />
      </>
    );
  }

  return (
    <div className="flex h-full">
      <Sidebar />
      <div className="relative flex min-w-0 flex-1 flex-col">
        {isMac && <div className="drag absolute inset-x-0 top-0 z-20 h-7" />}
        <MobileHeader />
        <UpdateBanner />
        <main ref={mainRef} className={cn('min-h-0 flex-1 overflow-x-hidden overflow-y-auto overscroll-contain', isMac && 'pt-2')}>
          <div className="mx-auto w-full max-w-[1240px] px-4 pt-5 pb-10 sm:px-6 lg:px-8 lg:pt-8 lg:pb-16">
            <ErrorBoundary resetKey={location.pathname} fallback={(error) => <PageProblem error={error} />}>
              <Suspense fallback={<PageFallback />}>
                <Routes>
                  <Route path="/" element={<Home />} />
                  <Route path="/learn" element={<Learn />} />
                  <Route path="/learn/:trackId" element={<TrackPage />} />
                  <Route path="/path" element={<Path />} />
                  <Route path="/library" element={<Library />} />
                  <Route path="/glossary" element={<Glossary />} />
                  <Route path="/notes" element={<Notes />} />
                  <Route path="/cheatsheet/:moduleId" element={<CheatSheet />} />
                  <Route path="/lesson/:lessonId" element={<LessonPage />} />
                  <Route path="/practice" element={<Practice />} />
                  <Route path="/practice/:problemId" element={<ProblemPage />} />
                  <Route path="/labs" element={<Labs />} />
                  <Route path="/labs/:labId" element={<LabPage />} />
                  <Route path="/interview" element={<Interview />} />
                  <Route path="/interview/napkin-math" element={<NapkinMath />} />
                  <Route path="/interview/training-doctor" element={<TrainingDoctor />} />
                  <Route path="/interview/mock" element={<MockInterview />} />
                  <Route path="/interview/gauntlet" element={<Gauntlet />} />
                  <Route path="/interview/shapes" element={<ShapeSprint />} />
                  <Route path="/interview/coding-round" element={<CodingRound />} />
                  <Route path="/interview/loop" element={<InterviewLoop />} />
                  <Route path="/exams" element={<Exams />} />
                  <Route path="/exams/:trackId" element={<ExamPage />} />
                  <Route path="/projects" element={<Projects />} />
                  <Route path="/projects/:projectId" element={<ProjectPage />} />
                  <Route path="/projects/:projectId/step/:stepId" element={<ProjectStep />} />
                  <Route path="/projects/:projectId/finish" element={<ProjectFinish />} />
                  <Route path="/flashcards" element={<Flashcards />} />
                  <Route path="/flashcards/review" element={<FlashcardReview />} />
                  <Route path="/profile" element={<Profile />} />
                  <Route path="/settings" element={<Settings />} />
                  <Route path="/whats-new" element={<WhatsNew />} />
                  <Route path="*" element={<NotFound />} />
                </Routes>
              </Suspense>
            </ErrorBoundary>
          </div>
        </main>
        <BottomNav />
      </div>
      <Toasts />
      <LevelUpModal />
      {searchOpen && (
        <ErrorBoundary fallback={() => null}>
          <Suspense fallback={null}>
            <SearchPalette />
          </Suspense>
        </ErrorBoundary>
      )}
      <WhatsNewHost />
    </div>
  );
}

function WhatsNewHost() {
  const release = useUI((s) => s.whatsNew);
  const close = useUI((s) => s.showWhatsNew);
  return release ? <WhatsNewCard release={release} onClose={() => close(null)} /> : null;
}
