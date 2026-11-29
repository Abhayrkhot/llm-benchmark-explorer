import { Component, lazy, Suspense, useState, type ErrorInfo, type ReactNode } from "react";
import { DataProvider, useDatasetState } from "./data/context";
import { compact } from "./fmt";
import { Link, useLocation } from "./router";
import { applyTheme, savedTheme, type ThemeName } from "./theme";

// Views (and Plotly with them) load in parallel with the dataset instead of before first paint.
const OverviewView = lazy(() =>
  import("./views/Overview").then((m) => ({ default: m.OverviewView })),
);
const ServingView = lazy(() => import("./views/Serving").then((m) => ({ default: m.ServingView })));
const ExploreView = lazy(() => import("./views/Explore").then((m) => ({ default: m.ExploreView })));
const TrainingView = lazy(() =>
  import("./views/Training").then((m) => ({ default: m.TrainingView })),
);
const RunsView = lazy(() => import("./views/Runs").then((m) => ({ default: m.RunsView })));

const ROUTES: { path: string; label: string; view: () => ReactNode }[] = [
  { path: "", label: "Overview", view: () => <OverviewView /> },
  { path: "serving", label: "Serving", view: () => <ServingView /> },
  { path: "explore", label: "Explore", view: () => <ExploreView /> },
  { path: "training", label: "Training", view: () => <TrainingView /> },
  { path: "runs", label: "Runs", view: () => <RunsView /> },
];

export function App() {
  return (
    <DataProvider>
      <Shell />
    </DataProvider>
  );
}

function Shell() {
  const { dataset, error } = useDatasetState();
  const { path } = useLocation();
  const [theme, setTheme] = useState<ThemeName>(savedTheme());
  const route = ROUTES.find((r) => r.path === path.split("/")[0]);
  const cycle = () => {
    const next: ThemeName = theme === "system" ? "dark" : theme === "dark" ? "light" : "system";
    applyTheme(next);
    setTheme(next);
  };
  return (
    <div className="app">
      <header className="topbar">
        <Link to="" className="brand">
          LLM Benchmark Explorer
        </Link>
        <nav className="nav" aria-label="Views">
          {ROUTES.map((r) => (
            <Link
              key={r.path}
              to={r.path}
              aria-current={route?.path === r.path ? "page" : undefined}
            >
              {r.label}
            </Link>
          ))}
        </nav>
        <span className="spacer" />
        {dataset && (
          <span className="badge">
            {compact(dataset.manifest.counts.requests_rows ?? 0)} requests ·{" "}
            {dataset.manifest.counts.runs} runs
          </span>
        )}
        <button className="iconbtn" onClick={cycle} aria-label="Theme">
          Theme: {theme}
        </button>
        <a
          className="iconbtn"
          style={{ display: "inline-flex", alignItems: "center" }}
          href="https://github.com/Abhayrkhot/llm-benchmark-explorer"
          target="_blank"
          rel="noreferrer"
        >
          GitHub
        </a>
      </header>
      {error ? (
        <main>
          <p className="error">Could not load the dataset: {error.message}</p>
        </main>
      ) : !dataset ? (
        <main>
          <p className="sub">Loading dataset…</p>
        </main>
      ) : route ? (
        <ErrorBoundary key={path}>
          <Suspense
            fallback={
              <main>
                <p className="sub">Loading view…</p>
              </main>
            }
          >
            {route.view()}
          </Suspense>
        </ErrorBoundary>
      ) : (
        <main>
          <h1>Not found</h1>
          <p>
            <Link to="">Back to the overview</Link>
          </p>
        </main>
      )}
    </div>
  );
}

class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(error, info.componentStack);
  }
  render() {
    if (this.state.error)
      return (
        <main>
          <h1>This view failed</h1>
          <p className="error">{this.state.error.message}</p>
          <p className="sub">Other views still work; reloading the page may help.</p>
        </main>
      );
    return this.props.children;
  }
}
