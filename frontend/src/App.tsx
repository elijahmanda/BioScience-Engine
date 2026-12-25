import { CheckCircle2, Moon, Sun, X, XCircle } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { active, DEMO, get } from "./api";
import { AppProvider, Bar, Loading, Problem, useJobs, useLoad, useRoute } from "./parts/ui";
import { Home } from "./screens/Home";
import type { Info, Job } from "./types";

const Setup = lazy(() => import("./screens/Setup"));
const Batch = lazy(() => import("./screens/Batch"));
const Compare = lazy(() => import("./screens/Compare"));
const Project = lazy(() => import("./screens/Project"));

interface Toast { id: number; text: string; kind: "bad" | "good" }

export function App() {
  const { parts, query } = useRoute();
  const { value: info, error, reload } = useLoad(() => get<Info>("info"), "info");
  const [newer, setNewer] = useState<Info | null>(null);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const next = useRef(0);
  const say = useCallback((text: string, kind: Toast["kind"] = "bad") => {
    const id = next.current++;
    setToasts((list) => [...list.filter((t) => t.text !== text), { id, text, kind }].slice(-3));
    setTimeout(() => setToasts((list) => list.filter((t) => t.id !== id)), kind === "bad" ? 9000 : 5000);
  }, []);
  const { jobs, track, cancel } = useJobs(say);
  const now = newer ?? info;
  const context = useMemo(() => now && {
    info: now, jobs, track, cancel, say,
    refreshInfo: async () => setNewer(await get<Info>("info")),
  }, [now, jobs, track, cancel, say]);

  const page = parts[0] ?? "projects";
  const screen = !context ? null
    : page === "new" ? <Setup key={query.toString()} query={query} />
    : page === "batch" ? <Batch />
    : page === "compare" ? <Compare />
    : page === "project" && parts[1] ? <Project key={parts[1]} id={parts[1]} tab={parts[2] ?? "explore"} query={query} />
    : <Home />;
  const link = (to: string, text: string) => <a href={`#/${to}`} aria-current={page === to ? "page" : undefined}>{text}</a>;
  return (
    <>
      <header className="top">
        <a href="#/projects" className="brand"><img src="./icon.svg" alt="" />BioScience Engine</a>
        <nav aria-label="Main">{link("projects", "Projects")}{!DEMO && link("new", "New analysis")}{!DEMO && link("batch", "Batch")}{link("compare", "Compare")}</nav>
        <Activity jobs={jobs} cancel={cancel} />
        <Theme />
      </header>
      {DEMO && <p className="demo">Online demo on synthetic movies, view only. Install the app to analyse and correct your own data on your own computer.</p>}
      <main>
        {error && <div className="page"><Problem retry={reload}>{error}</Problem></div>}
        {context ? <AppProvider value={context}><Suspense fallback={<Loading />}>{screen}</Suspense></AppProvider> : !error && <Loading />}
      </main>
      <div className="toasts" role="status">
        {toasts.map((t) => (
          <div key={t.id} className={t.kind}>{t.kind === "bad" ? <XCircle /> : <CheckCircle2 />}<span>{t.text}</span>
            <button type="button" className="icon" aria-label="Dismiss" onClick={() => setToasts((l) => l.filter((x) => x.id !== t.id))}><X /></button></div>
        ))}
      </div>
    </>
  );
}

function Activity({ jobs, cancel }: { jobs: Job[]; cancel(id: string): void }) {
  const ref = useRef<HTMLDetailsElement>(null);
  if (!jobs.length) return null;
  const busy = jobs.filter(active), running = busy.find((j) => j.state === "running") ?? busy[0];
  return (
    <details className="menu activity" ref={ref}>
      <summary>{running ? <><Bar share={running.share} label="Progress" />{busy.length > 1 ? `${busy.length} jobs` : `${Math.round(running.share * 100)}%`}</> : "Activity"}</summary>
      <div>
        <ul>
          {jobs.slice(0, 12).map((j) => (
            <li key={j.id} data-state={j.state}>
              <b>{j.title}</b>
              {active(j) ? <><Bar share={j.share} label={j.title} /><span>{j.stage}, {Math.round(j.share * 100)}%</span><button type="button" onClick={() => cancel(j.id)}>Cancel</button></>
                : j.state === "done" ? <span>Done in {j.seconds} s {j.result.project && <a href={`#/project/${encodeURIComponent(j.result.project)}`} onClick={() => { ref.current!.open = false; }}>Open</a>}</span>
                : j.state === "failed" ? <span className="bad">{j.error}</span> : <span>Cancelled</span>}
            </li>
          ))}
        </ul>
      </div>
    </details>
  );
}

function Theme() {
  const [theme, set] = useState(() => localStorage.getItem("theme") ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  const other = theme === "dark" ? "light" : "dark";
  return <button type="button" className="icon" aria-label={`Use the ${other} theme`} title={`Use the ${other} theme`}
    onClick={() => { localStorage.setItem("theme", other); set(other); }}>{theme === "dark" ? <Sun /> : <Moon />}</button>;
}
