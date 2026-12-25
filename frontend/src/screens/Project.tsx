import { Redo2, Undo2 } from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { call, DEMO, DEMO_REASON, FrameCache, get, getFrame } from "../api";
import { Loading, Problem, useApp, useLoad } from "../parts/ui";
import type { Change, ProjectData, ProjectState } from "../types";
import { Paths } from "../viewer/geometry";
import { Details } from "./Details";
import { Lineage } from "./Lineage";
import { Results } from "./Results";
import { Stage } from "./Stage";

const TABS = { explore: "Explore", label: "Correct", lineage: "Lineage", results: "Results", details: "Details and export" };

export default function Project({ id, tab, query }: { id: string; tab: string; query: URLSearchParams }) {
  const { value, error, reload } = useLoad(() => get<ProjectData>(`projects/${encodeURIComponent(id)}`), id);
  if (error) return <div className="page"><Problem retry={reload}>{error}</Problem><a className="button" href="#/projects">All projects</a></div>;
  if (!value) return <Loading what="Opening the project" />;
  return <Opened id={id} tab={tab} query={query} first={value} />;
}

export interface Edits {
  run(op: string, args: Record<string, unknown>): Promise<Change | null>;
  undo(): Promise<Change | null>; redo(): Promise<Change | null>;
  busy: boolean;
}

function Opened({ id, tab, query, first }: { id: string; tab: string; query: URLSearchParams; first: ProjectData }) {
  const { say } = useApp();
  const [data, setData] = useState(first);
  const [paths, setPaths] = useState(() => new Paths(first.geometry));
  const [version, setVersion] = useState(0);
  const [busy, setBusy] = useState(false);
  const [t, setT] = useState(() => Math.min(first.card.frames - 1, Math.max(0, Number(query.get("t")) || 0)));
  const [selected, setSelected] = useState<ReadonlySet<number>>(() => new Set(Number(query.get("cell")) ? [Number(query.get("cell"))] : []));
  const base = `projects/${encodeURIComponent(id)}`, { frames, width, height } = data.card;
  const keep = Math.max(12, Math.round(2.5e8 / (width * height * 2)));
  const images = useMemo(() => new FrameCache(keep), [keep]), labels = useMemo(() => new FrameCache(keep), [keep]);

  const ahead = useCallback((f: number, load: (f: number) => unknown) => { if (f + 1 < frames) load(f + 1); }, [frames]);
  const loadImage = useCallback((f: number, c: number) => {
    const one = (k: number) => images.get(`${k} ${c}`, () => getFrame(`${base}/image/${k}/${c}`));
    const now = one(f);
    now.then(() => ahead(f, (k) => one(k).catch(() => {})), () => {});
    return now;
  }, [images, base, ahead]);
  // `version` is part of the identity on purpose: a new function makes the viewer load again.
  const loadLabels = useMemo(() => {
    void version;
    return (f: number) => {
      const one = (k: number) => labels.get(String(k), () => getFrame(`${base}/labels/${k}`));
      const now = one(f);
      now.then(() => ahead(f, (k) => one(k).catch(() => {})), () => {});
      return now;
    };
  }, [labels, base, version, ahead]);

  const running = useRef(false);
  const send = useCallback(async (path: string, body?: unknown): Promise<Change | null> => {
    if (running.current) return null; // one edit at a time, in order
    running.current = true;
    setBusy(true);
    try {
      const change = await call<Change>("POST", `${base}/${path}`, body);
      change.frames.forEach((f) => labels.drop(String(f)));
      setData((d) => ({ ...d, ...(change as ProjectState), geometry: d.geometry }));
      setPaths((p) => p.replaced(change.frames, change.geometry));
      setSelected((s) => new Set([...s].filter((i) => change.tracks.some((k) => k.id === i))));
      setVersion((v) => v + 1);
      return change;
    } catch (e) {
      say((e as Error).message);
      return null;
    } finally {
      running.current = false;
      setBusy(false);
    }
  }, [base, labels, say]);
  const edits: Edits = useMemo(() => ({
    run: (op, args) => send("edit", { op, args }), undo: () => send("undo"), redo: () => send("redo"), busy,
  }), [send, busy]);

  const here = `#/project/${encodeURIComponent(id)}`;
  const show = (cell: number, frame?: number) => {
    setSelected(new Set([cell]));
    const track = data.tracks.find((k) => k.id === cell);
    if (track) setT(frame ?? Math.min(track.end, Math.max(track.start, t)));
    if (tab !== "label") location.hash = here;
  };
  const shared = { data, paths, t, setT, selected, setSelected, edits, show };
  return (
    <>
      <div className="projectbar">
        <h1>{data.card.name}{data.card.condition && <span className="tag">{data.card.condition}</span>}</h1>
        <nav aria-label="Project">
          {Object.entries(TABS).map(([key, text]) => <a key={key} href={key === "explore" ? here : `${here}/${key}`} aria-current={tab === key ? "page" : undefined}>{text}</a>)}
        </nav>
        <div className="row">
          <button type="button" className="icon" disabled={!data.can_undo || busy || DEMO} title={DEMO ? DEMO_REASON : "Undo (Ctrl+Z)"} aria-label="Undo" onClick={edits.undo}><Undo2 /></button>
          <button type="button" className="icon" disabled={!data.can_redo || busy || DEMO} title={DEMO ? DEMO_REASON : "Redo (Ctrl+Shift+Z)"} aria-label="Redo" onClick={edits.redo}><Redo2 /></button>
        </div>
      </div>
      {data.missing && <Problem>{data.missing}. Tracks and past results are still here, but the images cannot be shown.</Problem>}
      {tab === "lineage" ? <Lineage {...shared} />
        : tab === "results" ? <Results id={id} {...shared} />
        : tab === "details" ? <Details id={id} data={data} onChange={(d) => { setData(d); setPaths(new Paths(d.geometry)); images.clear(); setVersion((v) => v + 1); }} />
        : <Stage key={tab === "label" ? "label" : "explore"} id={id} correcting={tab === "label"} loadImage={loadImage} loadLabels={loadLabels} {...shared} />}
    </>
  );
}
