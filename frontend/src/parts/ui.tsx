import { AlertTriangle, ChevronDown, Info as InfoIcon, X } from "lucide-react";
import { createContext, type ReactNode, useCallback, useContext, useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { active, call, DEMO, get } from "../api";
import type { Info, Job } from "../types";

// App-wide state

interface AppContext {
  info: Info; refreshInfo(): Promise<void>;
  jobs: Job[]; track(job: Job, whenDone?: (job: Job) => void): void; cancel(id: string): void;
  say(message: string, kind?: "bad" | "good"): void;
}
const Context = createContext<AppContext | null>(null);
export const useApp = () => useContext(Context)!;
export const AppProvider = Context.Provider;

export function useJobs(onError: (m: string) => void) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const waiting = useRef(new Map<string, (job: Job) => void>());
  const [watching, setWatching] = useState(!DEMO);
  useEffect(() => {
    if (!watching) return;
    let live = true, timer = 0, misses = 0;
    const look = async () => {
      try {
        const list = await get<Job[]>("jobs");
        if (!live) return;
        misses = 0;
        setJobs(list);
        for (const job of list) {
          const then = waiting.current.get(job.id);
          if (then && !active(job)) { waiting.current.delete(job.id); then(job); }
        }
        if (!list.some(active)) return setWatching(false);
      } catch (e) {
        if (++misses === 3) { onError((e as Error).message); setWatching(false); return; }
      }
      if (live) timer = window.setTimeout(look, 500);
    };
    look();
    return () => { live = false; clearTimeout(timer); };
  }, [watching, onError]);
  const track = useCallback((job: Job, whenDone?: (job: Job) => void) => {
    if (whenDone) waiting.current.set(job.id, whenDone);
    setJobs((list) => [job, ...list.filter((j) => j.id !== job.id)]);
    setWatching(true);
  }, []);
  const cancel = useCallback((id: string) => { call("DELETE", `jobs/${id}`).catch((e) => onError(e.message)); }, [onError]);
  return { jobs, track, cancel };
}

/** Loads something and says when it is there. */
export function useLoad<T>(load: () => Promise<T>, key: string) {
  const [state, set] = useState<{ value?: T; error?: string; key?: string }>({});
  const [round, again] = useState(0);
  const latest = useRef(load);
  latest.current = load;
  useEffect(() => {
    let live = true;
    latest.current().then(
      (value) => { if (live) set({ value, key }); },
      (e: Error) => { if (live) set({ error: e.message, key }); },
    );
    return () => { live = false; };
  }, [key, round]);
  const fresh = state.key === key ? state : {};
  return { value: fresh.value, error: fresh.error, reload: () => again((n) => n + 1) };
}

export function go(path: string) { location.hash = path; }
export function useRoute(): { parts: string[]; query: URLSearchParams } {
  const [hash, set] = useState(location.hash);
  useEffect(() => {
    const on = () => set(location.hash);
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);
  const [path, query] = hash.replace(/^#\/?/, "").split("?");
  return { parts: path.split("/").filter(Boolean).map(decodeURIComponent), query: new URLSearchParams(query) };
}

export function useKeys(handler: (e: KeyboardEvent) => void) {
  const latest = useRef(handler);
  latest.current = handler;
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      const typing = el.closest("input:not([type=range]):not([type=checkbox]):not([type=radio]), select, textarea, dialog");
      if (!typing) latest.current(e);
    };
    addEventListener("keydown", on);
    return () => removeEventListener("keydown", on);
  }, []);
}

// Pieces

export function Problem({ children, retry }: { children: ReactNode; retry?: () => void }) {
  return (
    <div className="problem" role="alert">
      <AlertTriangle /><div>{children}</div>
      {retry && <button type="button" onClick={retry}>Try again</button>}
    </div>
  );
}

export const Note = ({ children }: { children: ReactNode }) => <p className="note"><InfoIcon /><span>{children}</span></p>;
export const Loading = ({ what = "Loading" }: { what?: string }) => <p className="loading" role="status">{what}…</p>;

export function Bar({ share, label }: { share: number; label: string }) {
  return <progress max={1} value={share} aria-label={label} />;
}

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: (id: string) => ReactNode }) {
  const id = useId();
  return <div className="field"><label htmlFor={id}>{label}</label>{children(id)}{hint && <small>{hint}</small>}</div>;
}

export function Slider(p: {
  label: string; value: number; min: number; max: number; step?: number; show?: string;
  onChange(v: number): void; hint?: string; ends?: [string, string];
}) {
  return (
    <Field label={p.label} hint={p.hint}>
      {(id) => (
        <>
          <output>{p.show ?? p.value}</output>
          <input id={id} type="range" min={p.min} max={p.max} step={p.step ?? 1} value={p.value}
            onChange={(e) => p.onChange(Number(e.target.value))} />
          {p.ends && <span className="ends"><span>{p.ends[0]}</span><span>{p.ends[1]}</span></span>}
        </>
      )}
    </Field>
  );
}

/** A number that may be left empty, committed when it makes sense. */
export function NumberBox(p: {
  id?: string; value: number | null; onChange(v: number | null): void; placeholder?: string;
  unit?: string; step?: number; label?: string;
}) {
  const [text, setText] = useState(p.value === null ? "" : String(p.value));
  const mine = useRef(p.value);
  if (mine.current !== p.value) { // changed from outside
    mine.current = p.value;
    setText(p.value === null ? "" : String(p.value));
  }
  const bad = text.trim() !== "" && !Number.isFinite(Number(text.replace(",", ".")));
  return (
    <span className="number" data-bad={bad || undefined}>
      <input id={p.id} aria-label={p.label} inputMode="decimal" value={text} placeholder={p.placeholder} aria-invalid={bad}
        onChange={(e) => {
          setText(e.target.value);
          const raw = e.target.value.trim().replace(",", "."), v = raw === "" ? null : Number(raw);
          if (v === null || Number.isFinite(v)) { mine.current = v; p.onChange(v); }
        }} />
      {p.unit && <span>{p.unit}</span>}
    </span>
  );
}

export function Segmented<T extends string>(p: { label: string; value: T; options: [T, string][]; onChange(v: T): void }) {
  const name = useId();
  return (
    <div className="segmented" role="radiogroup" aria-label={p.label}>
      {p.options.map(([v, text]) => (
        <label key={v}><input type="radio" name={name} checked={p.value === v} onChange={() => p.onChange(v)} /><span>{text}</span></label>
      ))}
    </div>
  );
}

export function Check({ label, checked, onChange }: { label: ReactNode; checked: boolean; onChange(v: boolean): void }) {
  return <label className="check"><input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} /><span>{label}</span></label>;
}

export function Dialog({ title, onClose, children, wide }: { title: string; onClose(): void; children: ReactNode; wide?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => { ref.current?.showModal(); }, []);
  return createPortal(
    <dialog ref={ref} className={wide ? "wide" : ""} aria-label={title} onClose={onClose}
      onClick={(e) => { if (e.target === ref.current) ref.current?.close(); }}>
      <div className="dialog">
        <header><h2>{title}</h2><button type="button" className="icon" aria-label="Close" onClick={() => ref.current?.close()}><X /></button></header>
        {children}
      </div>
    </dialog>, document.body);
}

export function Menu({ label, children }: { label: ReactNode; children: ReactNode }) {
  const ref = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const away = (e: Event) => { if (ref.current?.open && !ref.current.contains(e.target as Node)) ref.current.open = false; };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape" && ref.current) ref.current.open = false; };
    addEventListener("pointerdown", away); addEventListener("keydown", esc);
    return () => { removeEventListener("pointerdown", away); removeEventListener("keydown", esc); };
  }, []);
  return <details className="menu" ref={ref}><summary>{label}<ChevronDown /></summary><div>{children}</div></details>;
}

export const count = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;
export function num(v: unknown, digits = 3): string {
  if (typeof v !== "number") return v === null || v === undefined ? "–" : String(v);
  if (Number.isInteger(v)) return v.toLocaleString();
  return Number(v.toPrecision(digits)).toLocaleString(undefined, { maximumSignificantDigits: digits });
}
export function clock(seconds: number): string {
  const s = Math.round(seconds), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h} h ${String(m).padStart(2, "0")} min` : m ? `${m} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}
/** Column name to words: mean_net_c1 → Mean net c1. */
export const words = (s: string) => {
  const t = s.replace(/_c(\d+)$/, " (channel $1)").replace(/_/g, " ");
  return t.charAt(0).toUpperCase() + t.slice(1);
};
export const ago = (iso: string) => {
  const s = (Date.now() - Date.parse(iso)) / 1000;
  return s < 90 ? "just now" : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago`
    : new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
};
