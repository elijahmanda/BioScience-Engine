import { Check as Tick, Download, FolderOpen, Upload } from "lucide-react";
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { call, type Frame, FrameCache, get, getFrame, preview, upload } from "../api";
import { change, ConfigForm, read } from "../parts/ConfigForm";
import { Channels } from "../parts/LayerControls";
import { PathPicker } from "../parts/PathPicker";
import { Timeline } from "../parts/Timeline";
import { Bar, Check, count, Field, go, Loading, Note, NumberBox, Problem, Segmented, Slider, useApp, useKeys, useLoad } from "../parts/ui";
import type { Job, MovieInfo, ProjectData, Settings } from "../types";
import { byId, initialViews, Viewer } from "../viewer/Viewer";
import { Samples } from "./Home";

export default function Setup({ query }: { query: URLSearchParams }) {
  const path = query.get("path");
  return path ? <Prepare path={path} query={query} /> : <Choose />;
}

function Choose() {
  const { say } = useApp();
  const [browsing, setBrowsing] = useState(false), [share, setShare] = useState<number | null>(null), [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null), here = useRef(true);
  useEffect(() => { here.current = true; return () => { here.current = false; }; }, []);
  const open = (path: string) => go(`/new?${new URLSearchParams({ path })}`);
  const send = async (files: File[]) => {
    if (!files.length) return;
    setShare(0);
    try { const path = await upload(files, setShare); if (here.current) open(path); } catch (e) { say((e as Error).message); }
    setShare(null);
  };
  return (
    <div className="page">
      <div className="heading"><h1>New analysis</h1></div>
      <div className="drop" data-over={over || undefined}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); send([...e.dataTransfer.files]); }}>
        {share === null ? (
          <>
            <h2>Drop a movie here</h2>
            <p>TIFF or OME-TIFF, or one image per frame. 8-bit, 16-bit and float, several channels, z-stacks.</p>
            <div className="row">
              <button type="button" className="primary" onClick={() => setBrowsing(true)}><FolderOpen />Open from this computer</button>
              <button type="button" onClick={() => input.current?.click()}><Upload />Choose files</button>
            </div>
            <input ref={input} type="file" multiple hidden accept=".tif,.tiff,.png,.jpg,.jpeg" onChange={(e) => send([...e.target.files!])} />
            <p className="muted">Opening reads the file in place. Dropping or choosing copies it into your workspace, still on this computer.</p>
          </>
        ) : <><h2>Copying into your workspace</h2><Bar share={share} label="Copying" /></>}
      </div>
      <Samples />
      {browsing && <PathPicker mode="movie" onPick={open} onClose={() => setBrowsing(false)} />}
    </div>
  );
}

function Prepare({ path, query }: { path: string; query: URLSearchParams }) {
  const { info } = useApp();
  const [axes, setAxes] = useState(query.get("axes") ?? ""), [z, setZ] = useState("max");
  const from = query.get("from");
  const movie = useLoad(() => get<MovieInfo>("movie", { path, axes: axes || null, z }), `${axes} ${z}`);
  const old = useLoad<ProjectData | null>(async () => (from ? get<ProjectData>(`projects/${encodeURIComponent(from)}`) : null), "from");
  const [last, setLast] = useState<MovieInfo>();
  useEffect(() => { if (movie.value) setLast(movie.value); }, [movie.value]);
  const shown = movie.value ?? last;
  if (movie.error || old.error) {
    return (
      <div className="page"><Problem>{movie.error ?? old.error}</Problem>
        {movie.error && <Axes value={axes} onChange={setAxes} />}
        <p><a className="button" href="#/new">Choose another movie</a></p></div>
    );
  }
  if (!shown || old.value === undefined) return <Loading what="Opening the movie" />;
  const start = old.value?.config ?? info.presets.find((p) => p.id === (query.get("preset") ?? "nuclei"))!.config;
  return <Workbench key={`${shown.frames} ${shown.channels.length}`} {...{ path, axes, setAxes, z, setZ, query }} movie={shown} start={start} />;
}

const Axes = ({ value, onChange }: { value: string; onChange(v: string): void }) => (
  <Field label="Axis order of the file" hint="Only if the frames, channels or slices above look mixed up. T time, C channel, Z slice, Y and X.">
    {(id) => <select id={id} value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="">As the file says</option>
      {["TYX", "ZYX", "CYX", "TCYX", "CTYX", "TZYX", "ZTYX", "TCZYX", "TZCYX", "YXC"].map((a) => <option key={a}>{a}</option>)}
    </select>}
  </Field>
);

function Workbench(p: {
  path: string; movie: MovieInfo; start: Settings; query: URLSearchParams;
  axes: string; setAxes(v: string): void; z: string; setZ(v: string): void;
}) {
  const { info, track, say, refreshInfo } = useApp();
  const { movie, path, query, axes } = p;
  const [mode, setModeState] = useState<"guided" | "expert">(() => (localStorage.getItem("mode") === "expert" ? "expert" : "guided"));
  const setMode = (m: "guided" | "expert") => { localStorage.setItem("mode", m); setModeState(m); };
  const [t, setT] = useState(0), [step, setStep] = useState(0);
  const [preset, setPreset] = useState(query.get("from") ? "" : query.get("preset") ?? "nuclei");
  const hint = (name: string) => { const v = Number(query.get(name)); return v > 0 ? v : null; };
  const [config, setConfig] = useState<Settings>(() => ({
    ...p.start,
    pixel_size_um: p.start.pixel_size_um ?? movie.pixel_size_um ?? hint("px"),
    frame_interval_s: p.start.frame_interval_s ?? movie.frame_interval_s ?? hint("dt"),
  }));
  const [name, setName] = useState(query.get("name") ?? movie.name), [condition, setCondition] = useState("");
  const [views, setViews] = useState(() => initialViews(movie.channels));
  const [outline, setOutline] = useState(true), [error, setError] = useState(""), [starting, setStarting] = useState(false);
  const cache = useMemo(() => new FrameCache(Math.max(12, Math.round(3e8 / (movie.width * movie.height * 2)))), [movie]);
  const loadImage = useCallback((f: number, c: number) =>
    cache.get(`${f} ${c}`, () => getFrame("movie/image", { path, t: f, c, axes: axes || null, z: p.z })), [cache, path, axes, p.z]);

  // Live preview of the outlines in the frame on screen
  const [found, setFound] = useState<{ t: number; frame: Frame; cells: number; area: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const method = info.methods.find((m) => m.name === read(config, "segmentation", "method"));
  const seg = JSON.stringify([config.segmentation, config.preprocess]);
  const wantsModel = read(config, "segmentation", "method") === "stardist" || (read(config, "segmentation", "method") === "cells" && read(config, "segmentation", "seeds") === "stardist");
  const needsModel = wantsModel && !info.methods.find((m) => m.name === "stardist")?.ready;
  useEffect(() => {
    if (needsModel) { setFound(null); setError(""); return; }
    const stop = new AbortController();
    const timer = setTimeout(async () => {
      setBusy(true);
      try {
        const r = await preview({ path, axes: axes || null, frame: t, config }, stop.signal);
        setFound({ t, ...r }); setError("");
      } catch (e) {
        if ((e as Error).name === "AbortError") return;
        setFound(null); setError((e as Error).message);
      }
      setBusy(false);
    }, 250);
    return () => { clearTimeout(timer); stop.abort(); };
    // eslint-disable-next-line -- calibration does not change outlines
  }, [seg, t, path, axes, needsModel]);
  const loadLabels = useCallback(async (f: number) => found?.t === f ? found.frame
    : { w: movie.width, h: movie.height, data: new Uint8Array(movie.width * movie.height) }, [found, movie]);
  const colors = useMemo(() => byId(found ? new Set(found.frame.data as Uint16Array) : []), [found]);

  useKeys((e) => {
    if (e.key === "ArrowRight") setT((v) => Math.min(movie.frames - 1, v + 1));
    else if (e.key === "ArrowLeft") setT((v) => Math.max(0, v - 1));
    else if (e.key === "h") setOutline((v) => !v);
  });

  const set = (section: string, values: Settings) => setConfig(change(config, section, values));
  const choosePreset = (id: string) => {
    const chosen = info.presets.find((x) => x.id === id)!.config;
    setPreset(id);
    setConfig({ ...chosen, pixel_size_um: config.pixel_size_um, frame_interval_s: config.frame_interval_s,
      segmentation: { ...(chosen.segmentation as Settings), channel: read(config, "segmentation", "channel") } });
  };
  const start = async () => {
    setStarting(true);
    try {
      const job = await call<Job>("POST", "analyze", { path, axes: axes || null, name, condition, config });
      track(job, (j) => {
        if (j.state === "failed") say(`${j.title}: ${j.error}`);
        if (j.state === "done") {
          if (location.hash.startsWith("#/new")) go(`/project/${encodeURIComponent(j.result.project!)}`);
          else say(`${j.title} is ready`, "good");
        }
        setStarting(false);
      });
    } catch (e) { say((e as Error).message); setStarting(false); }
  };
  const { jobs } = useApp();
  const mine = starting ? jobs.find((j) => j.kind === "analysis" && j.title === (name.trim() || movie.name)) : undefined;

  const status = error ? <Problem>{error}</Problem> : needsModel ? <GetModel done={refreshInfo} />
    : <p className="found" role="status">{found ? <><b>{count(found.cells, "cell")}</b> in frame {found.t}{found.cells ? `, typical area ${found.area.toLocaleString()} px²` : ""}</> : "Looking for cells"}{busy && <span className="muted"> updating</span>}</p>;

  const calibration = (
    <>
      <p className="muted">{movie.width} × {movie.height} px, {count(movie.frames, "frame")}, {count(movie.channels.length, "channel")}{movie.z > 1 ? `, ${movie.z} slices` : ""}, {movie.dtype}</p>
      <Field label="Pixel size" hint={movie.pixel_size_um ? "Read from the file." : "Not in the file. Without it, results are in pixels."}>
        {(id) => <NumberBox id={id} unit="µm" placeholder="Not set" value={config.pixel_size_um as number | null} onChange={(v) => setConfig({ ...config, pixel_size_um: v })} />}
      </Field>
      <Field label="Time between frames" hint={movie.frame_interval_s ? "Read from the file." : "Not in the file. Without it, results are per frame."}>
        {(id) => <NumberBox id={id} unit="s" placeholder="Not set" value={config.frame_interval_s as number | null} onChange={(v) => setConfig({ ...config, frame_interval_s: v })} />}
      </Field>
      {movie.z > 1 && (
        <Field label="Z-stack" hint="Cells are found in 2D, in an image made from the stack.">
          {(id) => <select id={id} value={String(read(config, "preprocess", "projection"))} onChange={(e) => {
            const how = e.target.value;
            set("preprocess", { projection: how, z_slice: how === "slice" ? Math.floor(movie.z / 2) : 0 });
            p.setZ(how === "slice" ? String(Math.floor(movie.z / 2)) : how);
          }}><option value="max">Brightest value (maximum)</option><option value="mean">Average</option><option value="slice">Middle slice</option></select>}
        </Field>
      )}
      <Axes value={axes} onChange={p.setAxes} />
    </>
  );
  const naming = (
    <>
      <Field label="Name">{(id) => <input id={id} value={name} maxLength={120} onChange={(e) => setName(e.target.value)} />}</Field>
      <Field label="Condition" hint="Optional. Used to compare groups of movies, for example “control”.">{(id) => <input id={id} value={condition} maxLength={120} onChange={(e) => setCondition(e.target.value)} />}</Field>
    </>
  );
  const channelPick = movie.channels.length > 1 && (
    <Field label="Channel with the cells to find">
      {(id) => <select id={id} value={String(read(config, "segmentation", "channel"))} onChange={(e) => set("segmentation", { channel: Number(e.target.value) })}>
        {movie.channels.map((c, i) => <option key={i} value={i}>{c.name}</option>)}</select>}
    </Field>
  );
  const diameter = read(config, "segmentation", "diameter_px") as number | null;
  const steps: [string, ReactNode][] = [
    ["Scale and time", calibration],
    ["What is in the picture?", <>
      {channelPick}
      <div className="choices" role="radiogroup" aria-label="Kind of image">
        {info.presets.map((x) => (
          <label key={x.id}><input type="radio" name="preset" checked={preset === x.id} onChange={() => choosePreset(x.id)} />
            <span><b>{x.title}</b><small>{x.description}</small></span></label>
        ))}
      </div>
    </>],
    ["Check the outlines", <>
      {status}
      <p className="muted">Move through the movie and look at a few frames. Early and late ones can differ.</p>
      <Slider label="Sensitivity" value={Number(read(config, "segmentation", "sensitivity"))} min={0} max={1} step={0.05} show=""
        ends={["Fewer, surer cells", "Dimmer cells too"]} onChange={(v) => set("segmentation", { sensitivity: v })} />
      <Slider label="Splitting" value={Number(read(config, "segmentation", "split"))} min={0} max={1} step={0.05} show=""
        ends={["Keep together", "Split touching cells"]} onChange={(v) => set("segmentation", { split: v })} />
      <Check label="Set the nucleus size myself" checked={diameter !== null} onChange={(on) => set("segmentation", { diameter_px: on ? Math.round(Math.sqrt(((found?.area || 400) * 4) / Math.PI)) : null })} />
      {diameter !== null && <Slider label="Nucleus diameter" value={diameter} min={4} max={150} show={`${diameter} px`} onChange={(v) => set("segmentation", { diameter_px: v })} />}
      <Check label="The stage drifts" checked={Boolean(read(config, "preprocess", "drift_correction"))} onChange={(v) => set("preprocess", { drift_correction: v })} />
      <Check label="The movie gets dimmer with time" checked={Boolean(read(config, "preprocess", "bleach_correction"))} onChange={(v) => set("preprocess", { bleach_correction: v })} />
    </>],
    ["Name it and run", naming],
  ];
  const run = mine
    ? <div className="running" role="status"><span>{mine.stage}, {Math.round(mine.share * 100)}%</span><Bar share={mine.share} label="Analysis" /></div>
    : <button type="button" className="primary big" disabled={starting || needsModel || !!error} onClick={start}>Find and track cells</button>;

  return (
    <div className="work">
      <section className="view">
        <div className="stagewrap"><Viewer w={movie.width} h={movie.height} t={t} channels={views} scales={movie.channels} loadImage={loadImage} loadLabels={loadLabels}
          colors={colors} outline={outline} fill={outline ? 0.12 : 0} umPerPx={config.pixel_size_um as number | null} onError={say}
          label={`${movie.name}, frame ${t}, ${found ? count(found.cells, "cell") : "no cells"} outlined`} /></div>
        <Timeline frames={movie.frames} t={t} onChange={setT} interval={config.frame_interval_s as number | null} />
      </section>
      <aside className="side">
        <div className="sidehead">
          <h1>{movie.name}</h1>
          <Segmented label="Mode" value={mode} onChange={setMode} options={[["guided", "Guided"], ["expert", "Expert"]]} />
        </div>
        {mode === "guided" ? (
          <ol className="steps">
            {steps.map(([title, body], i) => (
              <li key={title} data-open={step === i || undefined} data-done={i < step || undefined}>
                <button type="button" aria-expanded={step === i} onClick={() => setStep(i)}><i>{i < step ? <Tick /> : i + 1}</i>{title}</button>
                {step === i && <div>{body}{i < steps.length - 1 ? <button type="button" className="primary" onClick={() => setStep(i + 1)}>Next</button> : run}</div>}
              </li>
            ))}
          </ol>
        ) : (
          <>
            {status}
            {method?.noncommercial && <Note>{method.title}: weights are licensed {method.weights_licence}.</Note>}
            <Field label="Start from">{(id) => <select id={id} value={preset} onChange={(e) => choosePreset(e.target.value)}>{!preset && <option value="">Settings of the earlier project</option>}{info.presets.map((x) => <option key={x.id} value={x.id}>{x.title}</option>)}</select>}</Field>
            <details className="section"><summary>Scale and axes</summary><div>{calibration}</div></details>
            <ConfigForm info={info} config={config} channels={movie.channels.map((c) => c.name)} onChange={setConfig} />
            <details className="section"><summary>Display</summary><div><Channels views={views} bounds={movie.channels.map((c) => ((c.high - c.offset) / c.gain) * 2)} onChange={setViews} /></div></details>
            <details className="section"><summary>Name and condition</summary><div>{naming}</div></details>
            <SettingsFile config={config} onLoad={(c) => { setPreset(""); setConfig(c); }} />
            <div className="stick">{run}</div>
          </>
        )}
        <Check label="Show outlines (H)" checked={outline} onChange={setOutline} />
      </aside>
    </div>
  );
}

function GetModel({ done }: { done(): Promise<void> }) {
  const { jobs, track, say } = useApp();
  const job = jobs.find((j) => j.kind === "model" && (j.state === "running" || j.state === "waiting"));
  return (
    <div className="problem"><Download /><div>This needs the StarDist model (5 MB, BSD-3 licence), downloaded once from its authors' GitHub page.</div>
      {job ? <Bar share={job.share} label="Downloading" /> : (
        <button type="button" onClick={async () => {
          try { track(await call<Job>("POST", "models/stardist"), (j) => (j.state === "failed" ? say(j.error) : done())); } catch (e) { say((e as Error).message); }
        }}>Download</button>)}
    </div>
  );
}

export function saveFile(name: string, text: string, type = "application/json") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

export function SettingsFile({ config, onLoad }: { config: Settings; onLoad(c: Settings): void }) {
  const { say } = useApp();
  const input = useRef<HTMLInputElement>(null);
  return (
    <div className="row">
      <button type="button" onClick={() => saveFile("settings.json", `${JSON.stringify(config, null, 2)}\n`)}>Save settings</button>
      <button type="button" onClick={() => input.current?.click()}>Load settings</button>
      <input ref={input} hidden type="file" accept=".json" onChange={async (e) => {
        const file = e.target.files?.[0];
        e.target.value = "";
        try {
          const c = JSON.parse(await file!.text());
          if (!c.segmentation || !c.tracking || !c.preprocess || !c.events) throw new Error();
          onLoad(c);
        } catch { say("That file does not hold BioScience Engine settings."); }
      }} />
    </div>
  );
}
