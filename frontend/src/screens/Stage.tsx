import {
  Brush, Check as Tick, Combine, Eraser, GitBranch, GitFork, type LucideIcon, MousePointer2, PenTool, Repeat2, Scissors, Skull, X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { DEMO, type Frame } from "../api";
import { Lines } from "../parts/charts";
import { Channels } from "../parts/LayerControls";
import { Timeline } from "../parts/Timeline";
import { Check, count, Field, Menu, Note, num, Segmented, Slider, useApp, useKeys } from "../parts/ui";
import type { ProjectData, Track } from "../types";
import { doubts, family, type Doubt, type Paths, rootsOf } from "../viewer/geometry";
import { css, hsl, idColor } from "../viewer/render";
import { colorTable, type Gesture, initialViews, Viewer, type ViewerHandle } from "../viewer/Viewer";
import type { Edits } from "./Project";

type Tool = "select" | "brush" | "erase" | "outline" | "cut" | "merge" | "swap" | "parent" | "divide" | "death";
const TOOLS: { id: Tool; key: string; name: string; icon: LucideIcon; gesture: Gesture }[] = [
  { id: "select", key: "v", name: "Select", icon: MousePointer2, gesture: "pick" },
  { id: "brush", key: "b", name: "Paint", icon: Brush, gesture: "brush" },
  { id: "erase", key: "e", name: "Erase", icon: Eraser, gesture: "erase" },
  { id: "outline", key: "o", name: "Outline", icon: PenTool, gesture: "lasso" },
  { id: "cut", key: "c", name: "Cut in two", icon: Scissors, gesture: "line" },
  { id: "merge", key: "m", name: "Merge", icon: Combine, gesture: "pick" },
  { id: "swap", key: "s", name: "Swap tracks", icon: Repeat2, gesture: "pick" },
  { id: "divide", key: "d", name: "Mark division", icon: GitFork, gesture: "pick" },
  { id: "parent", key: "p", name: "Set mother", icon: GitBranch, gesture: "pick" },
  { id: "death", key: "x", name: "Mark death", icon: Skull, gesture: "pick" },
];
type ColorBy = "track" | "family" | "class" | "generation";
const CLASS_COLORS = [205, 28, 145, 325, 55, 265, 0, 175].map((h) => hsl(h, 0.85, 0.62));

interface Props {
  id: string; data: ProjectData; paths: Paths; t: number; setT: React.Dispatch<React.SetStateAction<number>>;
  selected: ReadonlySet<number>; setSelected(s: ReadonlySet<number>): void; edits: Edits;
  show(cell: number, frame?: number): void; correcting: boolean;
  loadImage(t: number, c: number): Promise<Frame>; loadLabels(t: number): Promise<Frame>;
}

export function Stage(p: Props) {
  const { data, paths, t, setT, selected, setSelected, edits, correcting } = p;
  const { say } = useApp();
  const { tracks, events } = data, { frames, width: w, height: h } = data.card;
  const viewer = useRef<ViewerHandle>(null);
  const [views, setViews] = useState(() => initialViews(data.channels));
  const [outline, setOutline] = useState(true), [fill, setFill] = useState(0.15);
  const [trail, setTrail] = useState(correcting ? 5 : 15), [showIds, setIds] = useState(false), [marksOn, setMarks] = useState(true);
  const [colorBy, setColorBy] = useState<ColorBy>("track");
  const [tool, setToolState] = useState<Tool>("select"), [radius, setRadius] = useState(8), [overwrite, setOverwrite] = useState(false);
  const [mergeAll, setMergeAll] = useState<"frame" | "movie">("frame");
  const [picked, setPicked] = useState<number[]>([]);
  const setTool = (next: Tool) => { setToolState(next); setPicked([]); };

  const one = selected.size === 1 ? [...selected][0] : 0;
  const track = tracks.find((k) => k.id === one);
  const classes = useMemo(() => [...new Set(tracks.map((k) => k.cell_class).filter(Boolean))].sort(), [tracks]);
  const roots = useMemo(() => rootsOf(tracks), [tracks]);
  const colors = useMemo(() => {
    const byId = new Map(tracks.map((k) => [k.id, k]));
    const generation = (k: Track): number => (k.parent && byId.get(k.parent) ? 1 + generation(byId.get(k.parent)!) : 0);
    return colorTable(tracks.map((k) => k.id), (i) =>
      colorBy === "track" ? idColor(i)
        : colorBy === "family" ? idColor(roots.get(i)!)
        : colorBy === "class" ? (byId.get(i)!.cell_class ? CLASS_COLORS[classes.indexOf(byId.get(i)!.cell_class) % CLASS_COLORS.length] : [165, 170, 168])
        : hsl(210, 0.9, Math.min(0.9, 0.42 + 0.16 * generation(byId.get(i)!))));
  }, [tracks, colorBy, classes, roots]);
  const marks = useMemo(() => (marksOn ? events.filter((e) => Math.abs(e.frame - t) <= 1).map((e) => ({ x: e.x, y: e.y, kind: e.kind, faint: e.frame !== t })) : []), [events, t, marksOn]);

  const goTo = useCallback((cell: number, frame: number) => {
    setT(frame);
    setSelected(new Set([cell]));
    const q = paths.at(cell, frame) ?? paths.byTrack.get(cell)?.[0];
    if (q) viewer.current?.center(q.x, q.y);
  }, [paths, setT, setSelected]);

  const pick = async (id: number, _at: unknown, add: boolean) => {
    if (tool === "select" || !correcting) {
      if (!id) return setSelected(new Set());
      if (!add) return setSelected(new Set([id]));
      const next = new Set(selected);
      if (!next.delete(id)) next.add(id);
      return setSelected(next);
    }
    if (!id) return;
    if (tool === "death") { await edits.run("add_death", { track_id: id, t }); return setSelected(new Set([id])); }
    if (tool === "divide") {
      if (picked.length && picked.at(-1) === id && picked.length > 1) return;
      const next = [...picked, id];
      if (next.length < 3) return setPicked(next);
      setPicked([]);
      const done = await edits.run("mark_division", { parent: next[0], a: next[1], b: next[2], t });
      if (done) setSelected(new Set(done.result as number[]));
      return;
    }
    const first = one || picked[0];
    if (!first) { setSelected(new Set([id])); return setPicked([id]); }
    if (first === id) return;
    if (tool === "merge") await edits.run("merge", { keep: first, other: id, t: mergeAll === "frame" ? t : null });
    if (tool === "swap") await edits.run("swap", { a: first, b: id, t });
    if (tool === "parent") await edits.run("set_parent", { child: first, parent: id });
    setPicked([]);
  };

  const stroke = async (points: number[][], under: number) => {
    const xy = points.map(([a, b]) => [Math.round(a * 10) / 10, Math.round(b * 10) / 10]);
    if (tool === "brush" || tool === "outline") {
      const done = tool === "brush" ? await edits.run("paint", { t, points: xy, radius, track_id: one, overwrite })
        : await edits.run("outline", { t, points: xy, track_id: one });
      if (done && !one) setSelected(new Set([done.result as number]));
    }
    if (tool === "erase") await edits.run("erase", { t, points: xy, radius, track_id: one });
    if (tool === "cut") {
      if (!under || xy.length < 2) return say("Draw a line right across one cell.");
      const done = await edits.run("cut", { t, track_id: under, start: xy[0], end: xy.at(-1) });
      if (done) setSelected(new Set([done.result as number]));
    }
  };

  const remove = async (whole: boolean) => { for (const id of selected) await edits.run("delete", { track_id: id, t: whole ? null : t }); };
  const setClass = (name: string) => edits.run("set_class", { track_ids: [...selected], name });

  useKeys((e) => {
    const key = e.key.toLowerCase();
    if ((e.ctrlKey || e.metaKey) && (key === "z" || key === "y")) {
      e.preventDefault();
      if (DEMO) return;
      return void (key === "y" || e.shiftKey ? data.can_redo && edits.redo() : data.can_undo && edits.undo());
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const onButton = (e.target as HTMLElement).closest("button, a, summary");
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      if ((e.target as HTMLElement).matches("input")) return;
      const by = (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1);
      setT((v) => Math.min(frames - 1, Math.max(0, v + by)));
    } else if (e.key === " " && !onButton) { e.preventDefault(); document.querySelector<HTMLElement>("[data-play]")?.click(); }
    else if (key === "h") setOutline((v) => !v);
    else if (key === "i") setIds((v) => !v);
    else if (key === "+" || key === "=") viewer.current?.zoom(1.4);
    else if (key === "-") viewer.current?.zoom(1 / 1.4);
    else if (key === "0") viewer.current?.fit();
    else if (e.key === "Escape") { setPicked([]); setSelected(new Set()); }
    else if (correcting) {
      if (key === "[") setRadius((r) => Math.max(1, r - 1));
      else if (key === "]") setRadius((r) => Math.min(60, r + 1));
      else if (key === "delete" || key === "backspace") remove(e.shiftKey);
      else if (/^[1-9]$/.test(key) && classes[Number(key) - 1] && selected.size) setClass(classes[Number(key) - 1]);
      else { const next = TOOLS.find((x) => x.key === key); if (next) setTool(next.id); }
    }
  });

  const active = TOOLS.find((x) => x.id === tool)!;
  const target = one ? `cell ${one}` : "a new cell";
  const hint = {
    select: "Click a cell. Hold Shift to choose several. Drag to move the view, scroll to zoom.",
    brush: `Drag to paint ${target}. ${one ? "Press Esc to start a new cell instead." : "Select a cell first to add to it."}`,
    erase: one ? `Drag to erase from cell ${one} only.` : "Drag to erase from any cell.",
    outline: `Draw around ${target}. ${one ? "This replaces its shape in this frame." : ""}`,
    cut: "Draw a line across a cell. The smaller part becomes a new cell.",
    merge: one ? `Click the cell that belongs to ${one}.` : "Click the cell to keep, then the one to join to it.",
    swap: one ? `Click the cell whose track should trade places with ${one} from frame ${t} on.` : "Click the two cells whose tracks were mixed up.",
    divide: [`Click the mother in any frame.`, `Mother ${picked[0]}. Go to the first frame with two daughters and click one.`, `Now click the other daughter.`][picked.length],
    parent: one ? `Daughter ${one}. Go back to its mother and click it.` : "Click the daughter first.",
    death: `Click the cell that dies in frame ${t}.`,
  }[tool];

  return (
    <div className="work">
      <section className="view">
        {correcting && (
          <div className="hintbar">
            <b>{active.name}</b><span>{DEMO ? "The online demo is view only. In the installed app these tools correct the result, with undo." : hint}</span>
            {(tool === "brush" || tool === "erase") && <label>Size <input type="range" min={1} max={60} value={radius} onChange={(e) => setRadius(Number(e.target.value))} /> {radius} px</label>}
            {tool === "brush" && <Check label="Over other cells" checked={overwrite} onChange={setOverwrite} />}
            {tool === "merge" && <Segmented<"frame" | "movie"> label="Where to merge" value={mergeAll} onChange={setMergeAll} options={[["frame", "This frame"], ["movie", "Whole track"]]} />}
          </div>
        )}
        <div className="stagewrap">
        <Viewer ref={viewer} w={w} h={h} t={t} channels={views} scales={data.channels} loadImage={p.loadImage} loadLabels={p.loadLabels}
          colors={colors} outline={outline} fill={outline ? fill : 0} selected={selected} paths={paths} trail={trail} showIds={showIds} marks={marks}
          gesture={correcting && !DEMO ? active.gesture : "pick"} radius={radius} onPick={pick} onStroke={stroke} onError={say} umPerPx={data.movie.pixel_size_um}
          label={`${data.card.name}, frame ${t}${one ? `, cell ${one} selected` : ""}`} />
        {correcting && (
          <div className="tools" role="toolbar" aria-label="Correction tools">
            {TOOLS.map(({ id, key, name, icon: Icon }) => (
              <button type="button" key={id} aria-pressed={tool === id} aria-label={name} title={`${name} (${key.toUpperCase()})`} disabled={DEMO && id !== "select"} onClick={() => setTool(id)}><Icon /></button>
            ))}
          </div>
        )}
        </div>
        <Timeline frames={frames} t={t} onChange={setT} events={events} interval={data.movie.frame_interval_s} span={track && [track.start, track.end]} />
        <div className="layers">
          <Check label="Outlines (H)" checked={outline} onChange={setOutline} />
          <Check label="Numbers (I)" checked={showIds} onChange={setIds} />
          <Check label="Events" checked={marksOn} onChange={setMarks} />
          <Menu label="Colour and trails">
            <Field label="Colour cells by">{(id) => <select id={id} value={colorBy} onChange={(e) => setColorBy(e.target.value as ColorBy)}><option value="track">Track</option><option value="family">Family</option><option value="class">Class</option><option value="generation">Generation</option></select>}</Field>
            <Slider label="Fill" value={fill} min={0} max={0.8} step={0.05} show={`${Math.round(fill * 100)}%`} onChange={setFill} />
            <Slider label="Trail" value={trail} min={0} max={Math.max(30, frames)} show={trail ? count(trail, "frame") : "off"} onChange={setTrail} />
          </Menu>
          {!!data.channels.length && <Menu label="Channels"><Channels views={views} bounds={data.channels.map((c) => ((c.high - c.offset) / c.gain) * 2)} onChange={setViews} /></Menu>}
        </div>
      </section>
      <aside className="side">
        {correcting && <Review id={p.id} {...{ data, paths, goTo, edits, one }} />}
        {track ? <Cell track={track} {...{ data, paths, t, goTo, edits, correcting, classes, setClass, remove }} />
          : selected.size > 1 ? (
            <section><h2>{selected.size} cells selected</h2>
              {correcting && !DEMO && <><ClassBox value="" classes={classes} onChange={setClass} /><button type="button" onClick={() => remove(true)}>Delete these tracks</button></>}
            </section>
          ) : <Overview data={data} classes={classes} colorBy={colorBy} />}
        {!correcting && <EventList data={data} goTo={goTo} t={t} />}
      </aside>
    </div>
  );
}

function Overview({ data, classes, colorBy }: { data: ProjectData; classes: string[]; colorBy: ColorBy }) {
  const c = data.card;
  return (
    <section>
      <h2>Whole movie</h2>
      <dl className="facts"><dt>Tracks</dt><dd>{num(c.tracks)}</dd><dt>Divisions</dt><dd>{num(c.divisions)}</dd><dt>Deaths</dt><dd>{num(c.deaths)}</dd></dl>
      {colorBy === "class" && classes.map((k, i) => <p className="key" key={k}><i style={{ background: css(CLASS_COLORS[i % CLASS_COLORS.length]) }} />{k}</p>)}
      <p className="muted">Click a cell to see its history.</p>
    </section>
  );
}

function ClassBox({ value, classes, onChange }: { value: string; classes: string[]; onChange(v: string): void }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <Field label="Class" hint="Type a new name or choose one. Keys 1 to 9 assign existing classes.">
      {(id) => (
        <>
          <input id={id} list={`${id}l`} value={text} placeholder="None" maxLength={60} onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }} onBlur={() => { if (text.trim() !== value) onChange(text.trim()); }} />
          <datalist id={`${id}l`}>{classes.map((c) => <option key={c} value={c} />)}</datalist>
        </>
      )}
    </Field>
  );
}

function Cell(p: {
  track: Track; data: ProjectData; paths: Paths; t: number; goTo(cell: number, frame: number): void; edits: Edits;
  correcting: boolean; classes: string[]; setClass(name: string): void; remove(whole: boolean): void;
}) {
  const { track, data, paths, t, goTo, edits, correcting } = p;
  const path = paths.byTrack.get(track.id) ?? [], kids = data.tracks.filter((k) => k.parent === track.id);
  const events = data.events.filter((e) => e.track_id === track.id), kin = family(data.tracks, track.id).size;
  const um = data.movie.pixel_size_um, unit = um ? "µm" : "px", s = um ?? 1;
  const frames = Array.from({ length: track.end - track.start + 1 }, (_, i) => track.start + i);
  const at = new Map(path.map((q) => [q.t, q]));
  const area = frames.map((f) => (at.has(f) ? at.get(f)!.area * s * s : null));
  const speed = frames.map((f) => { const a = at.get(f - 1), b = at.get(f); return a && b ? Math.hypot(b.x - a.x, b.y - a.y) * s : null; });
  const missing = frames.length - path.length;
  const jump = (id: number, frame: number) => <button type="button" className="link" key={id} onClick={() => goTo(id, frame)}>{id}</button>;
  return (
    <section>
      <h2><i className="dot" style={{ background: css(idColor(track.id)) }} />Cell {track.id}</h2>
      <dl className="facts">
        <dt>Seen</dt><dd>{jumpFrame(track.start, () => goTo(track.id, track.start))} to {jumpFrame(track.end, () => goTo(track.id, track.end))}{missing ? `, missing in ${missing}` : ""}</dd>
        <dt>Mother</dt><dd>{track.parent ? jump(track.parent, data.tracks.find((k) => k.id === track.parent)!.end) : "None"}</dd>
        <dt>Daughters</dt><dd>{kids.length ? kids.map((k) => jump(k.id, k.start)) : "None"}</dd>
        {kin > 1 && <><dt>Family</dt><dd>{count(kin, "track")}</dd></>}
        {track.cell_class && !correcting && <><dt>Class</dt><dd>{track.cell_class}</dd></>}
        {events.map((e) => <EventFact key={e.kind} kind={e.kind} frame={e.frame} confidence={e.confidence} source={e.source} go={() => goTo(track.id, e.frame)} />)}
      </dl>
      {frames.length > 2 && (
        <>
          <h3>Area ({unit}²)</h3>
          <Lines title={`Area of cell ${track.id}`} x={frames} series={[{ name: "Area", values: area }]} xLabel="Frame" yLabel="Area" height={130} at={t - track.start} onPick={(i) => goTo(track.id, frames[i])} />
          <h3>Step ({unit} per frame)</h3>
          <Lines title={`Step length of cell ${track.id}`} x={frames} series={[{ name: "Step", values: speed }]} xLabel="Frame" yLabel="Step" height={130} at={t - track.start} onPick={(i) => goTo(track.id, frames[i])} />
        </>
      )}
      {correcting && !DEMO && (
        <>
          <ClassBox value={track.cell_class} classes={p.classes} onChange={p.setClass} />
          <div className="actions">
            <button type="button" disabled={t <= track.start || t > track.end} onClick={() => edits.run("split_track", { track_id: track.id, t })}>Break track here</button>
            <button type="button" disabled={!missing} onClick={() => edits.run("fill_gaps", { track_id: track.id })}>Fill missing frames</button>
            <button type="button" disabled={!track.parent} onClick={() => edits.run("set_parent", { child: track.id, parent: 0 })}>Unlink from mother</button>
            <button type="button" disabled={!at.has(t)} title="Delete" onClick={() => p.remove(false)}>Delete in this frame</button>
            <button type="button" title="Shift+Delete" onClick={() => p.remove(true)}>Delete whole track</button>
          </div>
        </>
      )}
    </section>
  );
}
const jumpFrame = (f: number, on: () => void) => <button type="button" className="link" onClick={on}>frame {f}</button>;

function EventFact(p: { kind: string; frame: number; confidence: number; source: string; go(): void }) {
  return <><dt>{p.kind === "division" ? "Divides" : "Dies"}</dt><dd>{jumpFrame(p.frame, p.go)} <span className="muted">{p.source === "user" ? "confirmed" : `score ${p.confidence.toFixed(2)}`}</span></dd></>;
}

function EventList({ data, goTo, t }: { data: ProjectData; goTo(cell: number, frame: number): void; t: number }) {
  if (!data.events.length) return <section><h2>Events</h2><p className="muted">No divisions or deaths were found.</p></section>;
  return (
    <section>
      <h2>Events</h2>
      <ul className="events">
        {data.events.map((e) => (
          <li key={`${e.kind}${e.track_id}`}>
            <button type="button" data-now={e.frame === t || undefined} onClick={() => goTo(e.track_id, e.frame)}>
              <i className={e.kind} /><span>{e.kind === "division" ? "Division" : "Death"} of {e.track_id}</span><span className="muted">frame {e.frame}</span>
              <span className="muted">{e.source === "user" ? "confirmed" : e.confidence.toFixed(2)}</span>
            </button>
          </li>
        ))}
      </ul>
      <Note>The score ranks events for review. It is not a probability on real data.</Note>
    </section>
  );
}

function Review(p: { id: string; data: ProjectData; paths: Paths; goTo(cell: number, frame: number): void; edits: Edits; one: number }) {
  const store = `checked:${p.id}`;
  const [checked, setChecked] = useState<string[]>(() => JSON.parse(localStorage.getItem(store) ?? "[]"));
  const { tracks, events, card } = p.data;
  const all = useMemo(() => doubts(tracks, events, p.paths, card.frames, { w: card.width, h: card.height }), [tracks, events, p.paths, card]);
  const left = all.filter((d) => !checked.includes(d.key));
  const done = (d: Doubt) => { const next = [...checked, d.key]; setChecked(next); localStorage.setItem(store, JSON.stringify(next)); };
  const answer = async (d: Doubt, accept: boolean) => { if (await p.edits.run("review_event", { kind: d.event!.kind, track_id: d.track, accept })) done(d); };
  return (
    <section>
      <h2>Worth a look <span className="muted">{left.length}</span></h2>
      {!left.length && <p className="muted">Nothing left to check.</p>}
      <ul className="events short">
        {left.slice(0, 60).map((d) => (
          <li key={d.key} data-now={p.one === d.track || undefined}>
            <button type="button" onClick={() => p.goTo(d.track, d.frame)}><i className={d.event?.kind ?? "doubt"} /><span><b>{d.track}</b> {d.text}</span><span className="muted">frame {d.frame}</span></button>
            {!DEMO && d.event && <button type="button" className="icon" aria-label={`Confirm: ${d.track} ${d.text}`} title="This is right" onClick={() => answer(d, true)}><Tick /></button>}
            {!DEMO && d.event && <button type="button" className="icon" aria-label={`Reject: ${d.track} ${d.text}`} title="This is wrong" onClick={() => answer(d, false)}><X /></button>}
            {!d.event && <button type="button" className="icon" aria-label={`Mark checked: ${d.track} ${d.text}`} title="Checked" onClick={() => done(d)}><Tick /></button>}
          </li>
        ))}
      </ul>
    </section>
  );
}
