import { Maximize, Minus, Plus } from "lucide-react";
import { useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState, type Ref } from "react";
import type { Frame } from "../api";
import type { Channel } from "../types";
import type { Paths } from "./geometry";
import { type ChannelView, compose, crossed, css, idAt, idColor, niceLength, overlay } from "./render";

export type Gesture = "pick" | "brush" | "erase" | "line" | "lasso";
export interface Mark { x: number; y: number; kind: "division" | "death"; faint?: boolean }
export interface ViewerHandle { center(x: number, y: number): void; fit(): void; zoom(by: number): void }

interface Props {
  ref?: Ref<ViewerHandle>;
  w: number; h: number; t: number;
  channels: ChannelView[]; scales: Channel[];
  loadImage(t: number, c: number): Promise<Frame>;
  /** Changes identity when labels were edited, which makes the view load them again. */
  loadLabels?: (t: number) => Promise<Frame>;
  colors: Uint32Array;
  outline: boolean; fill: number;
  selected?: ReadonlySet<number>;
  paths?: Paths; trail?: number; showIds?: boolean; marks?: Mark[];
  gesture?: Gesture; radius?: number;
  onPick?(id: number, at: { x: number; y: number }, add: boolean): void;
  onStroke?(points: number[][], under: number): void;
  onError?(message: string): void;
  umPerPx?: number | null;
  label: string;
}

const NONE: ReadonlySet<number> = new Set();

export function Viewer(p: Props) {
  const { w, h, t, channels, loadImage, loadLabels, colors, outline, fill, onError } = p;
  const stage = useRef<HTMLDivElement>(null), canvas = useRef<HTMLCanvasElement>(null);
  const base = useMemo(() => new OffscreenCanvas(w, h), [w, h]);
  const over = useMemo(() => new OffscreenCanvas(w, h), [w, h]);
  const view = useRef({ s: 0, x: 0, y: 0, fitted: true });
  const labels = useRef<Frame | null>(null);
  const images = useRef<{ c: number; frame: Frame }[]>([]);
  const stroke = useRef<number[][] | null>(null);
  const cursor = useRef<{ x: number; y: number } | null>(null);
  const drawRef = useRef(() => {});
  const queued = useRef(0);
  const [shown, setShown] = useState(-1);
  const [readout, setReadout] = useState("");
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [scale, setScale] = useState(1);
  const gesture = p.gesture ?? "pick", radius = p.radius ?? 8;

  const paint = useCallback(() => {
    if (!queued.current) queued.current = requestAnimationFrame(() => { queued.current = 0; drawRef.current(); });
  }, []);

  const fit = useCallback(() => {
    const box = stage.current;
    if (!box?.clientWidth) return;
    const s = Math.min(box.clientWidth / w, box.clientHeight / h) * 0.98;
    view.current = { s, x: (box.clientWidth - w * s) / 2, y: (box.clientHeight - h * s) / 2, fitted: true };
    setScale(s);
    paint();
  }, [w, h, paint]);

  const zoomAt = useCallback((factor: number, cx: number, cy: number) => {
    const v = view.current, s = Math.min(40, Math.max(0.05, v.s * factor));
    view.current = { s, x: cx - ((cx - v.x) * s) / v.s, y: cy - ((cy - v.y) * s) / v.s, fitted: false };
    setScale(s);
    paint();
  }, [paint]);

  useImperativeHandle(p.ref, () => ({
    fit,
    zoom: (by) => zoomAt(by, size.w / 2, size.h / 2),
    center: (x, y) => {
      const v = view.current, sx = v.x + x * v.s, sy = v.y + y * v.s, edge = 60;
      if (sx > edge && sy > edge && sx < size.w - edge && sy < size.h - edge) return;
      view.current = { ...v, x: size.w / 2 - x * v.s, y: size.h / 2 - y * v.s, fitted: false };
      paint();
    },
  }), [fit, zoomAt, size, paint]);

  useEffect(() => {
    const watch = new ResizeObserver(([e]) => {
      setSize({ w: e.contentRect.width, h: e.contentRect.height });
      if (view.current.fitted) fit(); else paint();
    });
    watch.observe(stage.current!);
    return () => watch.disconnect();
  }, [fit, paint]);

  // Load the frame. The old one stays until the new one is complete, so nothing flickers.
  const wanted = channels.map((c, i) => (c.on ? i : -1)).filter((i) => i >= 0).join();
  useEffect(() => {
    let live = true;
    const list = wanted ? wanted.split(",").map(Number) : [];
    Promise.all([Promise.all(list.map((c) => loadImage(t, c))), loadLabels ? loadLabels(t) : null])
      .then(([frames, mask]) => {
        if (!live) return;
        images.current = frames.map((frame, k) => ({ c: list[k], frame }));
        labels.current = mask;
        setShown((n) => n + 1);
      })
      .catch((err: Error) => { if (live && err.name !== "AbortError") onError?.(err.message); });
    return () => { live = false; };
  }, [t, wanted, loadImage, loadLabels, onError]);

  useEffect(() => {
    const ctx = base.getContext("2d")!, out = ctx.createImageData(w, h);
    compose(
      images.current.filter((i) => channels[i.c] && i.frame.data.length === w * h)
        .map(({ c, frame }) => ({ frame, view: channels[c] })), out.data);
    ctx.putImageData(out, 0, 0);
    paint();
  }, [shown, channels, base, w, h, paint]);

  useEffect(() => {
    const ctx = over.getContext("2d")!, out = ctx.createImageData(w, h);
    if (labels.current && labels.current.data.length === w * h && (outline || fill > 0)) {
      overlay(labels.current, colors, fill, outline, new Uint32Array(out.data.buffer));
    }
    ctx.putImageData(out, 0, 0);
    paint();
  }, [shown, colors, outline, fill, over, w, h, paint]);

  drawRef.current = () => {
    const el = canvas.current, ctx = el?.getContext("2d");
    if (!el || !ctx) return;
    const ratio = devicePixelRatio || 1, { s, x, y } = view.current;
    const W = Math.round(size.w * ratio), H = Math.round(size.h * ratio);
    if (el.width !== W || el.height !== H) { el.width = W; el.height = H; }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    ctx.translate(x, y);
    ctx.scale(s, s);
    ctx.imageSmoothingEnabled = s < 1;
    ctx.drawImage(base, 0, 0);
    ctx.drawImage(over, 0, 0);
    ctx.lineCap = ctx.lineJoin = "round";
    const selected = p.selected ?? NONE, { paths, trail = 0 } = p;

    if (paths && trail) {
      for (const [id, list] of paths.byTrack) {
        if (!(colors[id] ?? 0)) continue;
        const part = list.filter((q) => q.t <= t && q.t >= t - trail);
        if (part.length < 2 || part[part.length - 1].t < t - 2) continue;
        ctx.beginPath();
        part.forEach((q, i) => (i ? ctx.lineTo(q.x + 0.5, q.y + 0.5) : ctx.moveTo(q.x + 0.5, q.y + 0.5)));
        const c = colors[id];
        ctx.strokeStyle = css([c & 255, (c >> 8) & 255, (c >> 16) & 255]);
        ctx.lineWidth = (selected.has(id) ? 3 : 1.6) / s;
        ctx.stroke();
      }
    }
    if (paths) {
      for (const id of selected) {
        const q = paths.at(id, t);
        if (!q) continue;
        const r = Math.sqrt(q.area / Math.PI) * 1.35 + 5 / s;
        for (const [color, width] of [["#000", 4.5], ["#fff", 2]] as const) {
          ctx.beginPath(); ctx.arc(q.x + 0.5, q.y + 0.5, r, 0, 7);
          ctx.strokeStyle = color; ctx.lineWidth = width / s; ctx.stroke();
        }
      }
    }
    if (paths && (p.showIds || selected.size)) {
      ctx.font = `600 ${12 / s}px "Atkinson Hyperlegible Next Variable", sans-serif`;
      ctx.textAlign = "center";
      ctx.lineWidth = 3.5 / s; ctx.strokeStyle = "#000c"; ctx.fillStyle = "#fff";
      for (const [id] of p.showIds ? paths.byTrack : [...selected].map((i) => [i] as const)) {
        const q = paths.at(id, t);
        if (!q || !(colors[id] ?? 0)) continue;
        const up = selected.has(id) ? Math.sqrt(q.area / Math.PI) * 1.35 + 11 / s : -4 / s;
        ctx.strokeText(String(id), q.x + 0.5, q.y - up); ctx.fillText(String(id), q.x + 0.5, q.y - up);
      }
    }
    for (const m of p.marks ?? []) {
      // Shape carries the meaning; colour only helps.
      const r = 13 / s;
      for (const [color, width] of [["#000", 5], [m.kind === "division" ? "#7dff9b" : "#ff8f7a", 2.4]] as const) {
        ctx.strokeStyle = color; ctx.lineWidth = width / s;
        ctx.setLineDash(m.faint ? [4 / s, 4 / s] : []);
        ctx.beginPath();
        if (m.kind === "division") { ctx.moveTo(m.x, m.y - r); ctx.lineTo(m.x + r, m.y); ctx.lineTo(m.x, m.y + r); ctx.lineTo(m.x - r, m.y); ctx.closePath(); }
        else { ctx.moveTo(m.x - r, m.y - r); ctx.lineTo(m.x + r, m.y + r); ctx.moveTo(m.x + r, m.y - r); ctx.lineTo(m.x - r, m.y + r); }
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    const line = stroke.current;
    if (line?.length) {
      ctx.beginPath();
      line.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)));
      if (line.length === 1) ctx.lineTo(line[0][0] + 0.01, line[0][1]);
      const wide = gesture === "brush" || gesture === "erase";
      ctx.strokeStyle = gesture === "erase" ? "#ff8f7a99" : wide ? "#ffffff80" : "#fff";
      ctx.lineWidth = wide ? radius * 2 : 2 / s;
      if (gesture === "lasso") { ctx.closePath(); ctx.fillStyle = "#ffffff30"; ctx.fill(); }
      ctx.stroke();
    }
    if (cursor.current && (gesture === "brush" || gesture === "erase")) {
      ctx.beginPath(); ctx.arc(cursor.current.x, cursor.current.y, radius, 0, 7);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5 / s; ctx.stroke();
    }
  };
  useEffect(paint); // props that only matter for drawing

  // Pointer handling

  const drag = useRef<{ x: number; y: number; moved: boolean; pan: boolean } | null>(null);
  const at = (e: { clientX: number; clientY: number }) => {
    const box = stage.current!.getBoundingClientRect(), v = view.current;
    const px = e.clientX - box.left, py = e.clientY - box.top;
    return { px, py, x: (px - v.x) / v.s, y: (py - v.y) / v.s };
  };

  useEffect(() => {
    const el = stage.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault(); // not possible from a React handler: those are passive
      const box = el.getBoundingClientRect();
      zoomAt(Math.exp(-Math.max(-60, Math.min(60, e.deltaY)) * 0.004), e.clientX - box.left, e.clientY - box.top);
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [zoomAt]);

  const down = (e: React.PointerEvent) => {
    const { x, y } = at(e);
    (e.target as Element).setPointerCapture(e.pointerId);
    const pan = gesture === "pick" || e.button === 1 || e.button === 2 || e.altKey;
    drag.current = { x: e.clientX, y: e.clientY, moved: false, pan };
    if (!pan) { stroke.current = [[x, y]]; paint(); }
  };
  const move = (e: React.PointerEvent) => {
    const q = at(e), d = drag.current;
    cursor.current = q;
    if (d?.pan) {
      const dx = e.clientX - d.x, dy = e.clientY - d.y;
      if (d.moved || Math.hypot(dx, dy) > 4) {
        const v = view.current;
        view.current = { ...v, x: v.x + dx, y: v.y + dy, fitted: false };
        drag.current = { ...d, x: e.clientX, y: e.clientY, moved: true };
      }
    } else if (d && stroke.current) {
      if (gesture === "line") stroke.current = [stroke.current[0], [q.x, q.y]];
      else {
        const [a, b] = stroke.current[stroke.current.length - 1];
        if (Math.hypot(q.x - a, q.y - b) > 0.7) stroke.current.push([q.x, q.y]);
      }
    }
    paint();
    const inside = q.x >= 0 && q.y >= 0 && q.x < w && q.y < h;
    if (!inside) return setReadout("");
    const um = p.umPerPx, id = idAt(labels.current, q.x, q.y);
    const values = images.current.map(({ c, frame }) => {
      const k = p.scales[c];
      const v = idAt(frame, q.x, q.y) * k.gain + k.offset;
      return `${channels.length > 1 ? `${channels[c].name} ` : "value "}${Number.isInteger(v) ? v : v.toPrecision(4)}`;
    });
    setReadout([
      um ? `${(q.x * um).toFixed(1)}, ${(q.y * um).toFixed(1)} µm` : `${Math.floor(q.x)}, ${Math.floor(q.y)} px`,
      ...values, id ? `cell ${id}` : "",
    ].filter(Boolean).join("   "));
  };
  const up = (e: React.PointerEvent) => {
    const d = drag.current, line = stroke.current, { x, y } = at(e);
    drag.current = stroke.current = null;
    paint();
    if (!d) return;
    if (d.pan) {
      if (!d.moved && e.button === 0) p.onPick?.(idAt(labels.current, x, y), { x, y }, e.shiftKey);
    } else if (line) {
      const under = !labels.current ? 0 : gesture === "line" && line[1]
        ? crossed(labels.current, line[0], line[1]) : idAt(labels.current, line[0][0], line[0][1]);
      p.onStroke?.(line, under);
    }
  };

  const um = p.umPerPx, bar = niceLength((size.w * 0.16) / scale * (um ?? 1) || 1);
  return (
    <div className="stage" ref={stage} data-gesture={gesture}>
      <canvas
        ref={canvas} role="img" aria-label={p.label}
        onPointerDown={down} onPointerMove={move} onPointerUp={up}
        onPointerCancel={() => { drag.current = stroke.current = null; paint(); }}
        onPointerLeave={() => { cursor.current = null; setReadout(""); paint(); }}
        onContextMenu={(e) => e.preventDefault()} onDoubleClick={() => gesture === "pick" && fit()}
      />
      <output className="readout">{readout}</output>
      <div className="scalebar" style={{ width: (bar / (um ?? 1)) * scale }}>{bar} {um ? "µm" : "px"}</div>
      <div className="zoom">
        <button type="button" title="Zoom in (+)" aria-label="Zoom in" onClick={() => zoomAt(1.4, size.w / 2, size.h / 2)}><Plus /></button>
        <button type="button" title="Zoom out (−)" aria-label="Zoom out" onClick={() => zoomAt(1 / 1.4, size.w / 2, size.h / 2)}><Minus /></button>
        <button type="button" title="Fit (0)" aria-label="Fit to view" onClick={fit}><Maximize /></button>
      </div>
    </div>
  );
}

const COLORS = ["#4fd1ff", "#ff62cf", "#ffd84a", "#8dff7a", "#ff9d5c", "#a99bff"];

export function initialViews(channels: Channel[]): ChannelView[] {
  return channels.map((c, i) => ({
    name: c.name, color: channels.length === 1 ? "#ffffff" : COLORS[i % COLORS.length],
    low: (c.low - c.offset) / c.gain, high: (c.high - c.offset) / c.gain, gamma: 0.8, on: i < 3,
  }));
}

/** Colour for every id up to the highest; 0 leaves a cell undrawn. */
export function colorTable(ids: Iterable<number>, color: (id: number) => number[] | null): Uint32Array {
  const list = [...ids], out = new Uint32Array(Math.max(0, ...list) + 1);
  for (const id of list) {
    const c = color(id);
    if (c) out[id] = ((255 << 24) | (c[2] << 16) | (c[1] << 8) | c[0]) >>> 0;
  }
  return out;
}
export const byId = (ids: Iterable<number>) => colorTable(ids, idColor);
