import type { CellEvent, Geometry, Track } from "../types";

export interface Point { t: number; x: number; y: number; area: number }

/** Each track's path, by track id. */
export class Paths {
  readonly byTrack = new Map<number, Point[]>();

  constructor(g: Geometry) { this.add(g); }

  private add(g: Geometry) {
    const touched = new Set<number>();
    for (let i = 0; i < g.frame.length; i++) {
      const list = this.byTrack.get(g.track[i]) ?? [];
      list.push({ t: g.frame[i], x: g.x[i], y: g.y[i], area: g.area[i] });
      this.byTrack.set(g.track[i], list);
      touched.add(g.track[i]);
    }
    for (const id of touched) this.byTrack.get(id)!.sort((a, b) => a.t - b.t);
  }

  /** A copy in which some frames are measured anew. */
  replaced(frames: number[], g: Geometry): Paths {
    const gone = new Set(frames), next = new Paths({ frame: [], track: [], x: [], y: [], area: [] });
    for (const [id, list] of this.byTrack) {
      const kept = list.filter((p) => !gone.has(p.t));
      if (kept.length) next.byTrack.set(id, kept);
    }
    next.add(g);
    return next;
  }

  at(id: number, t: number): Point | undefined { return this.byTrack.get(id)?.find((p) => p.t === t); }
}

export interface Doubt { key: string; frame: number; track: number; text: string; event?: CellEvent; rank: number }

/** What is worth a look by eye, most doubtful first. */
export function doubts(
  tracks: Track[], events: CellEvent[], paths: Paths, frames: number, size: { w: number; h: number },
): Doubt[] {
  const out: Doubt[] = [];
  const explained = new Set(events.map((e) => e.track_id));
  const mothers = new Set(tracks.map((t) => t.parent));
  for (const e of events) {
    if (e.source === "user") continue;
    const kids = e.daughters.length ? ` into ${e.daughters.join(" and ")}` : "";
    out.push({
      key: `${e.kind}${e.track_id}`, frame: e.frame, track: e.track_id, event: e, rank: e.confidence,
      text: `${e.kind === "division" ? "Divides" : "Dies"}${kids}`,
    });
  }
  const nearEdge = (id: number, t: number) => {
    const p = paths.at(id, t);
    if (!p) return false;
    const reach = 1.5 * Math.sqrt(p.area / Math.PI) + 4;
    return p.x < reach || p.y < reach || p.x > size.w - reach || p.y > size.h - reach;
  };
  for (const t of tracks) {
    const path = paths.byTrack.get(t.id) ?? [];
    if (t.end < frames - 1 && !explained.has(t.id) && !mothers.has(t.id) && !nearEdge(t.id, t.end)) {
      out.push({ key: `end${t.id}`, frame: t.end, track: t.id, text: "Lost before the end", rank: 0.3 });
    }
    if (t.start > 0 && !t.parent && !nearEdge(t.id, t.start)) {
      out.push({ key: `start${t.id}`, frame: t.start, track: t.id, text: "Appears midway", rank: 0.32 });
    }
    const gap = path.findIndex((p, i) => i > 0 && p.t - path[i - 1].t > 1);
    if (gap > 0) {
      out.push({ key: `gap${t.id}`, frame: path[gap - 1].t + 1, track: t.id, text: "Missing for a while", rank: 0.35 });
    }
    for (let i = 1; i < path.length; i++) {
      const ratio = path[i].area / path[i - 1].area;
      if (path[i].t - path[i - 1].t === 1 && (ratio > 2 || ratio < 0.5) && !explained.has(t.id)) {
        out.push({ key: `size${t.id}`, frame: path[i].t, track: t.id, text: `Area changes ×${ratio.toFixed(1)}`, rank: 0.4 });
        break;
      }
    }
  }
  return out.sort((a, b) => a.rank - b.rank || a.frame - b.frame);
}

export function family(tracks: Track[], id: number): Set<number> {
  const parent = new Map(tracks.map((t) => [t.id, t.parent]));
  const rootOf = (i: number) => { while (parent.get(i)) i = parent.get(i)!; return i; };
  const root = rootOf(id);
  return new Set(tracks.filter((t) => rootOf(t.id) === root).map((t) => t.id));
}

export function rootsOf(tracks: Track[]): Map<number, number> {
  const parent = new Map(tracks.map((t) => [t.id, t.parent]));
  return new Map(tracks.map((t) => { let i = t.id; while (parent.get(i)) i = parent.get(i)!; return [t.id, i]; }));
}
