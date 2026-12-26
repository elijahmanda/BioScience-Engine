import { expect, test } from "vitest";
import { histogram, ticks } from "../parts/charts";
import type { CellEvent, Track } from "../types";
import { doubts, family, Paths } from "./geometry";
import { crossed, idAt, lookup, niceLength, overlay } from "./render";

const labels = { w: 5, h: 3, data: new Uint16Array([0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 2]) };

test("overlay draws rims solid and insides see-through", () => {
  const out = new Uint32Array(15), red = 0xff0000ff;
  overlay(labels, new Uint32Array([0, red]), 0.5, true, out);
  expect(out[0]).toBe(0);
  expect(out[1]).toBe(red);
  expect(out[7]).toBe(0x800000ff);
  expect(out[14]).toBe(0); // no colour for cell 2
});

test("picking and cutting find the right cell", () => {
  expect(idAt(labels, 2.9, 1.2)).toBe(1);
  expect(idAt(labels, -1, 0)).toBe(0);
  expect(crossed(labels, [0, 1], [4.9, 1])).toBe(1);
});

test("contrast is flat outside its limits", () => {
  const t = lookup(256, 10, 20, 1);
  expect([t[0], t[15], t[255]]).toEqual([0, 0.5, 1]);
});

test("round numbers", () => {
  expect([niceLength(73), niceLength(0.3), niceLength(100)]).toEqual([50, 0.2, 100]);
  expect(ticks(0, 10)).toEqual([0, 2, 4, 6, 8, 10]);
});

test("a histogram loses nothing", () => {
  const values = Array.from({ length: 97 }, (_, i) => Math.sin(i) * 0.37 + 3);
  const bars = histogram(values);
  expect(bars.reduce((n, b) => n + b.n, 0)).toBe(97);
  for (const b of bars) expect(values.filter((v) => v >= b.from && v < b.to).length).toBeCloseTo(b.n, -1);
  expect(histogram([2, 2])).toEqual([{ from: 2, to: 2, n: 2 }]);
});

const track = (id: number, start: number, end: number, parent = 0): Track => ({ id, start, end, parent, cell_class: "" });
const cells = (rows: number[][]) => new Paths({ frame: rows.map((r) => r[0]), track: rows.map((r) => r[1]), x: rows.map((r) => r[2]), y: rows.map(() => 50), area: rows.map(() => 30) });

test("paths replace only the edited frames", () => {
  const p = cells([[0, 1, 10], [1, 1, 11], [1, 2, 80]]);
  const q = p.replaced([1], { frame: [1], track: [3], x: [5], y: [5], area: [9] });
  expect([...q.byTrack.keys()].sort()).toEqual([1, 3]);
  expect(p.at(1, 1)!.x).toBe(11);
});

test("doubts: lost tracks in the middle are listed, those at the edge are not", () => {
  const tracks = [track(1, 0, 4), track(2, 0, 4), track(3, 0, 9)];
  const p = cells([[0, 1, 50], [4, 1, 50], [0, 2, 3], [4, 2, 3], [0, 3, 60], [9, 3, 60]]);
  const found = doubts(tracks, [], p, 10, { w: 100, h: 100 }).filter((d) => d.key.startsWith("end"));
  expect(found.map((d) => d.track)).toEqual([1]);
  const died = { kind: "death", frame: 4, track_id: 1, confidence: 0.6, daughters: [], source: "auto" } as unknown as CellEvent;
  expect(doubts(tracks, [died], p, 10, { w: 100, h: 100 }).filter((d) => d.track === 1 && !d.event && d.key.startsWith("end"))).toEqual([]);
});

test("a family holds every generation", () => {
  expect([...family([track(1, 0, 2), track(2, 3, 5, 1), track(3, 3, 9, 1), track(4, 6, 9, 2), track(5, 0, 9)], 4)].sort()).toEqual([1, 2, 3, 4]);
});
