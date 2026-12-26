import type { Frame } from "../api";

export interface ChannelView { name: string; color: string; low: number; high: number; gamma: number; on: boolean }

export function hsl(h: number, s: number, l: number): [number, number, number] {
  const f = (n: number) => {
    const k = (n + h / 30) % 12;
    return Math.round(255 * (l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1))));
  };
  return [f(0), f(8), f(4)];
}

/** Golden-angle hues: neighbouring ids never look alike. */
export const idColor = (id: number) => hsl((id * 137.508) % 360, 0.85, 0.62);
export const css = ([r, g, b]: number[]) => `rgb(${r} ${g} ${b})`;
export const packed = ([r, g, b]: number[], a = 255) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;

export function parseHex(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  return [n >> 16, (n >> 8) & 255, n & 255];
}

/** Display brightness (0 to 1) for every possible stored value. */
export function lookup(size: number, low: number, high: number, gamma: number): Float32Array {
  const out = new Float32Array(size), span = Math.max(high - low, 1e-6);
  for (let v = 0; v < size; v++) out[v] = Math.min(1, Math.max(0, (v - low) / span)) ** gamma;
  return out;
}

/** Adds the visible channels, each in its colour, into RGBA pixels. */
export function compose(images: { frame: Frame; view: ChannelView }[], out: Uint8ClampedArray): void {
  out.fill(0);
  for (let i = 3; i < out.length; i += 4) out[i] = 255;
  for (const { frame, view } of images) {
    const table = lookup(frame.data.BYTES_PER_ELEMENT === 1 ? 256 : 65536, view.low, view.high, view.gamma);
    const [r, g, b] = parseHex(view.color);
    const data = frame.data;
    for (let i = 0, o = 0; i < data.length; i++, o += 4) {
      const v = table[data[i]];
      if (v > 0) { out[o] += v * r; out[o + 1] += v * g; out[o + 2] += v * b; }
    }
  }
}

/** Colours cells: a solid edge and a see-through fill. `colors[id]` 0 hides a cell. */
export function overlay(labels: Frame, colors: Uint32Array, fill: number, edge: boolean, out: Uint32Array): void {
  const { w, h, data } = labels, alpha = (Math.round(fill * 255) << 24) >>> 0;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      const id = data[i];
      const color = id ? colors[id] ?? 0 : 0;
      if (!color) { out[i] = 0; continue; }
      const rim = edge && (
        x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
        data[i - 1] !== id || data[i + 1] !== id || data[i - w] !== id || data[i + w] !== id
      );
      out[i] = rim ? color : ((color & 0xffffff) | alpha) >>> 0;
    }
  }
}

export function idAt(labels: Frame | null, x: number, y: number): number {
  if (!labels || x < 0 || y < 0 || x >= labels.w || y >= labels.h) return 0;
  return labels.data[Math.floor(y) * labels.w + Math.floor(x)];
}

/** The cell that a line crosses most, or 0. */
export function crossed(labels: Frame, a: number[], b: number[]): number {
  const n = Math.max(2, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * 2));
  const seen = new Map<number, number>();
  for (let k = 0; k <= n; k++) {
    const id = idAt(labels, a[0] + ((b[0] - a[0]) * k) / n, a[1] + ((b[1] - a[1]) * k) / n);
    if (id) seen.set(id, (seen.get(id) ?? 0) + 1);
  }
  return [...seen].sort((p, q) => q[1] - p[1])[0]?.[0] ?? 0;
}

/** A round length for the scale bar: about a sixth of the view. */
export function niceLength(target: number): number {
  const base = 10 ** Math.floor(Math.log10(target));
  return ([5, 2, 1].find((m) => m * base <= target) ?? 1) * base;
}
