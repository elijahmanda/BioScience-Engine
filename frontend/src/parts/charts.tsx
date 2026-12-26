import { type ReactNode, useEffect, useRef, useState } from "react";
import { num } from "./ui";

/** Charts drawn at their real pixel size, so text and lines stay crisp. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, set] = useState(0);
  useEffect(() => {
    const watch = new ResizeObserver(([e]) => set(Math.floor(e.contentRect.width)));
    watch.observe(ref.current!);
    return () => watch.disconnect();
  }, []);
  return [ref, width] as const;
}

export function ticks(low: number, high: number, about = 5): number[] {
  if (!(high > low)) return [low];
  const raw = (high - low) / about, base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((s) => (high - low) / s <= about + 0.5)!;
  const out = [];
  for (let v = Math.ceil(low / step - 1e-9) * step; v <= high + step * 1e-6; v += step) out.push(Math.abs(v) < step / 1e6 ? 0 : v);
  return out;
}

const PAD = { l: 48, r: 14, t: 10, b: 36 };
export const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)"];

function Frame(p: {
  title: string; note?: ReactNode; width: number; height: number; x: [number, number]; y: [number, number];
  xLabel: string; yLabel: string; children: (sx: (v: number) => number, sy: (v: number) => number) => ReactNode;
  xTicks?: { at: number; text: string }[];
}) {
  const { width: W, height: H } = p;
  const sx = (v: number) => PAD.l + ((v - p.x[0]) / (p.x[1] - p.x[0] || 1)) * (W - PAD.l - PAD.r);
  const sy = (v: number) => H - PAD.b - ((v - p.y[0]) / (p.y[1] - p.y[0] || 1)) * (H - PAD.t - PAD.b);
  const xt = p.xTicks ?? ticks(p.x[0], p.x[1], Math.max(3, W / 90)).map((v) => ({ at: v, text: num(v, 4) }));
  return (
    <svg width={W} height={H} role="img" aria-label={p.title}>
      {ticks(p.y[0], p.y[1], 4).map((v) => (
        <g key={v}><line x1={PAD.l} x2={W - PAD.r} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={PAD.l - 7} y={sy(v) + 4} textAnchor="end">{num(v, 3)}</text></g>
      ))}
      {xt.map((k) => <text key={k.at} x={sx(k.at)} y={H - PAD.b + 17} textAnchor="middle">{k.text}</text>)}
      <text x={(PAD.l + W - PAD.r) / 2} y={H - 3} textAnchor="middle" className="axis">{p.xLabel}</text>
      {H > 150 && <text transform={`translate(11 ${(PAD.t + H - PAD.b) / 2}) rotate(-90)`} textAnchor="middle" className="axis">{p.yLabel}</text>}
      {p.children(sx, sy)}
    </svg>
  );
}

export function Figure({ title, note, children, legend }: { title: string; note?: ReactNode; children: ReactNode; legend?: string[] }) {
  return (
    <figure className="chart">
      <figcaption><h3>{title}</h3>{note && <p>{note}</p>}
        {legend && legend.length > 1 && <ul className="legend">{legend.map((l, i) => <li key={l}><i style={{ background: SERIES[i] }} />{l}</li>)}</ul>}
      </figcaption>
      {children}
    </figure>
  );
}

function Tip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  return <div className="tip" style={{ top: y, ...(x > width / 2 ? { right: width - x + 12 } : { left: x + 12 }) }}>{children}</div>;
}

const reach = (values: (number | null)[], zero = true): [number, number] => {
  const v = values.filter((n): n is number => n !== null && Number.isFinite(n));
  if (!v.length) return [0, 1];
  const low = zero ? Math.min(0, ...v) : Math.min(...v), high = Math.max(...v);
  const room = (high - low || Math.abs(high) || 1) * 0.06;
  return [zero && low === 0 ? 0 : low - room, high + room];
};

export function Lines(p: {
  title: string; x: number[]; series: { name: string; values: (number | null)[]; low?: (number | null)[]; high?: (number | null)[] }[];
  xLabel: string; yLabel: string; height?: number; at?: number; onPick?(index: number): void; zero?: boolean; dots?: boolean;
}) {
  const [ref, W] = useWidth(), [hover, setHover] = useState<number | null>(null);
  const H = p.height ?? 220;
  const xr: [number, number] = [p.x[0] ?? 0, p.x[p.x.length - 1] ?? 1];
  const yr = reach(p.series.flatMap((s) => [...s.values, ...(s.high ?? [])]), p.zero ?? true);
  const nearest = (px: number) => {
    const v = xr[0] + ((px - PAD.l) / (W - PAD.l - PAD.r)) * (xr[1] - xr[0]);
    return p.x.reduce((best, a, i) => (Math.abs(a - v) < Math.abs(p.x[best] - v) ? i : best), 0);
  };
  return (
    <div ref={ref} className="plot" style={{ height: H }}
      onPointerMove={(e) => setHover(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))}
      onPointerLeave={() => setHover(null)} data-pick={p.onPick ? "" : undefined}
      onClick={(e) => p.onPick?.(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))}>
      {W > 0 && p.x.length > 0 && (
        <Frame title={p.title} width={W} height={H} x={xr} y={yr} xLabel={p.xLabel} yLabel={p.yLabel}>
          {(sx, sy) => (
            <>
              {p.series.map((s, k) => {
                const seg: string[] = [];
                s.values.forEach((v, i) => { if (v !== null) seg.push(`${s.values[i - 1] == null ? "M" : "L"}${sx(p.x[i]).toFixed(1)} ${sy(v).toFixed(1)}`); });
                const ok = p.x.map((_, i) => i).filter((i) => s.low?.[i] != null && s.high?.[i] != null);
                return (
                  <g key={s.name}>
                    {ok.length > 1 && <path fill={SERIES[k]} opacity={0.18}
                      d={`M${ok.map((i) => `${sx(p.x[i])} ${sy(s.high![i]!)}`).join("L")}L${ok.toReversed().map((i) => `${sx(p.x[i])} ${sy(s.low![i]!)}`).join("L")}Z`} />}
                    <path d={seg.join("")} fill="none" stroke={SERIES[k]} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                    {p.dots && s.values.map((v, i) => v !== null && <circle key={i} cx={sx(p.x[i])} cy={sy(v)} r={3} fill={SERIES[k]} />)}
                  </g>
                );
              })}
              {p.at !== undefined && p.x[p.at] !== undefined && <line className="now" x1={sx(p.x[p.at])} x2={sx(p.x[p.at])} y1={PAD.t} y2={H - PAD.b} />}
              {hover !== null && <line className="cross" x1={sx(p.x[hover])} x2={sx(p.x[hover])} y1={PAD.t} y2={H - PAD.b} />}
              {hover !== null && p.series.map((s, k) => s.values[hover] != null &&
                <circle key={s.name} cx={sx(p.x[hover])} cy={sy(s.values[hover]!)} r={4.5} fill={SERIES[k]} stroke="var(--panel)" strokeWidth={2} />)}
            </>
          )}
        </Frame>
      )}
      {hover !== null && W > 0 && (
        <Tip x={PAD.l + ((p.x[hover] - xr[0]) / (xr[1] - xr[0] || 1)) * (W - PAD.l - PAD.r)} y={8} width={W}>
          <b>{p.xLabel} {num(p.x[hover], 4)}</b>
          {p.series.map((s, k) => <span key={s.name}><i style={{ background: SERIES[k] }} />{p.series.length > 1 ? s.name : p.yLabel}: {num(s.values[hover], 4)}</span>)}
        </Tip>
      )}
    </div>
  );
}

export function histogram(values: number[], bins?: number): { from: number; to: number; n: number }[] {
  if (!values.length) return [];
  const low = Math.min(...values), high = Math.max(...values);
  if (low === high) return [{ from: low, to: high, n: values.length }];
  const edges = ticks(low, high, bins ?? Math.min(24, Math.max(6, Math.ceil(Math.sqrt(values.length)))));
  const step = edges.length > 1 ? edges[1] - edges[0] : high - low;
  const first = Math.floor(low / step + 1e-9) * step, n = Math.floor((high - first) / step + 1e-9) + 1;
  const out = Array.from({ length: n }, (_, i) => ({ from: first + i * step, to: first + (i + 1) * step, n: 0 }));
  for (const v of values) out[Math.min(n - 1, Math.floor((v - first) / step + 1e-9))].n++;
  return out;
}

export function Histogram(p: { title: string; values: (number | null)[]; xLabel: string; yLabel?: string; height?: number }) {
  const [ref, W] = useWidth(), [hover, setHover] = useState<number | null>(null);
  const values = p.values.filter((v): v is number => v !== null), bars = histogram(values), H = p.height ?? 220;
  if (!values.length) return <p className="empty">Nothing measured yet.</p>;
  const xr: [number, number] = [bars[0].from, bars[bars.length - 1].to], yr: [number, number] = [0, Math.max(...bars.map((b) => b.n)) * 1.06];
  const median = values.toSorted((a, b) => a - b)[values.length >> 1];
  let tip: [number, number] = [0, 0];
  return (
    <div ref={ref} className="plot" style={{ height: H }} onPointerLeave={() => setHover(null)}>
      {W > 0 && (
        <Frame title={p.title} width={W} height={H} x={xr[0] === xr[1] ? [xr[0] - 1, xr[1] + 1] : xr} y={yr} xLabel={p.xLabel} yLabel={p.yLabel ?? "Tracks"}>
          {(sx, sy) => {
            if (hover !== null) tip = [sx((bars[hover].from + bars[hover].to) / 2), sy(bars[hover].n)];
            return (
              <>
                {bars.map((b, i) => {
                  const x0 = sx(b.from) + 1, wide = Math.max(3, sx(b.to) - sx(b.from) - 2), y = sy(b.n), r = Math.min(4, wide / 2, sy(0) - y);
                  return (
                    <g key={b.from} onPointerEnter={() => setHover(i)}>
                      <rect x={x0} y={PAD.t} width={wide} height={H - PAD.t - PAD.b} fill="transparent" />
                      {b.n > 0 && <path fill={SERIES[0]} opacity={hover === null || hover === i ? 1 : 0.55}
                        d={`M${x0} ${sy(0)}V${y + r}q0 ${-r} ${r} ${-r}h${wide - 2 * r}q${r} 0 ${r} ${r}V${sy(0)}Z`} />}
                    </g>
                  );
                })}
                <line className="now" x1={sx(median)} x2={sx(median)} y1={PAD.t} y2={H - PAD.b} />
                <text x={sx(median) + (sx(median) > W * 0.7 ? -5 : 5)} y={PAD.t + 10} textAnchor={sx(median) > W * 0.7 ? "end" : "start"} className="direct">median {num(median)}</text>
              </>
            );
          }}
        </Frame>
      )}
      {hover !== null && <Tip x={tip[0]} y={Math.min(tip[1], H - 70)} width={W}><b>{num(bars[hover].from)} to {num(bars[hover].to)}</b><span>{bars[hover].n} {p.yLabel?.toLowerCase() ?? "tracks"}</span></Tip>}
    </div>
  );
}

/** Every track moved to start at the same point: shows speed and direction at a glance. */
export function Spider(p: { title: string; tracks: { id: number; xy: [number, number][] }[]; unit: string; onPick(id: number): void }) {
  const [ref, W] = useWidth(), [hover, setHover] = useState<number | null>(null);
  const H = 300, S = Math.min(W, H);
  const far = Math.max(1e-6, ...p.tracks.flatMap((t) => t.xy.flat().map(Math.abs))) * 1.05;
  const k = (S / 2 - 18) / far, rings = ticks(0, far, 3).filter((r) => r > 0);
  return (
    <div ref={ref} className="plot" style={{ height: H }} onPointerLeave={() => setHover(null)}>
      {W > 0 && (
        <svg width={W} height={H} role="img" aria-label={p.title}>
          <g transform={`translate(${W / 2} ${H / 2})`}>
            {rings.map((r) => <g key={r}><circle r={r * k} className="grid" fill="none" /><text x={3} y={-r * k - 3}>{num(r)} {p.unit}</text></g>)}
            {p.tracks.map((t) => {
              const d = `M${t.xy.map(([x, y]) => `${(x * k).toFixed(1)} ${(y * k).toFixed(1)}`).join("L")}`;
              return (
                <g key={t.id} onPointerEnter={() => setHover(t.id)} onClick={() => p.onPick(t.id)} style={{ cursor: "pointer" }}>
                  <path d={d} fill="none" stroke="transparent" strokeWidth={9} />
                  <path d={d} fill="none" stroke={SERIES[0]} strokeWidth={hover === t.id ? 3 : 1.4} opacity={hover === null || hover === t.id ? 0.85 : 0.2} strokeLinejoin="round" />
                </g>
              );
            })}
          </g>
        </svg>
      )}
      {hover !== null && <Tip x={12} y={8} width={W}><b>Track {hover}</b><span>Click to see it in the movie</span></Tip>}
    </div>
  );
}

/** One dot per movie or cell, with the mean and SD of each group. */
export function Strip(p: { title: string; groups: { name: string; dots: { value: number; text: string }[]; mean: number | null; sd: number | null }[]; yLabel: string }) {
  const [ref, W] = useWidth(), [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);
  const crowded = p.groups.some((g) => g.dots.length > 60); // one dot size for the whole figure
  const H = 320, yr = reach(p.groups.flatMap((g) => [...g.dots.map((d) => d.value), g.mean !== null && g.sd !== null ? g.mean + g.sd : null]));
  return (
    <div ref={ref} className="plot" style={{ height: H }} onPointerLeave={() => setHover(null)}>
      {W > 0 && (
        <Frame title={p.title} width={W} height={H} x={[-0.5, p.groups.length - 0.5]} y={yr} xLabel="Condition" yLabel={p.yLabel}
          xTicks={p.groups.map((g, i) => ({ at: i, text: g.name.length > 22 ? `${g.name.slice(0, 21)}…` : g.name }))}>
          {(sx, sy) => p.groups.map((g, i) => {
            const room = Math.min(90, (sx(1) - sx(0)) * 0.3);
            return (
              <g key={g.name}>
                {g.dots.map((d, k) => {
                  const x = sx(i) + (g.dots.length > 1 ? (((k * 0.618) % 1) - 0.5) * 2 * room * Math.min(1, g.dots.length / 12) : 0);
                  return <circle key={k} cx={x} cy={sy(d.value)} r={crowded ? 3 : 5.5} fill={SERIES[0]} opacity={crowded ? 0.45 : 0.9}
                    stroke="var(--panel)" strokeWidth={crowded ? 0 : 2} onPointerEnter={() => setHover({ x, y: sy(d.value), text: d.text })} />;
                })}
                {g.mean !== null && <line x1={sx(i) - room} x2={sx(i) + room} y1={sy(g.mean)} y2={sy(g.mean)} className="mean" />}
                {g.mean !== null && g.sd !== null && <line x1={sx(i)} x2={sx(i)} y1={sy(g.mean - g.sd)} y2={sy(g.mean + g.sd)} className="mean" />}
              </g>
            );
          })}
        </Frame>
      )}
      {hover && <Tip x={hover.x} y={Math.min(hover.y, H - 60)} width={W}><span>{hover.text}</span></Tip>}
    </div>
  );
}
