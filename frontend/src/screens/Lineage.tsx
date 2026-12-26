import { useMemo, useState } from "react";
import { Check, num, useApp } from "../parts/ui";
import { ticks } from "../parts/charts";
import type { ProjectData } from "../types";
import { css, idColor } from "../viewer/render";
import { saveFile } from "./Setup";

const ROW = 22, LEFT = 20, TOP = 34;

export function Lineage({ data, selected, show }: { data: ProjectData; selected: ReadonlySet<number>; show(cell: number, frame?: number): void }) {
  const { say } = useApp();
  const [families, setFamilies] = useState(true), [zoom, setZoom] = useState(1);
  const mothers = useMemo(() => new Set(data.lineage.filter((r) => r.parent).map((r) => r.root)), [data.lineage]);
  const all = !families || !mothers.size;
  const rows = useMemo(() => data.lineage.filter((r) => all || mothers.has(r.root)), [data.lineage, mothers, all]);
  const step = Math.max(6, Math.min(26, 1000 / data.card.frames)) * zoom;
  const W = LEFT + data.card.frames * step + 90, H = TOP + (Math.max(0, ...rows.map((r) => r.y)) + 1) * ROW + 10;
  const x = (f: number) => LEFT + f * step, y = (v: number) => TOP + v * ROW + ROW / 2;
  const at = new Map(rows.map((r) => [r.id, r]));
  const dt = data.movie.frame_interval_s, per = dt ? dt / 3600 : 1;
  return (
    <div className="page wide">
      <div className="heading">
        <h2>Lineage</h2>
        <Check label="Only families that divide" checked={!all} onChange={setFamilies} />
        <label className="row slim">Width<input type="range" min={0.5} max={4} step={0.1} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} /></label>
        <button type="button" onClick={() => {
          const svg = document.querySelector("#lineage")!.cloneNode(true) as SVGElement;
          svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
          svg.setAttribute("style", "font:12px sans-serif;background:#fff;--line:#ddd;--ink:#191c1b;--muted:#555;--panel:#fff");
          saveFile(`${data.card.name}-lineage.svg`, svg.outerHTML, "image/svg+xml");
          say("Saved the lineage tree", "good");
        }}>Save as SVG</button>
      </div>
      <p className="muted">Each line is a cell over time. It forks where the cell divides and ends in a cross where it dies. Click a line to see the cell in the movie.</p>
      {!mothers.size && <p>No divisions were found in this movie, so every track is shown.</p>}
      <div className="scroller" tabIndex={0} role="region" aria-label="Lineage tree">
        <svg id="lineage" width={W} height={H} role="group" aria-label={`Lineage of ${rows.length} tracks`}>
          {ticks(0, (data.card.frames - 1) * per, Math.max(4, (data.card.frames * step) / 110)).filter((v) => dt || Number.isInteger(v)).map((v) => [v / per, v]).map(([f, v]) => (
            <g key={f}><line x1={x(f)} x2={x(f)} y1={TOP - 8} y2={H} stroke="var(--line)" /><text x={x(f)} y={14} textAnchor="middle" fill="var(--muted)">{dt ? `${num(v)} h` : v}</text></g>
          ))}
          {rows.map((r) => {
            const mother = at.get(r.parent), color = css(idColor(r.root));
            const go = () => show(r.id);
            return (
              <g key={r.id} className="branch" role="button" tabIndex={0} aria-label={`Cell ${r.id}, frames ${r.start} to ${r.end}${r.parent ? `, daughter of ${r.parent}` : ""}${r.died ? ", dies" : ""}`}
                data-on={selected.has(r.id) || undefined} onClick={go} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } }}>
                <rect x={x(r.start) - 4} y={y(r.y) - ROW / 2} width={Math.max(8, x(r.end + 1) - x(r.start) + 34)} height={ROW} fill="transparent" />
                {mother && <path d={`M${x(mother.end + 1)} ${y(mother.y)}L${x(r.start)} ${y(r.y)}`} stroke={color} strokeWidth={2.5} fill="none" />}
                <line x1={x(r.start)} x2={x(r.end + 1)} y1={y(r.y)} y2={y(r.y)} stroke={color} strokeWidth={selected.has(r.id) ? 7 : 4} strokeLinecap="round" />
                {r.died && <path d={`M${x(r.end + 1) - 5} ${y(r.y) - 5}l10 10m0 -10l-10 10`} stroke="var(--ink)" strokeWidth={2.5} />}
                <text x={x(r.end + 1) + 9} y={y(r.y) + 4} fill="var(--ink)">{r.id}{r.cell_class ? ` ${r.cell_class}` : ""}</text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
