import { useMemo, useState } from "react";
import { get } from "../api";
import { Figure, Histogram, Lines, Spider } from "../parts/charts";
import { Field, Loading, Note, num, Problem, Segmented, useApp, useLoad, words } from "../parts/ui";
import type { Analysis, ProjectData, Table } from "../types";

const HISTOGRAMS = ["mean_speed", "directionality", "mean_area", "mean_circularity", "persistence", "msd_exponent", "duration", "cycle_time"];
type N = (number | null)[];

export function Results({ id, data, show }: { id: string; data: ProjectData; show(cell: number, frame?: number): void }) {
  const { info } = useApp();
  const { value: a, error, reload } = useLoad(() => get<Analysis>(`projects/${encodeURIComponent(id)}/analysis`), `${id} ${data.edit_index} ${data.movie.pixel_size_um} ${data.movie.frame_interval_s}`);
  const [metric, setMetric] = useState("mean_speed"), [least, setLeast] = useState(5);
  const spider = useMemo(() => {
    if (!a) return [];
    const by = new Map<number, [number, number][]>(), c = a.cells;
    (c.track_id as number[]).forEach((k, i) => by.set(k, [...(by.get(k) ?? []), [c.x[i] as number, c.y[i] as number]]));
    return [...by].filter(([, xy]) => xy.length >= 5).slice(0, 400)
      .map(([k, xy]) => ({ id: k, xy: xy.map(([x, y]) => [x - xy[0][0], y - xy[0][1]] as [number, number]) }));
  }, [a]);
  if (error) return <div className="page"><Problem retry={reload}>{error}</Problem></div>;
  if (!a) return <Loading what="Measuring every cell" />;
  if (!a.summary) return <div className="page"><p className="empty">There are no cells in this project.</p></div>;
  const s = a.summary, unit = (c: string) => a.units[c] ?? "", withUnit = (c: string) => words(c) + (unit(c) ? ` (${unit(c)})` : "");
  const long = (a.tracks.n_cells as number[]).map((n) => n >= least);
  const pick = (c: string) => (a.tracks[c] as N).filter((_, i) => long[i]);
  const extra = Object.keys(a.tracks).filter((c) => /^mean_(net|nuc)/.test(c));
  const rate = s.divisions_per_100_cell_hours, dead = s.deaths_per_100_cell_hours;
  const speed = a.length === "µm" && a.time === "min" ? [Number(s.median_speed) * 60, "µm/h"] : [s.median_speed, unit("mean_speed")];
  const tiles: [string, string, string?][] = [
    ["Tracks", num(s.tracks), `${num(s.cells_first)} cells in the first frame, ${num(s.cells_last)} in the last`],
    ["Median speed", `${num(speed[0])} ${speed[1]}`, "per track, start to end along its path"],
    ["Divisions", num(s.divisions), rate != null ? `${num(rate)} per 100 cell hours` : undefined],
    ["Deaths", num(s.deaths), dead != null ? `${num(dead)} per 100 cell hours` : undefined],
    ["Median area", `${num(s.median_area)} ${unit("mean_area")}`],
    ["Median directionality", num(s.median_directionality), "1 is a straight line"],
  ];
  const time = a.frames.time as number[], hours = a.time === "min" && time.at(-1)! > 180;
  const x = hours ? time.map((v) => v / 60) : time, xLabel = hours ? "Time (h)" : a.time === "min" ? "Time (min)" : "Frame";
  const sum = (v: N) => { let n = 0; return v.map((k) => (n += k ?? 0)); };
  return (
    <div className="page wide">
      {!data.card.calibrated && <Note>Pixel size or frame interval is not set, so some results are in pixels or frames. Set them under Details and export.</Note>}
      <dl className="tiles">{tiles.map(([k, v, more]) => <div key={k}><dt>{k}</dt><dd>{v}</dd>{more && <small>{more}</small>}</div>)}</dl>
      <div className="figures">
        <Figure title="Cells over time"><Lines title="Cells over time" x={x} series={[{ name: "Cells", values: a.frames.cells as N }]} xLabel={xLabel} yLabel="Cells" /></Figure>
        <Figure title="Divisions and deaths so far" legend={["Divisions", "Deaths"]}>
          <Lines title="Divisions and deaths so far" x={x} series={[{ name: "Divisions", values: sum(a.frames.divisions as N) }, { name: "Deaths", values: sum(a.frames.deaths as N) }]} xLabel={xLabel} yLabel="Events" />
        </Figure>
        <Figure title="Spread of one measurement" note={
          <span className="row">
            <select aria-label="Measurement" value={metric} onChange={(e) => setMetric(e.target.value)}>{[...HISTOGRAMS, ...extra].map((c) => <option key={c} value={c}>{words(c)}</option>)}</select>
            <label className="row">Tracks of at least <input type="number" min={1} max={data.card.frames} value={least} onChange={(e) => setLeast(Math.max(1, Number(e.target.value)))} /> frames</label>
          </span>}>
          <Histogram title={words(metric)} values={pick(metric)} xLabel={withUnit(metric)} />
        </Figure>
        <Figure title="Mean squared displacement" note="Band: standard error over tracks. A straight line means random movement; curving up means directed.">
          {(a.msd.lag?.length ?? 0) > 1 ? <Lines title="Mean squared displacement" x={a.msd.lag as number[]} xLabel={`Lag (${a.time})`} yLabel={`MSD (${a.length}²)`} dots
            series={[{ name: "MSD", values: a.msd.msd as N, low: (a.msd.msd as number[]).map((v, i) => v - ((a.msd.sem[i] as number) ?? 0)), high: (a.msd.msd as number[]).map((v, i) => v + ((a.msd.sem[i] as number) ?? 0)) }]} />
            : <p className="empty">Needs at least two tracks of eight frames.</p>}
        </Figure>
        <Figure title="Every path from one origin" note={`Up to 400 tracks of at least 5 frames, corrected for drift.`}><Spider title="Every path from one origin" tracks={spider} unit={a.length} onPick={(k) => show(k)} /></Figure>
        <Figure title="Mean speed over time"><Lines title="Mean speed over time" x={x} series={[{ name: "Speed", values: a.frames.mean_speed as N }]} xLabel={xLabel} yLabel={`Speed (${unit("mean_speed")})`} /></Figure>
      </div>
      <Tables a={a} label={withUnit} show={show} />
      <section><h2>Read this with the results</h2><ul className="plain">{info.cautions.map((c) => <li key={c}>{c}</li>)}</ul></section>
    </div>
  );
}

const MAIN: Record<string, string[]> = {
  tracks: ["track_id", "start", "end", "n_cells", "fate", "parent", "generation", "cell_class", "mean_speed", "directionality", "mean_area", "net_displacement"],
  events: ["kind", "frame", "track_id", "daughters", "confidence", "source"],
  frames: ["frame", "time", "cells", "coverage", "mean_speed", "divisions", "deaths"],
};

function Tables({ a, label, show }: { a: Analysis; label(c: string): string; show(cell: number, frame?: number): void }) {
  const [which, setWhich] = useState<"tracks" | "events" | "frames">("tracks"), [all, setAll] = useState(false);
  const [sort, setSort] = useState<{ by: string; up: boolean }>({ by: "", up: true }), [page, setPage] = useState(0);
  const table: Table = a[which], columns = all ? Object.keys(table) : MAIN[which].filter((c) => c in table);
  const n = Object.values(table)[0]?.length ?? 0;
  const order = useMemo(() => {
    const rows = Array.from({ length: n }, (_, i) => i), v = table[sort.by];
    if (!v) return rows;
    return rows.sort((p, q) => {
      if (v[p] === null || v[q] === null) return Number(v[p] === null) - Number(v[q] === null); // empty always last
      return (typeof v[p] === "number" ? (v[p] as number) - (v[q] as number) : String(v[p]).localeCompare(String(v[q]))) * (sort.up ? 1 : -1);
    });
  }, [table, sort, n]);
  const PAGE = 50, pages = Math.max(1, Math.ceil(n / PAGE)), at = Math.min(page, pages - 1);
  return (
    <section>
      <div className="heading">
        <h2>Tables</h2>
        <Segmented label="Table" value={which} onChange={(v) => { setWhich(v); setPage(0); setSort({ by: "", up: true }); }} options={[["tracks", "Tracks"], ["events", "Events"], ["frames", "Frames"]]} />
        {which === "tracks" && <Field label="Columns">{(id) => <select id={id} value={String(all)} onChange={(e) => setAll(e.target.value === "true")}><option value="false">Main</option><option value="true">All</option></select>}</Field>}
      </div>
      <div className="scroller" tabIndex={0} role="region" aria-label={`${words(which)} table`}>
        <table>
          <thead><tr>{columns.map((c) => (
            <th key={c} aria-sort={sort.by === c ? (sort.up ? "ascending" : "descending") : undefined}>
              <button type="button" onClick={() => setSort({ by: c, up: sort.by === c ? !sort.up : true })}>{label(c)}{sort.by === c ? (sort.up ? " ↑" : " ↓") : ""}</button></th>
          ))}</tr></thead>
          <tbody>{order.slice(at * PAGE, (at + 1) * PAGE).map((i) => (
            <tr key={i}>{columns.map((c) => {
              const v = table[c][i];
              return <td key={c} className={typeof v === "number" ? "n" : ""}>{c === "track_id" ? <button type="button" className="link" onClick={() => show(v as number, which === "events" ? (table.frame[i] as number) : undefined)}>{v}</button> : c === "parent" && !v ? "–" : num(v)}</td>;
            })}</tr>
          ))}</tbody>
        </table>
        {!n && <p className="empty">Nothing here.</p>}
      </div>
      {pages > 1 && <div className="row"><button type="button" disabled={!at} onClick={() => setPage(at - 1)}>Previous</button><span>Page {at + 1} of {pages}</span><button type="button" disabled={at === pages - 1} onClick={() => setPage(at + 1)}>Next</button></div>}
    </section>
  );
}
