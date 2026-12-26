import { useMemo, useState } from "react";
import { get } from "../api";
import { Figure, Strip } from "../parts/charts";
import { Check, Field, Loading, Note, num, Problem, Segmented, useLoad, words } from "../parts/ui";
import type { Card, Comparison } from "../types";

const METRICS = ["mean_speed", "directionality", "persistence", "net_displacement", "mean_area", "mean_circularity", "mean_eccentricity", "duration", "cycle_time", "msd_exponent", "diffusion", "mean_net_c1"];
export const pValue = (p: number | null) => (p === null ? "–" : p < 0.001 ? "< 0.001" : p.toFixed(3));

export default function Compare() {
  const { value: cards, error } = useLoad(() => get<Card[]>("projects"), "projects");
  const [off, setOff] = useState<ReadonlySet<string>>(new Set()), [metric, setMetric] = useState("mean_speed"), [level, setLevel] = useState<"movie" | "cell">("movie");
  const groups = useMemo(() => {
    const out = new Map<string, Card[]>();
    for (const c of cards ?? []) out.set(c.condition, [...(out.get(c.condition) ?? []), c]);
    return [...out].sort(([a], [b]) => (a === "" ? 1 : b === "" ? -1 : a.localeCompare(b)));
  }, [cards]);
  const ids = (cards ?? []).filter((c) => !off.has(c.id)).map((c) => c.id).sort();
  const { value: r, error: why } = useLoad(async () => (ids.length ? get<Comparison>("compare", { ids, metric, level }) : null), `${ids.join()} ${metric} ${level}`);
  if (error) return <div className="page"><Problem>{error}</Problem></div>;
  if (!cards) return <Loading />;
  if (!cards.length) return <div className="page"><h1>Compare</h1><p>Analyse a few movies first and give each a condition, such as control or treated.</p></div>;
  const toggle = (id: string, on: boolean) => { const next = new Set(off); if (on) next.delete(id); else next.add(id); setOff(next); };
  const label = `${words(metric)}${r?.unit ? ` (${r.unit})` : ""}`;
  return (
    <div className="page split">
      <aside>
        <h1>Compare</h1>
        {groups.map(([name, list]) => (
          <fieldset key={name}><legend>{name || "No condition"}</legend>
            {list.map((c) => <Check key={c.id} label={c.name} checked={!off.has(c.id)} onChange={(v) => toggle(c.id, v)} />)}</fieldset>
        ))}
      </aside>
      <div>
        <div className="heading">
          <Field label="Measurement">{(id) => <select id={id} value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m} value={m}>{words(m)}</option>)}</select>}</Field>
          <Field label="One value per">{() => <Segmented<"movie" | "cell"> label="One value per" value={level} onChange={setLevel} options={[["movie", "Movie"], ["cell", "Cell"]]} />}</Field>
        </div>
        {why && <Problem>{why}</Problem>}
        {!ids.length && <p className="empty">Choose at least one project.</p>}
        {!r && !why && !!ids.length && <Loading what="Measuring" />}
        {r && (
          <>
            {r.warnings.map((w) => <Note key={w}>{w}</Note>)}
            <Figure title={`${words(metric)} by condition`} note={`Each dot is one ${level}. Lines: mean and standard deviation.`}>
              <Strip title={`${words(metric)} by condition`} yLabel={label} groups={r.groups.map((g) => ({
                name: g.condition, mean: g.mean, sd: g.sd,
                dots: level === "movie" ? g.movies.filter((m) => m.mean !== null).map((m) => ({ value: m.mean!, text: `${m.project}: ${num(m.mean, 4)}` }))
                  : g.movies.flatMap((m) => m.values.slice(0, 1500).map((v) => ({ value: v, text: `${m.project}: ${num(v, 4)}` }))),
              }))} />
            </Figure>
            <div className="scroller"><table>
              <thead><tr><th>Condition</th><th className="n">Movies</th><th className="n">Tracks</th><th className="n">Mean</th><th className="n">SD</th></tr></thead>
              <tbody>{r.groups.map((g) => <tr key={g.condition}><td>{g.condition}</td><td className="n">{g.n_movies}</td><td className="n">{num(g.n_cells)}</td><td className="n">{num(g.mean, 4)}</td><td className="n">{num(g.sd, 3)}</td></tr>)}</tbody>
            </table></div>
            {!!r.pairs.length && (
              <><h2>Differences</h2><div className="scroller"><table>
                <thead><tr><th>Between</th><th className="n">Difference</th><th className="n">Hedges g</th><th className="n">p</th><th className="n">Adjusted p</th></tr></thead>
                <tbody>{r.pairs.map((q) => <tr key={q.a + q.b}><td>{q.b} minus {q.a}</td><td className="n">{num(q.difference, 3)}</td><td className="n">{num(q.hedges_g, 3)}</td><td className="n">{pValue(q.p)}</td><td className="n">{pValue(q.p_adjusted)}</td></tr>)}</tbody>
              </table></div>
              <p className="muted">{r.test}.{r.overall ? ` All groups together, ${r.overall.test}: p ${pValue(r.overall.p)}.` : ""} Hedges g is the difference in standard deviations.</p></>
            )}
          </>
        )}
      </div>
    </div>
  );
}
