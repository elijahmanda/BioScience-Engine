import { FolderOpen } from "lucide-react";
import { useState } from "react";
import { active, call, get } from "../api";
import { PathPicker } from "../parts/PathPicker";
import { Bar, count, Field, Problem, useApp, useLoad } from "../parts/ui";
import type { Card, Job, ProjectData, Settings } from "../types";
import { SettingsFile } from "./Setup";

interface Row { path: string; name: string; condition: string; on: boolean }

export default function Batch() {
  const { info, jobs, track, say } = useApp();
  const [picking, setPicking] = useState(false), [folder, setFolder] = useState(""), [rows, setRows] = useState<Row[]>([]);
  const [error, setError] = useState(""), [looking, setLooking] = useState(false);
  const [source, setSource] = useState("nuclei"), [config, setConfig] = useState<Settings>(info.presets[0].config);
  const [sent, setSent] = useState<string[]>([]);
  const projects = useLoad(() => get<Card[]>("projects"), "projects");
  const find = async (path: string) => {
    setFolder(path); setError(""); setLooking(true);
    try {
      const found = await get<Omit<Row, "on">[]>("batch/find", { path });
      setRows(found.map((r) => ({ ...r, on: true })));
      if (!found.length) setError("No movies there. A movie is a stack file, or a folder with one image per frame.");
    } catch (e) { setError((e as Error).message); setRows([]); }
    setLooking(false);
  };
  const choose = async (value: string) => {
    setSource(value);
    const preset = info.presets.find((p) => p.id === value);
    try { if (preset) setConfig(preset.config); else if (value) setConfig((await get<ProjectData>(`projects/${encodeURIComponent(value)}`)).config); } catch (e) { say((e as Error).message); }
  };
  const set = (i: number, part: Partial<Row>) => setRows((list) => list.map((r, k) => (k === i ? { ...r, ...part } : r)));
  const chosen = rows.filter((r) => r.on);
  const run = async () => {
    try {
      const r = await call<{ jobs: Job[]; problems: { path: string; error: string }[] }>("POST", "batch", { items: chosen.map(({ path, name, condition }) => ({ path, name, condition })), config });
      r.jobs.toReversed().forEach((j) => track(j, (d) => { if (d.state === "done") projects.reload(); }));
      setSent(r.jobs.map((j) => j.id));
      r.problems.forEach((q) => say(`${q.path}: ${q.error}`));
      setRows([]);
    } catch (e) { say((e as Error).message); }
  };
  const mine = sent.map((id) => jobs.find((j) => j.id === id)).filter((j) => j !== undefined);
  return (
    <div className="page">
      <div className="heading"><h1>Batch</h1></div>
      <p>Analyse many movies with the same settings. Sort them into one folder per condition, or list them in a CSV file with the columns movie, condition and name.</p>
      <div className="row"><button type="button" className={rows.length ? "" : "primary"} onClick={() => setPicking(true)}><FolderOpen />Choose a folder</button><code>{folder}</code>{looking && <span className="muted">Looking for movies</span>}</div>
      {error && <Problem>{error}</Problem>}
      {!!rows.length && (
        <>
          <div className="scroller"><table className="batch">
            <thead><tr><th><input type="checkbox" aria-label="All" checked={chosen.length === rows.length} onChange={(e) => setRows(rows.map((r) => ({ ...r, on: e.target.checked })))} /></th><th>Movie</th><th>Name</th><th>Condition</th></tr></thead>
            <tbody>{rows.map((r, i) => (
              <tr key={r.path}><td><input type="checkbox" aria-label={`Include ${r.name}`} checked={r.on} onChange={(e) => set(i, { on: e.target.checked })} /></td>
                <td><code>{r.path.replace(folder, "").replace(/^\//, "") || r.path}</code></td>
                <td><input aria-label="Name" value={r.name} onChange={(e) => set(i, { name: e.target.value })} /></td>
                <td><input aria-label="Condition" value={r.condition} onChange={(e) => set(i, { condition: e.target.value })} /></td></tr>
            ))}</tbody>
          </table></div>
          <Field label="Settings" hint="Best practice: tune them on one movie first, then use that project's settings here.">
            {(id) => <select id={id} value={source} onChange={(e) => choose(e.target.value)}>
              {!source && <option value="">From a file</option>}
              <optgroup label="Presets">{info.presets.map((p) => <option key={p.id} value={p.id}>{p.title}</option>)}</optgroup>
              {!!projects.value?.length && <optgroup label="Same as project">{projects.value.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</optgroup>}
            </select>}
          </Field>
          <SettingsFile config={config} onLoad={(c) => { setSource(""); setConfig(c); }} />
          <button type="button" className="primary big" disabled={!chosen.length} onClick={run}>Analyse {count(chosen.length, "movie")}</button>
        </>
      )}
      {!!mine.length && (
        <section><h2>{mine.some(active) ? `${mine.filter((j) => !active(j)).length} of ${mine.length} done` : "All done"}</h2>
          <ul className="queue">{mine.map((j) => (
            <li key={j.id}><b>{j.title}</b>{active(j) ? <><Bar share={j.share} label={j.title} /><span className="muted">{j.stage}</span></> : j.state === "done" ? <a href={`#/project/${encodeURIComponent(j.result.project!)}`}>Open</a> : <span className="bad">{j.error || "Cancelled"}</span>}</li>
          ))}</ul>
          {!mine.some(active) && <a className="button" href="#/compare">Compare conditions</a>}
        </section>
      )}
      {picking && <PathPicker mode="folder" onPick={find} onClose={() => setPicking(false)} />}
    </div>
  );
}
