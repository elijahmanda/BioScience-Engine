import { Download, Trash2 } from "lucide-react";
import { useState } from "react";
import { call, DEMO, get, url } from "../api";
import { Check, Dialog, Field, go, NumberBox, num, Problem, useApp, useLoad, words } from "../parts/ui";
import type { ProjectData } from "../types";
import { saveFile } from "./Setup";

interface EditLine { time: string; op: string; [k: string]: unknown }
interface EventScore { truth: number; found: number; correct: number }
interface Score { SEG: number; DET: number; TRA: number; LNK: number; division: EventScore; margin: number; truth: string }
const EXPLAIN: Record<string, string> = {
  SEG: "Outline overlap with the marked cells", DET: "Cells found, against cells marked",
  TRA: "Cells and links together", LNK: "Links from frame to frame",
};

export function Details({ id, data, onChange }: { id: string; data: ProjectData; onChange(d: ProjectData): void }) {
  const { info, say } = useApp();
  const base = `projects/${encodeURIComponent(id)}`;
  const [name, setName] = useState(data.card.name), [condition, setCondition] = useState(data.card.condition);
  const [px, setPx] = useState(data.movie.pixel_size_um), [dt, setDt] = useState(data.movie.frame_interval_s);
  const [sure, setSure] = useState(false), [checked, setChecked] = useState("");
  const dirty = name !== data.card.name || condition !== data.card.condition || px !== data.movie.pixel_size_um || dt !== data.movie.frame_interval_s;
  const save = async () => {
    try {
      onChange(await call<ProjectData>("PATCH", base, { name, condition, pixel_size_um: px, frame_interval_s: dt }));
      say("Saved", "good");
    } catch (e) { say((e as Error).message); }
  };
  const verify = async () => {
    setChecked("Checking");
    try { setChecked((await get<{ unchanged: boolean }>(`${base}/verify`)).unchanged ? "The movie file is unchanged since it was analysed." : "Warning: the movie file is not the one that was analysed."); } catch (e) { setChecked((e as Error).message); }
  };
  const again = new URLSearchParams({ path: data.movie_path, from: id, name: `${data.card.name} again` });
  return (
    <div className="page two">
      <section>
        <h2>Export</h2>
        <ul className="exports">
          {Object.entries(info.exports).map(([kind, text]) => (
            <li key={kind}>{DEMO ? <span className="muted">{text}</span> : <a href={url(`${base}/export/${kind}`)} download><Download />{text}</a>}</li>
          ))}
        </ul>
        {DEMO && <p className="muted">Exports are made by the installed app.</p>}
      </section>
      <section>
        <h2>Details</h2>
        <form onSubmit={(e) => { e.preventDefault(); save(); }}>
          <fieldset disabled={DEMO}>
            <Field label="Name">{(f) => <input id={f} required value={name} maxLength={120} onChange={(e) => setName(e.target.value)} />}</Field>
            <Field label="Condition">{(f) => <input id={f} value={condition} maxLength={120} onChange={(e) => setCondition(e.target.value)} />}</Field>
            <Field label="Pixel size">{(f) => <NumberBox id={f} unit="µm" placeholder="Not set" value={px} onChange={setPx} />}</Field>
            <Field label="Time between frames">{(f) => <NumberBox id={f} unit="s" placeholder="Not set" value={dt} onChange={setDt} />}</Field>
            <button type="submit" className="primary" disabled={!dirty || !name.trim()}>Save</button>
          </fieldset>
        </form>
      </section>
      <Accuracy base={base} data={data} />
      <section>
        <h2>How this was made</h2>
        <p>{data.methods_text}</p>
        <dl className="facts">
          <dt>Movie</dt><dd><code>{data.movie_path}</code></dd>
          <dt>Checksum</dt><dd><code>{data.movie.sha256.slice(0, 16)}…</code> {!DEMO && <button type="button" className="link" onClick={verify}>Check the file</button>} {checked}</dd>
          <dt>Project folder</dt><dd><code>{data.folder}</code></dd>
          <dt>Settings</dt><dd><code>{data.config_digest}</code> <button type="button" className="link" onClick={() => saveFile("settings.json", `${JSON.stringify(data.config, null, 2)}\n`)}>Save as a file</button></dd>
          <dt>Versions</dt><dd>{Object.entries(data.software).map(([k, v]) => `${k} ${v}`).join(", ")}</dd>
        </dl>
        {!DEMO && <a className="button" href={`#/new?${again}`}>Analyse again with other settings</a>}
        {!DEMO && <p className="muted">This makes a new project. Corrections in this one are kept.</p>}
      </section>
      <History base={base} edits={data.edit_index} />
      {!DEMO && (
        <section>
          <h2>Remove</h2>
          <button type="button" onClick={() => setSure(true)}><Trash2 />Remove this project</button>
          <p className="muted">It moves to the workspace's .trash folder. The original movie is not touched.</p>
        </section>
      )}
      {sure && (
        <Dialog title={`Remove ${data.card.name}?`} onClose={() => setSure(false)}>
          <p>The project and its {num(data.edit_index)} corrections move to <code>{info.workspace}/.trash</code>, from where you can put them back.</p>
          <footer className="row"><button type="button" onClick={() => setSure(false)}>Keep it</button>
            <button type="button" className="primary" onClick={async () => { try { await call("DELETE", base); go("/projects"); } catch (e) { say((e as Error).message); } }}>Remove</button></footer>
        </Dialog>
      )}
    </div>
  );
}

function Accuracy({ base, data }: { base: string; data: ProjectData }) {
  const [truth, setTruth] = useState(""), [margin, setMargin] = useState<number | null>(0), [own, setOwn] = useState(false);
  const [state, set] = useState<{ score?: Score; error?: string; busy?: boolean }>({});
  if (DEMO && !data.has_truth) return null;
  const run = async () => {
    set({ busy: true });
    try { set({ score: await get<Score>(`${base}/score`, own ? { truth, margin: margin ?? 0 } : {}) }); } catch (e) { set({ error: (e as Error).message }); }
  };
  const s = state.score;
  return (
    <section>
      <h2>Accuracy</h2>
      <p>{data.has_truth ? "This sample comes with known answers. The scores compare the project as it is now, corrections included." : "Compare with cells marked by hand, in the Cell Tracking Challenge folder layout."}</p>
      {!DEMO && data.has_truth && <Check label="Use other annotations" checked={own} onChange={setOwn} />}
      {(own || !data.has_truth) && <>
        <Field label="Folder with TRA and SEG">{(f) => <input id={f} value={truth} placeholder="/data/Fluo-C2DL-Huh7/01_GT" onChange={(e) => { setTruth(e.target.value); setOwn(true); }} />}</Field>
        <Field label="Unmarked margin at the edge">{(f) => <NumberBox id={f} unit="px" value={margin} onChange={setMargin} />}</Field></>}
      <button type="button" disabled={state.busy || (own && !truth.trim()) || (!own && !data.has_truth)} onClick={run}>{state.busy ? "Scoring" : "Score it"}</button>
      {state.error && <Problem>{state.error}</Problem>}
      {s && (
        <table className="score"><tbody>
          {(["SEG", "DET", "TRA", "LNK"] as const).map((k) => <tr key={k}><th>{k}</th><td className="n">{s[k].toFixed(3)}</td><td>{EXPLAIN[k]}</td></tr>)}
          <tr><th>Divisions</th><td className="n">{s.division.correct} of {s.division.truth}</td><td>{s.division.found} were reported</td></tr>
        </tbody></table>
      )}
      {s && <p className="muted">Cell Tracking Challenge measures; 1 is perfect.{s.margin ? ` Cells within ${s.margin} px of the edge are not counted, as the annotators left them out.` : ""}</p>}
    </section>
  );
}

function History({ base, edits }: { base: string; edits: number }) {
  const { value } = useLoad(() => get<EditLine[]>(`${base}/edits`), `${base} ${edits}`);
  return (
    <section>
      <h2>Corrections</h2>
      {!value?.length ? <p className="muted">Nothing has been changed by hand.</p> : (
        <ol className="history">{value.toReversed().slice(0, 100).map((e, i) => {
          const { time, op, ...rest } = e;
          return <li key={i}><b>{words(op)}</b> {Object.entries(rest).filter(([, v]) => v !== null && v !== "").map(([k, v]) => `${k} ${Array.isArray(v) ? v.join(", ") : v}`).join(", ")} <time dateTime={time}>{new Date(time).toLocaleString()}</time></li>;
        })}</ol>
      )}
    </section>
  );
}
