import { FlaskConical, Plus, Search } from "lucide-react";
import { useState } from "react";
import { active, call, DEMO, get, recorded, url } from "../api";
import { ago, Bar, count, go, Loading, Problem, useApp, useLoad } from "../parts/ui";
import type { Card, Job, Sample } from "../types";

export const openSample = (s: Sample, movie: string) => {
  const q = new URLSearchParams({ path: movie, preset: s.preset, name: s.movies.length > 1 ? `${s.id} ${movie.split("/").pop()}` : s.title.replace(/^.*?: /, "") });
  if (s.pixel_size_um) q.set("px", String(s.pixel_size_um));
  if (s.frame_interval_s) q.set("dt", String(s.frame_interval_s));
  go(`/new?${q}`);
};

export function Home() {
  const { info } = useApp();
  const { value: cards, error, reload } = useLoad(() => get<Card[]>("projects"), "projects");
  const [find, setFind] = useState("");
  const shown = cards?.filter((c) => `${c.name} ${c.condition}`.toLowerCase().includes(find.toLowerCase()));
  return (
    <div className="page">
      <div className="heading">
        <h1>Projects</h1>
        {!!cards?.length && <label className="search"><Search /><input value={find} onChange={(e) => setFind(e.target.value)} placeholder="Find by name or condition" aria-label="Find a project" /></label>}
        {!DEMO && <a className="button primary" href="#/new"><Plus />New analysis</a>}
      </div>
      {error && <Problem retry={reload}>{error}</Problem>}
      {!cards && !error && <Loading />}
      {cards && !cards.length && (
        <section className="welcome">
          <h2>Start with a movie</h2>
          <p>Open a time-lapse of fluorescent cells and get outlines, tracks, divisions and motility. You can correct anything by hand afterwards.</p>
          <p>Your images stay on this computer. Projects are kept in <code>{info.workspace}</code>.</p>
          <a className="button primary" href="#/new">Open a movie</a>
        </section>
      )}
      {!!shown?.length && (
        <ul className="cards">
          {shown.map((c) => {
            const thumb = url(`projects/${encodeURIComponent(c.id)}/thumb`, { v: c.modified });
            return (
              <li key={c.id}>
                <a href={`#/project/${encodeURIComponent(c.id)}`}>
                  <span className="thumb"><img src={DEMO ? recorded(url(`projects/${c.id}/thumb`), "png") : thumb} alt="" loading="lazy" /></span>
                  <span className="what"><b>{c.name}</b>{c.condition && <span className="tag">{c.condition}</span>}</span>
                  <span className="facts">{count(c.tracks, "track")}, {count(c.divisions, "division")}, {count(c.deaths, "death")}</span>
                  <span className="muted">{count(c.frames, "frame")}{c.edits ? `, ${count(c.edits, "edit")}` : ""}, {ago(c.modified)}</span>
                </a>
              </li>
            );
          })}
        </ul>
      )}
      {cards && !!cards.length && !shown?.length && <p className="empty">No project matches “{find}”.</p>}
      {!DEMO && <Samples />}
    </div>
  );
}

export function Samples() {
  const { jobs, track, say } = useApp();
  const { value, reload } = useLoad(() => get<Sample[]>("samples"), "samples");
  if (!value) return null;
  const fetchIt = async (s: Sample) => {
    try {
      track(await call<Job>("POST", `samples/${s.id}`), (job) => {
        reload();
        if (job.state === "failed") say(s.real ? `${s.title}: download failed. ${job.error}` : job.error);
        if (job.state === "done" && job.result.movies?.length === 1) openSample({ ...s, movies: job.result.movies }, job.result.movies[0]);
      });
    } catch (e) { say((e as Error).message); }
  };
  return (
    <section className="samples">
      <h2><FlaskConical />Sample movies</h2>
      <p className="muted">Try these first. Each comes with known answers, so you can check how accurate the result is.</p>
      <ul>
        {value.map((s) => {
          const job = jobs.find((j) => j.kind === "sample" && j.title === s.title && active(j));
          return (
            <li key={s.id}>
              <div><b>{s.title}</b><p>{s.description}</p><details><summary>Source and terms</summary><p>{s.credit}. {s.terms}.</p></details></div>
              <div className="act">
                {job ? <Bar share={job.share} label={s.title} />
                  : s.movies.length ? s.movies.map((m) => <button type="button" key={m} onClick={() => openSample(s, m)}>{s.movies.length > 1 ? `Open ${m.split("/").pop()}` : "Open"}</button>)
                  : <button type="button" onClick={() => fetchIt(s)}>{s.real ? "Download" : "Generate"}</button>}
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
