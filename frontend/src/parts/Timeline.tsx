import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { CellEvent } from "../types";
import { clock } from "./ui";

export function Timeline(p: {
  frames: number; t: number; onChange(t: number): void; events?: CellEvent[]; interval: number | null; span?: [number, number];
}) {
  const { frames, t, onChange } = p;
  const [playing, setPlaying] = useState(false), [fps, setFps] = useState(8);
  const now = useRef(t);
  now.current = t;
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => onChange((now.current + 1) % frames), 1000 / fps);
    return () => clearInterval(timer);
  }, [playing, fps, frames, onChange]);
  if (frames < 2) return null;
  const place = (f: number) => `calc(9px + (100% - 18px) * ${f / (frames - 1)})`;
  return (
    <div className="timeline">
      <button type="button" className="icon" aria-label="Previous frame" title="Previous frame (←)" onClick={() => onChange(Math.max(0, t - 1))}><SkipBack /></button>
      <button type="button" className="icon play" data-play aria-label={playing ? "Pause" : "Play"} title="Play or pause (space)" onClick={() => setPlaying(!playing)}>{playing ? <Pause /> : <Play />}</button>
      <button type="button" className="icon" aria-label="Next frame" title="Next frame (→)" onClick={() => onChange(Math.min(frames - 1, t + 1))}><SkipForward /></button>
      <div className="track">
        {p.span && <i className="span" style={{ left: place(p.span[0]), width: `calc((100% - 18px) * ${(p.span[1] - p.span[0]) / (frames - 1)})` }} />}
        <input type="range" min={0} max={frames - 1} value={t} aria-label="Frame" aria-valuetext={`Frame ${t}`} onChange={(e) => onChange(Number(e.target.value))} />
        <div className="ticks" aria-hidden="true">
          {p.events?.map((e, i) => <i key={i} className={e.kind} style={{ left: place(e.frame) }} />)}
        </div>
      </div>
      <span className="when"><b>Frame {t}</b> of {frames - 1}{p.interval ? <><br /> <span>{clock(t * p.interval)}</span></> : null}</span>
      <label className="speed">Speed<select value={fps} onChange={(e) => setFps(Number(e.target.value))}>{[2, 4, 8, 15, 25].map((f) => <option key={f} value={f}>{f} fps</option>)}</select></label>
    </div>
  );
}
