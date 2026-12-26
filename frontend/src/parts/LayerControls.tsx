import { Eye, EyeOff } from "lucide-react";
import type { ChannelView } from "../viewer/render";

/** Brightness, colour and visibility of each channel. Changes the view only, never the data. */
export function Channels({ views, bounds, onChange }: { views: ChannelView[]; bounds: number[]; onChange(v: ChannelView[]): void }) {
  const set = (i: number, part: Partial<ChannelView>) => onChange(views.map((v, k) => (k === i ? { ...v, ...part } : v)));
  return (
    <div className="channels">
      {views.map((v, i) => {
        const top = bounds[i];
        return (
          <fieldset key={i}>
            <legend>
              <button type="button" className="icon" aria-pressed={v.on} aria-label={`Show ${v.name}`} onClick={() => set(i, { on: !v.on })}>{v.on ? <Eye /> : <EyeOff />}</button>
              <input type="color" value={v.color} aria-label={`Colour of ${v.name}`} onChange={(e) => set(i, { color: e.target.value })} />{v.name}
            </legend>
            <label>Black<input type="range" min={0} max={top} step={top / 500} value={v.low} onChange={(e) => set(i, { low: Math.min(Number(e.target.value), v.high - top / 500) })} /></label>
            <label>White<input type="range" min={0} max={top} step={top / 500} value={v.high} onChange={(e) => set(i, { high: Math.max(Number(e.target.value), v.low + top / 500) })} /></label>
            <label>Gamma<input type="range" min={0.3} max={2} step={0.05} value={v.gamma} onChange={(e) => set(i, { gamma: Number(e.target.value) })} /></label>
          </fieldset>
        );
      })}
    </div>
  );
}
