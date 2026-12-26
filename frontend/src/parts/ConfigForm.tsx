import type { Info, Json, Method, Schema, Settings } from "../types";
import { Check, Field, NumberBox, Slider, words } from "./ui";

const SECTIONS: [string, string][] = [
  ["preprocess", "Image preparation"], ["segmentation", "Finding cells"],
  ["tracking", "Following cells"], ["events", "Divisions and deaths"],
];
const NAMES: Record<string, string> = {
  z_slice: "Z slice", background_radius_px: "Background radius", denoise_sigma_px: "Denoise strength",
  drift_correction: "Correct stage drift", bleach_correction: "Correct bleaching", diameter_px: "Nucleus diameter",
  min_area_px: "Smallest area", max_area_px: "Largest area", split: "Splitting", seeds: "Nuclei found by",
  exclude_border: "Drop cells at the edge", accept_noncommercial_weights: "I may use non-commercial weights",
  max_distance_px: "Largest step per frame", max_gap: "Longest gap", repair_merges: "Repair short merges",
  divisions: "Look for divisions", min_track_length: "Shortest track", window: "Solver window",
  detect_death: "Look for cell death", min_confidence: "Least confidence",
};
const UNITS: Record<string, string> = { max_gap: "frames", min_track_length: "frames", window: "frames", min_area_px: "px²", max_area_px: "px²" };
const CHOICES: Record<string, string> = {
  max: "Brightest (maximum)", mean: "Average", slice: "One slice", none: "None", gaussian: "Gaussian", median: "Median",
  classical: "Classical", stardist: "StarDist (deep learning)", global: "Global optimiser", lap: "Frame to frame (LAP)",
};

export function change(config: Settings, section: string, values: Settings): Settings {
  return { ...config, [section]: { ...(config[section] as Settings), ...values } };
}
export const read = (config: Settings, section: string, name: string) => (config[section] as Settings | undefined)?.[name] ?? null;

function One(p: { name: string; schema: Schema; value: Json; methods: Method[]; channels: string[]; onChange(v: Json): void }) {
  const { name, value, onChange } = p;
  const optional = p.schema.anyOf?.some((s) => s.type === "null") ?? false;
  const s = { ...p.schema, ...p.schema.anyOf?.find((o) => o.type !== "null") };
  const label = NAMES[name] ?? words(name);
  if (name === "channel" || name === "seed_channel") {
    return (
      <Field label={name === "channel" ? "Channel to segment" : "Nucleus channel"} hint={optional && p.schema.description}>
        {(id) => (
          <select id={id} value={String(value ?? "")} onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}>
            {optional && <option value="">Same channel</option>}
            {p.channels.map((c, i) => <option key={i} value={i}>{c}</option>)}
          </select>
        )}
      </Field>
    );
  }
  if (name === "method" && !s.enum) {
    const chosen = p.methods.find((m) => m.name === value);
    return (
      <Field label="Method" hint={chosen && `${chosen.description} Code ${chosen.code_licence}, weights ${chosen.weights_licence}.`}>
        {(id) => (
          <select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>
            {p.methods.map((m) => <option key={m.name} value={m.name}>{m.title}{m.ready ? "" : " (not installed)"}</option>)}
          </select>
        )}
      </Field>
    );
  }
  if (s.enum) {
    return (
      <Field label={label} hint={p.schema.description}>
        {(id) => <select id={id} value={String(value)} onChange={(e) => onChange(e.target.value)}>{s.enum!.map((v) => <option key={v} value={v}>{CHOICES[v] ?? v}</option>)}</select>}
      </Field>
    );
  }
  if (s.type === "boolean") {
    return <div className="field"><Check label={label} checked={Boolean(value)} onChange={onChange} />{p.schema.description && <small>{p.schema.description}</small>}</div>;
  }
  if (s.minimum === 0 && s.maximum === 1) {
    return <Slider label={label} hint={p.schema.description} value={Number(value)} min={0} max={1} step={0.05} show={Number(value).toFixed(2)} onChange={onChange} />;
  }
  return (
    <Field label={label} hint={p.schema.description}>
      {(id) => <NumberBox id={id} value={value as number | null} unit={UNITS[name] ?? (name.endsWith("_px") ? "px" : undefined)} placeholder={optional ? "Automatic" : ""}
        onChange={(v) => { if (v !== null || optional) onChange(v); }} />}
    </Field>
  );
}

/** Every setting there is, drawn from the engine's own description of them. */
export function ConfigForm(p: { info: Info; config: Settings; channels: string[]; onChange(c: Settings): void }) {
  return (
    <>
      {SECTIONS.map(([section, title]) => {
        const ref = p.info.schema.properties![section].$ref!.split("/").pop()!;
        const fields = p.info.schema.$defs![ref].properties!;
        return (
          <details key={section} className="section" open={section === "segmentation" || undefined}>
            <summary>{title}</summary>
            <div>
              {Object.entries(fields).map(([name, schema]) => {
                const method = p.info.methods.find((m) => m.name === read(p.config, "segmentation", "method"));
                if (name === "accept_noncommercial_weights" && !method?.noncommercial) return null;
                if (name === "z_slice" && read(p.config, section, "projection") !== "slice") return null;
                if ((name === "seeds" || name === "seed_channel") && !["cells", "cellpose"].includes(method?.name ?? "")) return null;
                if (name === "seeds" && method?.name !== "cells") return null;
                return <One key={name} name={name} schema={schema} methods={p.info.methods} channels={p.channels}
                  value={read(p.config, section, name)} onChange={(v) => p.onChange(change(p.config, section, { [name]: v }))} />;
              })}
            </div>
          </details>
        );
      })}
    </>
  );
}
