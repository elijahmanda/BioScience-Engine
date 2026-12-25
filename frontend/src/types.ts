export interface Channel { name: string; low: number; high: number; offset: number; gain: number }
export interface MovieInfo {
  path: string; name: string; frames: number; channels: Channel[]; z: number;
  height: number; width: number; dtype: string;
  pixel_size_um: number | null; z_step_um: number | null; frame_interval_s: number | null;
}
export interface Track { id: number; start: number; end: number; parent: number; cell_class: string }
export interface CellEvent {
  kind: "division" | "death"; frame: number; track_id: number; y: number; x: number;
  confidence: number; daughters: number[]; evidence: Record<string, unknown>; source: string;
}
export interface LineageRow {
  id: number; y: number; start: number; end: number; parent: number; root: number;
  died: boolean; cell_class: string;
}
export interface Card {
  id: string; name: string; condition: string; created: string; modified: string;
  frames: number; height: number; width: number; channels: number; tracks: number;
  divisions: number; deaths: number; edits: number; calibrated: boolean;
}
export interface Geometry { frame: number[]; track: number[]; x: number[]; y: number[]; area: number[] }
export interface ProjectState {
  card: Card; tracks: Track[]; events: CellEvent[]; lineage: LineageRow[];
  can_undo: boolean; can_redo: boolean; edit_index: number; geometry: Geometry;
}
export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
export type Settings = Record<string, Json>;
export interface ProjectData extends ProjectState {
  movie: {
    path: string; sha256: string; shape: number[]; dtype: string;
    pixel_size_um: number | null; frame_interval_s: number | null;
  };
  movie_path: string; channels: Channel[]; missing: string; config: Settings;
  config_digest: string; software: Record<string, string>; run: Record<string, Json>;
  drift: number[][]; folder: string; methods_text: string; has_truth: boolean;
}
export interface Change extends ProjectState { result: Json; frames: number[] }
export interface Preset { id: string; title: string; description: string; config: Settings }
export interface Method {
  name: string; title: string; description: string; code_licence: string;
  weights_licence: string; ready: boolean; noncommercial: boolean; deep_learning: boolean;
}
export interface Schema {
  type?: string; title?: string; description?: string; default?: Json; enum?: string[];
  minimum?: number; maximum?: number; exclusiveMinimum?: number; exclusiveMaximum?: number;
  anyOf?: Schema[]; $ref?: string; properties?: Record<string, Schema>; $defs?: Record<string, Schema>;
}
export interface Info {
  version: string; workspace: string; home: string; presets: Preset[]; schema: Schema;
  methods: Method[]; exports: Record<string, string>; cautions: string[];
}
export interface Job {
  id: string; kind: string; title: string; state: "waiting" | "running" | "done" | "failed" | "cancelled";
  stage: string; share: number; error: string; result: { project?: string; movies?: string[] };
  seconds: number;
}
export interface Sample {
  id: string; title: string; description: string; preset: string; credit: string; terms: string;
  real: boolean; movies: string[]; pixel_size_um: number | null; frame_interval_s: number | null;
}
export type Table = Record<string, (number | string | boolean | null)[]>;
export interface Analysis {
  summary: null | (Record<string, number | null> & { units: { length: string; time: string } });
  units: Record<string, string>; length: string; time: string;
  msd: Table; tracks: Table; frames: Table; events: Table; cells: Table;
}
export interface Comparison {
  metric: string; unit: string; level: string; test: string;
  overall: { test: string; p: number } | null;
  pairs: { a: string; b: string; difference: number; hedges_g: number | null; p: number; p_adjusted: number }[];
  warnings: string[];
  groups: {
    condition: string; n_movies: number; n_cells: number; n: number; mean: number | null; sd: number | null;
    movies: { project: string; mean: number | null; values: number[] }[];
  }[];
}
