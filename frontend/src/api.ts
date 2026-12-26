import type { Job } from "./types";

/** The hosted demo is this same app reading recorded answers; nothing can be changed there. */
export const DEMO = import.meta.env.VITE_DEMO === "1";
export const DEMO_REASON = "Not available in the online demo. Install the app to use this.";

export interface Frame { w: number; h: number; data: Uint8Array | Uint16Array | Uint32Array }
type Params = Record<string, string | number | string[] | null | undefined>;

export function url(path: string, params: Params = {}): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (Array.isArray(v)) v.forEach((x) => q.append(k, x));
    else if (v !== null && v !== undefined) q.set(k, String(v));
  }
  const tail = q.toString();
  return `./api/${path}${tail ? `?${tail}` : ""}`;
}

/** Where the demo recorder stored an answer. tools/build_demo.py uses the same rule. */
export function recorded(address: string, kind: "json" | "bin" | "png"): string {
  return `./demo/${address.replace(/^\.\/api\//, "").replace(/[^A-Za-z0-9.-]/g, "_")}.${kind}`;
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message); }
}

async function send(address: string, init?: RequestInit): Promise<Response> {
  if (DEMO && init?.method && init.method !== "GET") throw new ApiError(DEMO_REASON, 405);
  let response: Response;
  try {
    response = await fetch(address, init);
  } catch {
    throw new ApiError("The app's server is not answering. Is `bio app` still running?", 0);
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    const text = await response.text().catch(() => "");
    try {
      const body = JSON.parse(text);
      detail = typeof body.detail === "string" ? body.detail
        : body.detail?.map?.((d: { msg: string }) => d.msg).join("; ") ?? detail;
    } catch { if (text && text.length < 300) detail = text; }
    throw new ApiError(DEMO ? DEMO_REASON : detail, response.status);
  }
  return response;
}

export async function get<T>(path: string, params?: Params): Promise<T> {
  const address = url(path, params);
  return (await send(DEMO ? recorded(address, "json") : address)).json();
}

export async function call<T>(method: "POST" | "PATCH" | "DELETE", path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method };
  if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  return (await send(url(path), init)).json();
}

export function unpack(buffer: ArrayBuffer): Frame {
  const [magic, h, w, size] = new Uint32Array(buffer, 0, 4);
  if (magic !== 0x424d4946) throw new Error("The server sent something that is not an image.");
  const data = size === 1 ? new Uint8Array(buffer, 16)
    : size === 2 ? new Uint16Array(buffer, 16) : new Uint32Array(buffer, 16);
  return { w, h, data };
}

export async function getFrame(path: string, params?: Params): Promise<Frame> {
  const address = url(path, params);
  if (!DEMO) return unpack(await (await send(address)).arrayBuffer());
  const packed = (await send(recorded(address, "bin"))).body!;
  return unpack(await new Response(packed.pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
}

export async function preview(body: unknown, signal: AbortSignal): Promise<{ frame: Frame; cells: number; area: number }> {
  const r = await send(url("movie/preview"), {
    method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" }, signal,
  });
  return {
    frame: unpack(await r.arrayBuffer()),
    cells: Number(r.headers.get("X-Cells")), area: Number(r.headers.get("X-Median-Area")),
  };
}

/** Sends files one after another and returns the path the server can open. */
export async function upload(files: File[], onProgress: (share: number) => void): Promise<string> {
  const id = crypto.randomUUID().replaceAll("-", "").slice(0, 16);
  const total = files.reduce((n, f) => n + f.size, 0) || 1;
  let sent = 0, path = "";
  for (const file of files) {
    path = await new Promise<string>((resolve, reject) => {
      const r = new XMLHttpRequest(); // fetch cannot report upload progress
      r.open("PUT", url(`uploads/${id}/${encodeURIComponent(file.name)}`));
      r.upload.onprogress = (e) => onProgress((sent + e.loaded) / total);
      r.onerror = () => reject(new Error("The upload was interrupted."));
      r.onload = () => {
        let body: { path?: string; detail?: string } = {};
        try { body = JSON.parse(r.responseText); } catch { /* the status below explains it */ }
        if (r.status < 300 && body.path) resolve(body.path);
        else reject(new Error(body.detail ?? `Upload failed (${r.status}).`));
      };
      r.send(file);
    });
    sent += file.size;
  }
  return path;
}

/** Keeps recent frames so that scrubbing and playing do not ask twice. */
export class FrameCache {
  private items = new Map<string, Promise<Frame>>();
  constructor(private limit = 160) {}
  get(key: string, make: () => Promise<Frame>): Promise<Frame> {
    let found = this.items.get(key);
    if (found) this.items.delete(key);
    else {
      found = make();
      found.catch(() => this.items.delete(key));
    }
    this.items.set(key, found);
    if (this.items.size > this.limit) this.items.delete(this.items.keys().next().value!);
    return found;
  }
  drop(key: string) { this.items.delete(key); }
  clear() { this.items.clear(); }
}

export const active = (j: Job) => j.state === "waiting" || j.state === "running";
