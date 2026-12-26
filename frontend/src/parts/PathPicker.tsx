import { Film, Folder, FolderUp } from "lucide-react";
import { useState } from "react";
import { get } from "../api";
import { Dialog, Problem, useLoad } from "./ui";

interface Listing { folder: string; parent: string | null; folders: { name: string; path: string }[]; files: { name: string; path: string; bytes: number }[] }
const size = (b: number) => (b > 1e9 ? `${(b / 1e9).toFixed(1)} GB` : b > 1e6 ? `${(b / 1e6).toFixed(0)} MB` : `${Math.ceil(b / 1e3)} kB`);

/** Browses this computer through the local server, so big movies are read in place. */
export function PathPicker({ mode, onPick, onClose }: { mode: "movie" | "folder"; onPick(path: string): void; onClose(): void }) {
  const [folder, setFolder] = useState(() => localStorage.getItem("folder") ?? "");
  const [typed, setTyped] = useState("");
  const { value, error } = useLoad(() => get<Listing>("browse", { folder }), folder);
  const open = (path: string) => { setFolder(path); setTyped(""); };
  const pick = (path: string) => { localStorage.setItem("folder", value?.folder ?? ""); onPick(path); onClose(); };
  return (
    <Dialog title={mode === "movie" ? "Open a movie on this computer" : "Choose a folder of movies"} onClose={onClose} wide>
      <form className="row" onSubmit={(e) => { e.preventDefault(); if (typed.trim()) /\.\w{2,4}$/.test(typed) ? pick(typed.trim()) : open(typed.trim()); }}>
        <input className="grow" aria-label="Path" value={typed} placeholder={value?.folder ?? folder} onChange={(e) => setTyped(e.target.value)} />
        <button type="submit">Go</button>
      </form>
      {error && <Problem retry={() => open("")}>{error}</Problem>}
      {value && (
        <ul className="files">
          {value.parent && <li><button type="button" onClick={() => open(value.parent!)}><FolderUp />Up one folder</button></li>}
          {value.folders.map((f) => <li key={f.path}><button type="button" onClick={() => open(f.path)}><Folder />{f.name}</button></li>)}
          {value.files.slice(0, 500).map((f) => (
            <li key={f.path}><button type="button" disabled={mode === "folder"} onClick={() => pick(f.path)}><Film />{f.name}<small>{size(f.bytes)}</small></button></li>
          ))}
          {!value.files.length && !value.folders.length && <li className="empty">No folders or images here.</li>}
        </ul>
      )}
      <footer className="row">
        <span className="grow muted">{mode === "movie" ? "If each frame is its own image, open their folder." : "Subfolders of movies are read as conditions. A CSV list also works: type its path above."}</span>
        <button type="button" className="primary" disabled={!value} onClick={() => pick(value!.folder)}>Use this folder</button>
      </footer>
    </Dialog>
  );
}
