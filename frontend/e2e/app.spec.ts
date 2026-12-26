import { readFileSync } from "node:fs";
import { expect, type Page, test } from "@playwright/test";

test.describe.configure({ mode: "serial" });
let page: Page;
const problems: string[] = [];

test.beforeAll(async ({ browser }) => {
  page = await (await browser.newContext({ acceptDownloads: true })).newPage();
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") problems.push(m.text()); });
  await page.goto("/?token=e2e");
});
test.afterEach(() => { expect(problems.splice(0)).toEqual([]); });

/** Where a cell of the open project sits on the screen, from the app's own server. */
async function onScreen(cell: number, frame: number) {
  const id = decodeURIComponent(new URL(page.url()).hash.split("/")[2].split("?")[0]);
  const p = await (await page.request.get(`/api/projects/${encodeURIComponent(id)}`)).json();
  const g = p.geometry, i = g.frame.findIndex((f: number, k: number) => f === frame && g.track[k] === cell);
  return toScreen(g.x[i] + 0.5, g.y[i] + 0.5, p.card);
}
async function toScreen(x: number, y: number, card: { width: number; height: number }) {
  await page.getByRole("button", { name: "Fit to view" }).click();
  const box = (await page.locator(".stage").boundingBox())!;
  const s = Math.min(box.width / card.width, box.height / card.height) * 0.98;
  return { x: box.x + (box.width - card.width * s) / 2 + x * s, y: box.y + (box.height - card.height * s) / 2 + y * s, s };
}
const project = async () => {
  const id = new URL(page.url()).hash.split("/")[2].split("?")[0];
  return (await page.request.get(`/api/projects/${id}`)).json();
};
async function drag(points: { x: number; y: number }[]) {
  await page.mouse.move(points[0].x, points[0].y);
  await page.mouse.down();
  for (const p of points.slice(1)) await page.mouse.move(p.x, p.y, { steps: 5 });
  await page.mouse.up();
}

test("a first visit offers a movie and samples", async () => {
  await expect(page).toHaveURL(/\/$|#/);
  expect(page.url()).not.toContain("token");
  await expect(page.getByRole("heading", { name: "Start with a movie" })).toBeVisible();
  const row = page.getByRole("listitem").filter({ hasText: "dividing and dying" });
  await row.getByRole("button", { name: "Generate" }).click();
  await expect(page).toHaveURL(/#\/new\?path=/, { timeout: 40_000 });
});

test("guided mode leads from movie to tracks", async () => {
  await expect(page.getByText("512 × 512 px, 40 frames, 2 channels")).toBeVisible();
  await expect(page.getByLabel("Pixel size")).toHaveValue("0.65");
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await expect(page.getByRole("radio", { name: /Fluorescent nuclei/ })).toBeChecked();
  await page.getByRole("button", { name: "Next", exact: true }).click();
  const found = page.getByText(/^\d+ cells? in frame 0/);
  await expect(found).toBeVisible();
  const before = await found.textContent();
  await page.getByLabel("Set the nucleus size myself").check();
  await page.getByRole("slider", { name: "Nucleus diameter" }).fill("90");
  await expect(found).not.toHaveText(before!);
  await page.getByLabel("Set the nucleus size myself").uncheck();
  await expect(found).toHaveText(before!);
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await page.getByLabel("Name").fill("First: movie");
  await page.getByLabel("Condition").fill("control");
  await page.getByRole("button", { name: "Find and track cells" }).click();
  await expect(page).toHaveURL(/#\/project\/First/, { timeout: 60_000 });
  await expect(page.getByRole("heading", { name: "First: movie" })).toBeVisible();
});

test("explore: pick a cell, step and play", async () => {
  const at = await onScreen(1, 0);
  await page.mouse.click(at.x, at.y);
  await expect(page.getByRole("heading", { name: "Cell 1", exact: true })).toBeVisible();
  await page.keyboard.press("ArrowRight");
  await expect(page.getByText("Frame 1 of 39")).toBeVisible();
  await page.keyboard.press("Space");
  await expect(page.getByRole("button", { name: "Pause" })).toBeVisible();
  const slider = page.getByRole("slider", { name: "Frame" });
  await expect.poll(async () => Number(await slider.inputValue())).toBeGreaterThan(4);
  await page.keyboard.press("Space");
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: /Division of/ }).first().click();
  await expect(page.getByText(/^Divides$/)).toBeVisible();
});

test("correct: paint, cut, merge, classify, undo and redo", async () => {
  await page.getByRole("link", { name: "Correct" }).click();
  await page.getByRole("slider", { name: "Frame" }).fill("0");
  await page.keyboard.press("Escape");
  const start = await project(), n = start.tracks.length;

  await page.getByRole("button", { name: "Paint" }).click();
  const corner = await toScreen(12, 12, start.card);
  await drag([corner, { x: corner.x + 12, y: corner.y }]);
  await expect(page.getByRole("heading", { name: /^Cell \d+$/ })).toBeVisible();
  expect((await project()).tracks).toHaveLength(n + 1);
  const made = Number((await page.getByRole("heading", { name: /^Cell \d+$/ }).textContent())!.replace(/\D/g, ""));

  await page.keyboard.press("c");
  const cell = await onScreen(1, 0);
  await drag([{ x: cell.x, y: cell.y - 45 }, { x: cell.x, y: cell.y + 45 }]);
  await expect.poll(async () => (await project()).tracks.length).toBe(n + 2);
  const half = Math.max(...(await project()).tracks.map((t: { id: number }) => t.id));

  await page.keyboard.press("Escape");
  await page.keyboard.press("m");
  const [a, b] = [await onScreen(1, 0), await onScreen(half, 0)];
  await page.mouse.click(a.x, a.y);
  await page.mouse.click(b.x, b.y);
  await expect.poll(async () => (await project()).tracks.length).toBe(n + 1);

  await page.keyboard.press("v");
  const own = await onScreen(made, 0);
  await page.mouse.click(own.x, own.y);
  await page.getByLabel("Class").fill("debris");
  await page.getByLabel("Class").press("Enter");
  await expect.poll(async () => (await project()).tracks.find((t: { id: number }) => t.id === made).cell_class).toBe("debris");
  await page.locator(".stage").click({ position: { x: 100, y: 300 } });

  for (let i = 0; i < 4; i++) {
    await page.keyboard.press("Control+z");
    await expect.poll(async () => (await project()).edit_index).toBe(3 - i);
  }
  const back = await project();
  expect(back.tracks).toEqual(start.tracks);
  expect(back.geometry).toEqual(start.geometry);
  await expect(page.getByRole("button", { name: "Undo" })).toBeDisabled();
  await page.getByRole("button", { name: "Redo" }).click();
  await expect.poll(async () => (await project()).tracks.length).toBe(n + 1);
});

test("correct: review the doubtful events", async () => {
  await page.keyboard.press("Escape");
  const first = page.getByRole("button", { name: /^Confirm: / }).first();
  const track = Number((await first.getAttribute("aria-label"))!.match(/\d+/)![0]);
  await first.click();
  await expect.poll(async () => (await project()).events.find((e: { track_id: number }) => e.track_id === track).source).toBe("user");
});

test("lineage leads back to the movie", async () => {
  await page.getByRole("link", { name: "Lineage" }).click();
  await page.getByRole("button", { name: /daughter of/ }).first().click();
  await expect(page.getByText("Mother")).toBeVisible();
});

test("results: figures, tables and accuracy", async () => {
  await page.getByRole("link", { name: "Results" }).click();
  await expect(page.getByRole("img", { name: "Cells over time" })).toBeVisible();
  await expect(page.getByRole("img", { name: "Mean squared displacement" })).toBeVisible();
  await page.getByRole("button", { name: /^Mean speed \(/ }).click();
  await expect(page.getByRole("columnheader", { name: /Mean speed/ })).toHaveAttribute("aria-sort", "ascending");
  await page.getByRole("link", { name: "Details and export" }).click();
  await page.getByRole("button", { name: "Score it" }).click();
  await expect(page.getByRole("row", { name: /^TRA 0\.9/ })).toBeVisible({ timeout: 30_000 });
});

test("export downloads a table and a report", async () => {
  for (const [name, start] of [["Tables as one Excel workbook", "PK"], ["Report to read in a browser", "<!doctype html>"]]) {
    const wait = page.waitForEvent("download");
    await page.getByRole("link", { name }).click();
    const text = readFileSync(await (await wait).path(), "latin1");
    expect(text.slice(0, start.length).toLowerCase()).toBe(start.toLowerCase());
  }
});

test("expert mode shows every setting and explains a bad one", async () => {
  await page.getByRole("link", { name: "Analyse again with other settings" }).click();
  await page.getByText("Expert", { exact: true }).click();
  await expect(page.getByText(/^\d+ cells? in frame 0/)).toBeVisible();
  await page.getByText("Following cells", { exact: true }).click();
  await page.getByLabel("Tracking method").or(page.getByLabel("Method")).last().selectOption("lap");
  await page.getByLabel("Smallest area").fill("500");
  await page.getByLabel("Largest area").fill("100");
  await expect(page.getByRole("alert")).toContainText("min_area_px must be smaller");
  problems.length = 0; // the refused preview is expected to log a 422
  await page.getByLabel("Largest area").fill("");
  await page.getByLabel("Smallest area").fill("");
  await expect(page.getByText(/^\d+ cells? in frame 0/)).toBeVisible();
});

test("upload a movie, analyse a batch and compare", async () => {
  const movie = decodeURIComponent(new URLSearchParams(new URL(page.url()).hash.split("?")[1]).get("path")!);
  await page.goto("/#/new");
  await page.locator("input[type=file]").setInputFiles(movie);
  await expect(page.getByRole("heading", { name: "movie", exact: true })).toBeVisible();

  await page.goto("/#/batch");
  await page.getByRole("button", { name: "Choose a folder" }).click();
  await page.getByLabel("Path").fill(movie.replace(/\/[^/]+$/, ""));
  await page.getByRole("button", { name: "Go", exact: true }).click();
  await expect(page.getByRole("button", { name: /movie\.ome\.tif/ })).toBeVisible();
  await page.getByRole("button", { name: "Use this folder" }).click();
  const rows = page.locator("tbody tr").filter({ hasText: "movie.ome.tif" });
  await rows.getByLabel("Condition").fill("treated");
  for (const box of await page.getByLabel(/^Include (?!movie$)/).all()) await box.uncheck();
  await page.getByRole("button", { name: "Analyse 1 movie" }).click();
  await expect(page.getByRole("heading", { name: "All done" })).toBeVisible({ timeout: 60_000 });
  await page.getByRole("link", { name: "Compare conditions" }).click();
  await expect(page.getByRole("img", { name: "Mean speed by condition" })).toBeVisible();
  await expect(page.getByText(/Fewer than 3 movies/)).toBeVisible();
  await page.getByText("Cell", { exact: true }).click();
  await expect(page.getByText(/not independent/)).toBeVisible();
  await expect(page.getByRole("cell", { name: "treated minus control" })).toBeVisible();
});

test("works on a phone, in the dark, without sideways scrolling", async () => {
  await page.setViewportSize({ width: 390, height: 800 });
  await page.getByRole("button", { name: "Use the dark theme" }).click();
  const id = (await (await page.request.get("/api/projects")).json())[0].id;
  for (const at of ["projects", "new", "batch", "compare", ...["explore", "label", "lineage", "results", "details"].map((t) => `project/${encodeURIComponent(id)}/${t}`)]) {
    await page.goto(`/#/${at}`);
    await expect(page.locator("main h1, main h2, .projectbar h1").first()).toBeVisible();
    await page.waitForTimeout(300);
    const wide = await page.evaluate(() => document.querySelector("main")!.scrollWidth - innerWidth);
    expect(wide, at).toBeLessThanOrEqual(0);
  }
});

test("removing a project keeps it in the trash", async () => {
  await page.setViewportSize({ width: 1440, height: 900 });
  const before = (await (await page.request.get("/api/projects")).json()).length;
  await page.getByRole("button", { name: "Remove this project" }).click();
  await page.getByRole("button", { name: "Remove", exact: true }).click();
  await expect(page).toHaveURL(/#\/projects/);
  expect(await (await page.request.get("/api/projects")).json()).toHaveLength(before - 1);
});
