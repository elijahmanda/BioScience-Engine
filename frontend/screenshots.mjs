// Called by tools/make_screenshots.py: node screenshots.mjs ADDRESS OUT_DIR MOVIE REAL_MOVIE
import { existsSync } from "node:fs";
import { chromium } from "@playwright/test";

const [address, out, movie, real] = process.argv.slice(2);
const root = address.split("?")[0], bundled = "/opt/pw-browsers/chromium";
const browser = await chromium.launch(existsSync(bundled) ? { executablePath: bundled } : {});

async function open(options) {
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, ...options })).newPage();
  await page.goto(address);
  return {
    page,
    async at(hash) { await page.goto(`${root}#/${hash}`); await page.waitForTimeout(300); await page.getByText(/^(Opening|Measuring|Loading).*…$/).first().waitFor({ state: "detached" }); await page.waitForLoadState("networkidle"); await page.waitForTimeout(700); },
    shot: (name, more) => page.screenshot({ path: `${out}/${name}.jpg`, type: "jpeg", quality: 85, ...more }),
  };
}

const light = await open({ colorScheme: "light" }), { page, at, shot } = light;
await at("projects"); await shot("home");
await at("project/control-1.bio/explore?t=15"); await shot("explore");
await at("projects"); await at("project/control-1.bio/label?t=15&cell=5"); await shot("correct");
await at("project/huh7-01.bio/label?t=10&cell=5"); await shot("correct-real-huh7");
await at("project/control-1.bio/lineage"); await shot("lineage");
await at("project/control-1.bio/results"); await shot("results");
await at("project/control-1.bio/details"); await shot("export", { clip: { x: 0, y: 0, width: 1440, height: 520 } });
await at("compare"); await page.getByLabel("huh7-01").uncheck(); await page.getByText("Cell", { exact: true }).click(); await page.waitForTimeout(800); await shot("compare");
await at("batch");
await page.getByRole("button", { name: "Choose a folder" }).click();
await page.getByLabel("Path").fill(movie.replace(/movies\/.*$/, "movies-by-condition"));
await page.getByRole("button", { name: "Go", exact: true }).click();
await page.getByRole("button", { name: /treated/ }).waitFor();
await page.getByRole("button", { name: "Use this folder" }).click();
await page.getByRole("button", { name: /^Analyse \d+ movies/ }).waitFor(); await shot("batch");
await at(`new?path=${encodeURIComponent(real)}&preset=cells&name=Huh7`);
await page.getByRole("button", { name: "Next", exact: true }).click();
await page.getByRole("button", { name: "Next", exact: true }).click();
await page.getByText(/^\d+ cells? in frame 0/).waitFor(); await shot("guided-real-huh7");

const dark = await open({ colorScheme: "dark" });
await dark.page.evaluate(() => localStorage.setItem("mode", "expert"));
await dark.at(`new?path=${encodeURIComponent(movie)}`);
await dark.page.getByText(/^\d+ cells? in frame 0/).waitFor(); await dark.shot("expert-dark");
await dark.at("project/huh7-01.bio/explore?t=20"); await dark.shot("explore-dark-real-huh7");
await dark.at("project/control-1.bio/results"); await dark.shot("results-dark");

const phone = await open({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
await phone.at("project/control-1.bio/explore?t=15"); await phone.shot("phone-explore");
await phone.at("project/control-1.bio/results"); await phone.shot("phone-results");
await browser.close();
