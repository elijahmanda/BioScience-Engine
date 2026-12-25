import { existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { defineConfig } from "@playwright/test";

// One scratch folder for the whole run; workers read it from the environment.
process.env.BIO_E2E ??= mkdtempSync(join(tmpdir(), "bio-e2e-"));
const root = process.env.BIO_E2E, port = Number(process.env.BIO_E2E_PORT ?? 8437);
const bundled = "/opt/pw-browsers/chromium"; // some CI images ship a browser here

export default defineConfig({
  testDir: "e2e",
  testMatch: "app.spec.ts",
  timeout: 90_000,
  workers: 1, // the tests share one server and tell one story
  retries: 0,
  reporter: "list",
  use: {
    baseURL: `http://127.0.0.1:${port}`,
    actionTimeout: 10_000,
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    launchOptions: existsSync(bundled) ? { executablePath: bundled } : {},
  },
  webServer: {
    command: `bio app --no-browser --port ${port} --workspace "${join(root, "workspace")}"`,
    env: { BIO_TOKEN: "e2e", BIOSCIENCE_ENGINE_HOME: join(root, "home"), OMP_NUM_THREADS: "1" },
    url: `http://127.0.0.1:${port}/?token=e2e`,
    reuseExistingServer: false,
  },
});
