import { existsSync } from "node:fs";
import { defineConfig } from "@playwright/test";

const bundled = "/opt/pw-browsers/chromium";

export default defineConfig({
  testDir: "e2e",
  testMatch: "demo.spec.ts",
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:8439",
    viewport: { width: 1440, height: 900 },
    launchOptions: existsSync(bundled) ? { executablePath: bundled } : {},
  },
  webServer: { command: "python3 -m http.server 8439 --bind 127.0.0.1 --directory ../site", url: "http://127.0.0.1:8439/" },
});
