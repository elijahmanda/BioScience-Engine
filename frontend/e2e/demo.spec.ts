import { expect, test } from "@playwright/test";

// Runs against the static folder that tools/build_demo.py makes.
test("every screen of the online demo works from recorded answers", async ({ page }) => {
  const problems: string[] = [];
  page.on("pageerror", (e) => problems.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") problems.push(m.text()); });
  page.on("response", (r) => { if (r.status() >= 400) problems.push(`${r.status()} ${r.url()}`); });
  await page.goto("/");
  await expect(page.getByText("Online demo on synthetic movies")).toBeVisible();
  await page.getByRole("link", { name: /control-1/ }).click();
  await expect(page.getByRole("heading", { name: "Whole movie" })).toBeVisible();
  await page.getByRole("button", { name: /Division of/ }).first().click();
  await expect(page.getByText(/^Divides$/)).toBeVisible();
  await page.getByRole("link", { name: "Correct" }).click();
  await expect(page.getByRole("button", { name: "Paint" })).toBeDisabled();
  await page.getByRole("link", { name: "Lineage" }).click();
  await expect(page.getByRole("button", { name: /daughter of/ }).first()).toBeVisible();
  await page.getByRole("link", { name: "Results" }).click();
  await expect(page.getByRole("img", { name: "Cells over time" })).toBeVisible();
  await page.getByRole("link", { name: "Details and export" }).click();
  await page.getByRole("button", { name: "Score it" }).click();
  await expect(page.getByRole("row", { name: /^TRA 0\.9/ })).toBeVisible();
  await page.getByRole("link", { name: "Compare" }).click();
  await expect(page.getByRole("cell", { name: "treated minus control" }).or(page.getByRole("cell", { name: "control minus treated" }))).toBeVisible();
  await page.getByText("Cell", { exact: true }).click();
  await expect(page.getByText(/not independent/)).toBeVisible();
  await page.getByLabel("treated-2").uncheck();
  await expect(page.getByRole("img", { name: "Mean speed by condition" })).toBeVisible();
  expect(problems).toEqual([]);
});
