import { expect, test } from "@playwright/test";
import { perfEntries } from "./helpers";

test.beforeEach(async ({ page }) => {
  page.on("pageerror", (e) => {
    throw e;
  });
});

test("overview shows dataset counts and the capacity chart", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("per-request records")).toBeVisible();
  await expect(page.getByRole("img", { name: /Capacity at SLO/ })).toBeVisible();
  await expect(page.locator(".badge")).toContainText("requests");
});

test("explore draws every selected request and keeps view state in the URL", async ({ page }) => {
  await page.goto("/explore?color=precision");
  const [cold] = await perfEntries(page, "explore:scatter");
  expect(cold!.points).toBeGreaterThan(1000);
  await expect(page.getByTestId("explore-perf")).toContainText("points in");
  await page.reload();
  await expect(page.getByLabel("color by")).toHaveValue("precision");
});

test("serving shows latency vs load, distributions and the variant table", async ({ page }) => {
  await page.goto("/serving");
  await expect(page.getByRole("img", { name: /against offered load/ })).toBeVisible();
  await perfEntries(page, "serving:scatter");
  await expect(page.locator("table.data").first()).toContainText("baseline");
  await expect(page.getByRole("heading", { name: "Reproduce" })).toBeVisible();
});

test("training shows scaling efficiency from the imported runs", async ({ page }) => {
  await page.goto("/training");
  await expect(page.getByRole("img", { name: /Scaling efficiency/ })).toBeVisible();
  await expect(page.getByText("DDP scaling efficiency")).toBeVisible();
});

test("runs table filters and opens a run's provenance", async ({ page }) => {
  await page.goto("/runs?q=sglang%20fp8%20sweep");
  const rows = page.locator(".vrow:not(.vhead)");
  await expect(rows.first()).toContainText("sglang_qwen2.5-7b_fp8");
  await rows.first().click();
  await expect(page.getByRole("complementary", { name: "Run detail" })).toContainText(
    "config hash",
  );
});

test("unknown routes render a not-found page, not a crash", async ({ page }) => {
  await page.goto("/no-such-view");
  await expect(page.getByRole("heading", { name: "Not found" })).toBeVisible();
});
