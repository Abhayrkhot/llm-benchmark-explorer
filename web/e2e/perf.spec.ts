/**
 * Interaction budgets. Each case is repeated; the median is asserted and every sample is written
 * to perf-results/<project>.json with the browser's WebGL renderer, so the README can quote the
 * numbers with the hardware that produced them.
 */
import { expect, test, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import { glRenderer, perfEntries, type PerfEntry } from "./helpers";

const REPEATS = Number(process.env.BEX_PERF_REPEATS ?? 7);
// Median budgets. A GPU-backed browser must regroup and redraw within 200 ms; software WebGL
// (CI runners, no GPU) gets regression guards sized from measured runs, not the target.
const BUDGET_MS = {
  cold: 3000,
  gpu: { "about 100K requests": 200, "all requests": 200 },
  software: { "about 100K requests": 500, "all requests": 1500 },
};

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2]! : (s[s.length / 2 - 1]! + s[s.length / 2]!) / 2;
};

const results: Record<string, unknown> = {};

async function toggleColor(page: Page, n: number): Promise<PerfEntry[]> {
  const select = page.getByLabel("color by");
  const out: PerfEntry[] = [];
  const before = (await perfEntries(page, "explore:scatter")).length;
  for (let i = 0; i < n; i++) {
    await select.selectOption(i % 2 ? "engine" : "precision");
    const all = await perfEntries(page, "explore:scatter", before + i + 1);
    out.push(all.at(-1)!);
  }
  return out;
}

test.describe.configure({ mode: "serial" });

test("cold load: navigation to every request drawn", async ({ browser }, info) => {
  const samples: PerfEntry[] = [];
  let renderer = "";
  for (let i = 0; i < Math.min(REPEATS, 5); i++) {
    const ctx = await browser.newContext(); // empty cache: every byte is fetched
    const page = await ctx.newPage();
    await page.goto("/explore");
    const [e] = await perfEntries(page, "explore:scatter:cold");
    samples.push(e!);
    renderer ||= await glRenderer(page);
    await ctx.close();
  }
  results.renderer = renderer;
  results.cold = samples;
  expect(median(samples.map((s) => s.totalMs))).toBeLessThan(BUDGET_MS.cold);
  info.annotations.push({
    type: "cold median ms",
    description: String(median(samples.map((s) => s.totalMs))),
  });
});

for (const [name, query] of [
  ["about 100K requests", "study=llmbench-h200&engine=vllm&precision=bf16"],
  ["all requests", ""],
] as const) {
  test(`warm interaction, ${name}: regroup and redraw`, async ({ page }, info) => {
    await page.goto(`/explore?${query}`);
    await perfEntries(page, "explore:scatter");
    const samples = await toggleColor(page, REPEATS);
    const software = /SwiftShader|llvmpipe|software/i.test(await glRenderer(page));
    results[`warm ${name}`] = samples;
    const m = median(samples.map((s) => s.totalMs));
    info.annotations.push({
      type: `warm median ms (${samples[0]!.points} points)`,
      description: String(m),
    });
    expect(m).toBeLessThan((software ? BUDGET_MS.software : BUDGET_MS.gpu)[name]);
  });
}

test.afterAll(async ({ browserName }, info) => {
  mkdirSync("perf-results", { recursive: true });
  writeFileSync(
    `perf-results/${info.project.name}.json`,
    JSON.stringify(
      {
        project: info.project.name,
        browser: browserName,
        at: new Date().toISOString(),
        ...results,
      },
      null,
      2,
    ),
  );
});
