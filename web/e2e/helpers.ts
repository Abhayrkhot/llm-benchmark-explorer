import type { Page } from "@playwright/test";

export interface PerfEntry {
  name: string;
  totalMs: number;
  points: number;
  fetchMs: number;
  decodeMs: number;
  queryMs: number;
  renderMs: number;
  bytes: number;
}

/** Wait until the app has recorded `count` perf entries whose name starts with `prefix`. */
export async function perfEntries(page: Page, prefix: string, count = 1): Promise<PerfEntry[]> {
  await page.waitForFunction(
    ([p, n]) =>
      (window.__bexPerf?.entries ?? []).filter((e) => e.name.startsWith(p as string)).length >=
      (n as number),
    [prefix, count] as const,
    { timeout: 90_000 },
  );
  return page.evaluate(
    (p) => (window.__bexPerf?.entries ?? []).filter((e) => e.name.startsWith(p)),
    prefix,
  );
}

export async function glRenderer(page: Page): Promise<string> {
  return page.evaluate(() => {
    const gl = document.createElement("canvas").getContext("webgl");
    if (!gl) return "no webgl";
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    return String(
      ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    );
  });
}

declare global {
  interface Window {
    __bexPerf?: { entries: PerfEntry[]; ready: boolean };
  }
}
