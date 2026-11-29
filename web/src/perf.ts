/**
 * Performance spans for the interactions the explorer is judged on. A span starts when the user
 * changes a view (or the page loads) and ends when Plotly finishes drawing the result. Worker
 * phases (fetch, decode, query) come back with each query result. Everything is recorded with
 * performance.measure and mirrored on window.__bexPerf for the Playwright budget tests.
 */
import type { Timing } from "./data/engine";

export interface PerfEntry {
  name: string;
  /** user action (or navigation) to plot drawn */
  totalMs: number;
  points: number;
  fetchMs: number;
  decodeMs: number;
  queryMs: number;
  renderMs: number;
  bytes: number;
  at: number;
}

declare global {
  interface Window {
    __bexPerf?: { entries: PerfEntry[]; ready: boolean };
  }
}

const store = (): { entries: PerfEntry[]; ready: boolean } => {
  if (!window.__bexPerf) window.__bexPerf = { entries: [], ready: false };
  return window.__bexPerf;
};

export function markReady(): void {
  store().ready = true;
}

/**
 * An interaction whose data is ready: when it started (user action, or 0 for page navigation),
 * what the worker spent, and how many points it produced. Immutable; Plot completes it.
 */
export interface Span {
  name: string;
  start: number;
  timing: Timing | null;
  points: number;
}

export function span(name: string, start: number, timing: Timing | null, points = 0): Span {
  return { name, start, timing, points };
}

/** Record a finished interaction: the plot for `s` started drawing at `renderStart`. */
export function complete(s: Span, renderStart: number): PerfEntry {
  const end = performance.now();
  const t = s.timing;
  const entry: PerfEntry = {
    name: s.name,
    totalMs: end - s.start,
    points: s.points,
    fetchMs: t?.fetchMs ?? 0,
    decodeMs: t?.decodeMs ?? 0,
    queryMs: t?.queryMs ?? 0,
    renderMs: end - renderStart,
    bytes: t?.bytes ?? 0,
    at: end,
  };
  try {
    performance.measure(`bex:${s.name}`, { start: s.start, end, detail: entry });
  } catch {
    // engines without measure options: the window mirror is enough
  }
  store().entries.push(entry);
  return entry;
}
