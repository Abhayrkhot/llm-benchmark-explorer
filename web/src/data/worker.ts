/// <reference lib="webworker" />
/**
 * Web Worker hosting the DataEngine: decoding and queries never block the UI thread. Results are
 * transferred (not copied) back to the main thread.
 */
import * as Comlink from "comlink";
import { DataEngine } from "./engine";

let engine: DataEngine | null = null;

function transferables(
  value: unknown,
  out: Transferable[] = [],
  seen = new Set<unknown>(),
): Transferable[] {
  if (value === null || typeof value !== "object" || seen.has(value)) return out;
  seen.add(value);
  if (ArrayBuffer.isView(value)) {
    const buf = value.buffer as ArrayBuffer;
    if (!out.includes(buf)) out.push(buf);
    return out;
  }
  for (const v of Object.values(value as Record<string, unknown>)) transferables(v, out, seen);
  return out;
}

const call = async <T>(fn: (e: DataEngine) => Promise<T>): Promise<T> => {
  if (!engine) throw new Error("engine not initialised");
  const result = await fn(engine);
  return Comlink.transfer(result, transferables(result));
};

const api = {
  async init(base: string) {
    engine = new DataEngine(base);
    return engine.init();
  },
  scatter: (...a: Parameters<DataEngine["scatter"]>) => call((e) => e.scatter(...a)),
  distributions: (...a: Parameters<DataEngine["distributions"]>) =>
    call((e) => e.distributions(...a)),
  histogram: (...a: Parameters<DataEngine["histogram"]>) => call((e) => e.histogram(...a)),
  compare: (...a: Parameters<DataEngine["compare"]>) => call((e) => e.compare(...a)),
  steps: (...a: Parameters<DataEngine["steps"]>) => call((e) => e.steps(...a)),
  telemetry: (...a: Parameters<DataEngine["telemetry"]>) => call((e) => e.telemetry(...a)),
};

export type WorkerApi = typeof api;
Comlink.expose(api);
