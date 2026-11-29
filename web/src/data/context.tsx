import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { CapacitySearch } from "../gen/capacity";
import { markReady } from "../perf";
import { dataWorker } from "./client";
import type { InitResult, Manifest, RunDoc, ScalingPair, ScenarioDoc, Timing } from "./engine";

export interface Dataset {
  manifest: Manifest;
  runs: RunDoc[];
  byId: Map<string, RunDoc>;
  capacity: CapacitySearch[];
  scaling: ScalingPair[];
  scenarios: Map<string, ScenarioDoc>;
  initTiming: Timing;
  initMs: number;
}

const Ctx = createContext<{ dataset: Dataset | null; error: Error | null }>({
  dataset: null,
  error: null,
});

export function DataProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<{ data: InitResult; ms: number } | null>(null);
  const [error, setError] = useState<Error | null>(null);
  useEffect(() => {
    const t0 = performance.now();
    dataWorker()
      .init(new URL(`${import.meta.env.BASE_URL}data/`, window.location.origin).href)
      .then((data) => setState({ data, ms: performance.now() - t0 }), setError);
  }, []);
  const value = useMemo<Dataset | null>(() => {
    if (!state) return null;
    const { data, ms } = state;
    return {
      manifest: data.manifest,
      runs: data.runs,
      byId: new Map(data.runs.map((r) => [r.run_id, r])),
      capacity: data.capacity,
      scaling: data.scaling,
      scenarios: new Map(data.scenarios.map((s) => [s.id, s])),
      initTiming: data.timing,
      initMs: ms,
    };
  }, [state]);
  useEffect(() => {
    if (value) markReady();
  }, [value]);
  return <Ctx.Provider value={{ dataset: value, error }}>{children}</Ctx.Provider>;
}

/** Loading state for the app shell; views use useDataset() once it is ready. */
export function useDatasetState(): { dataset: Dataset | null; error: Error | null } {
  return useContext(Ctx);
}

export function useDataset(): Dataset {
  const v = useContext(Ctx).dataset;
  if (!v) throw new Error("useDataset before the dataset loaded");
  return v;
}
