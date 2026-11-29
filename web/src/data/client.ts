/** Main-thread handle to the data worker, plus a small hook for async queries. */
import * as Comlink from "comlink";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { WorkerApi } from "./worker";

let api: Comlink.Remote<WorkerApi> | null = null;

export function dataWorker(): Comlink.Remote<WorkerApi> {
  if (!api) {
    const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    api = Comlink.wrap<WorkerApi>(worker);
  }
  return api;
}

export interface QueryState<T> {
  data: T | null;
  error: Error | null;
  loading: boolean;
}

/**
 * Run `fn` whenever `key` changes. The previous result stays visible while a new one loads, and
 * results of superseded calls are dropped, so a slow query never overwrites a newer one.
 */
export function useQuery<T>(key: string | null, fn: () => Promise<T>): QueryState<T> {
  const [state, setState] = useState<{ key: string | null; data: T | null; error: Error | null }>({
    key: null,
    data: null,
    error: null,
  });
  const fnRef = useRef(fn);
  useLayoutEffect(() => {
    fnRef.current = fn;
  });
  useEffect(() => {
    if (key === null) return;
    let live = true;
    fnRef.current().then(
      (data) => live && setState({ key, data, error: null }),
      (error: Error) => live && setState({ key, data: null, error }),
    );
    return () => {
      live = false;
    };
  }, [key]);
  return { data: state.data, error: state.error, loading: key !== null && state.key !== key };
}
