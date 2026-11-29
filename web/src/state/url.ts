/**
 * View state lives in the URL: every chart a report links to, and every view a reader shares, is
 * reproduced exactly. Each view declares a zod schema; bad or stale parameters fall back to the
 * schema's defaults instead of breaking the page.
 */
import { useCallback, useMemo } from "react";
import { z } from "zod";
import { setSearch, useLocation } from "../router";

export function useUrlState<S extends z.ZodObject>(
  schema: S,
): [z.infer<S>, (patch: Partial<z.infer<S>>, opts?: { push?: boolean }) => void] {
  const { search } = useLocation();
  const state = useMemo(() => {
    const raw = Object.fromEntries(new URLSearchParams(search));
    const parsed = schema.safeParse(raw);
    return parsed.success ? parsed.data : schema.parse({});
  }, [schema, search]);
  const update = useCallback((patch: Partial<z.infer<S>>, opts?: { push?: boolean }) => {
    const params = new URLSearchParams(window.location.search);
    for (const [k, v] of Object.entries(patch)) {
      if (v === undefined || v === null || v === "") params.delete(k);
      else params.set(k, Array.isArray(v) ? v.join(",") : String(v));
    }
    setSearch(params, { replace: !opts?.push });
  }, []);
  return [state, update];
}

/** A comma-separated list parameter. */
export const list = () =>
  z
    .string()
    .optional()
    .transform((s) => (s ? s.split(",").filter(Boolean) : []));
