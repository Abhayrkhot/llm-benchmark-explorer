/** Number formatting with one style per kind of quantity. */
const nf = (d: number) =>
  new Intl.NumberFormat("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
const f0 = nf(0);
const f1 = nf(1);
const f2 = nf(2);

export function ms(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  if (v >= 10000) return `${f1.format(v / 1000)} s`;
  if (v >= 100) return `${f0.format(v)} ms`;
  if (v >= 10) return `${f1.format(v)} ms`;
  return `${f2.format(v)} ms`;
}

export function num(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  return nf(digits).format(v);
}

export function compact(v: number): string {
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(
    v,
  );
}

export function pct(v: number | null | undefined, digits = 1, signed = false): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "-";
  const s = nf(digits).format(v * 100);
  return `${signed && v > 0 ? "+" : ""}${s}%`;
}

export function bytes(v: number): string {
  if (v >= 1 << 20) return `${f1.format(v / (1 << 20))} MB`;
  if (v >= 1 << 10) return `${f0.format(v / (1 << 10))} KB`;
  return `${v} B`;
}

export const METRICS = {
  ttft_ms: "Time to first token",
  tpot_ms: "Time per output token",
  e2e_ms: "End-to-end latency",
} as const;
export type Metric = keyof typeof METRICS;

export const ENGINE_NAMES: Record<string, string> = {
  vllm: "vLLM",
  sglang: "SGLang",
  fake: "fake",
};
