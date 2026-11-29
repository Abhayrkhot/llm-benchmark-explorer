import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  bootstrapChange,
  ecdf,
  finiteSlice,
  histogram2d,
  percentileSelect,
  percentileSorted,
  quantileCI,
  sortInPlace,
} from "../src/data/stats";

const ref = JSON.parse(readFileSync(new URL("./fixtures/numpy.json", import.meta.url), "utf8")) as {
  x: number[];
  percentiles: Record<string, number>;
  ci: Record<string, [number, number] | null>;
};

describe("percentiles match numpy (linear interpolation)", () => {
  const sorted = sortInPlace(Float64Array.from(ref.x));
  for (const [p, want] of Object.entries(ref.percentiles)) {
    it(`p${p}`, () => {
      expect(percentileSorted(sorted, Number(p))).toBeCloseTo(want, 9);
      expect(percentileSelect(Float64Array.from(ref.x), Number(p))).toBeCloseTo(want, 9);
    });
  }
  it("order-statistic CIs match llmbench's rule", () => {
    for (const [q, want] of Object.entries(ref.ci))
      expect(quantileCI(sorted, Number(q))).toEqual(want);
  });
});

describe("helpers", () => {
  it("finiteSlice drops NaN and failed requests", () => {
    const v = Float32Array.from([1, Number.NaN, 3, 4]);
    const err = Uint8Array.from([0, 0, 1, 0]);
    expect(Array.from(finiteSlice(v, 0, 4, err))).toEqual([1, 4]);
  });
  it("ecdf spans the data and ends at 1", () => {
    const s = sortInPlace(Float64Array.from(ref.x));
    const e = ecdf(s, 64);
    expect(e.x[0]).toBeCloseTo(s[0]!, 3);
    expect(e.x[63]).toBeCloseTo(s[s.length - 1]!, 3);
    expect(e.y[63]).toBe(1);
  });
  it("histogram2d counts every point once", () => {
    const x = Float32Array.from([0, 0.5, 1, 1, 2]);
    const y = Float32Array.from([0, 0, 1, 1, 5]);
    const h = histogram2d(x, y, 2, 2, [0, 1], [0, 1]);
    expect(Array.from(h).reduce((a, b) => a + b, 0)).toBe(5);
    expect(h[3]).toBe(3); // the two (1, 1) points and the clamped (2, 5)
  });
  it("bootstrap finds a real 2x change and no change between equal samples", () => {
    const a = Float64Array.from(ref.x);
    const b = a.map((v) => v * 2);
    const d = bootstrapChange(a, b, 50, 500, 1);
    expect(d.change).toBeCloseTo(1, 9);
    expect(d.significant).toBe(true);
    expect(d.ci[0]).toBeGreaterThan(0.5);
    const same = bootstrapChange(a, Float64Array.from(a), 50, 500, 2);
    expect(same.significant).toBe(false);
  });
});
