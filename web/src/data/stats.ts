/**
 * Statistics over typed arrays, matching the Python side exactly where both compute the same
 * thing: percentiles use linear interpolation between order statistics (numpy's default), and
 * percentile confidence intervals use the binomial order-statistic rule llmbench uses.
 */

export type Num = Float32Array | Float64Array;

/** Finite values of `src[a:b]` whose `ok[i]` is 0 (no error), as a new Float64Array. */
export function finiteSlice(src: Num, a: number, b: number, err?: Uint8Array): Float64Array {
  const out = new Float64Array(b - a);
  let n = 0;
  for (let i = a; i < b; i++) {
    const v = src[i]!;
    if (v === v && (err === undefined || err[i] === 0)) out[n++] = v;
  }
  return out.subarray(0, n);
}

/** Sort ascending in place (typed-array sort is numeric). */
export function sortInPlace<T extends Num>(x: T): T {
  x.sort();
  return x;
}

/** Linear-interpolation percentile of sorted data, p in [0, 100]. */
export function percentileSorted(s: Num, p: number): number {
  const n = s.length;
  if (n === 0) return NaN;
  const pos = ((n - 1) * p) / 100;
  const lo = Math.floor(pos);
  const hi = Math.min(lo + 1, n - 1);
  const w = pos - lo;
  return s[lo]! + (s[hi]! - s[lo]!) * w;
}

const Z95 = 1.959963984540054;

/** Distribution-free 95% CI for the q-quantile (0-1) of sorted data; null when n is too small. */
export function quantileCI(s: Num, q: number): [number, number] | null {
  const n = s.length;
  if (n < 20) return null;
  const half = Z95 * Math.sqrt(n * q * (1 - q));
  const lo = Math.floor(n * q - half);
  const hi = Math.ceil(n * q + half);
  if (lo < 0 || hi > n - 1) return null;
  return [s[lo]!, s[hi]!];
}

export interface Summary {
  n: number;
  mean: number;
  p50: number;
  p90: number;
  p99: number;
  ci50: [number, number] | null;
  ci90: [number, number] | null;
  ci99: [number, number] | null;
}

export function summarize(sorted: Num): Summary {
  let sum = 0;
  for (let i = 0; i < sorted.length; i++) sum += sorted[i]!;
  return {
    n: sorted.length,
    mean: sorted.length ? sum / sorted.length : NaN,
    p50: percentileSorted(sorted, 50),
    p90: percentileSorted(sorted, 90),
    p99: percentileSorted(sorted, 99),
    ci50: quantileCI(sorted, 0.5),
    ci90: quantileCI(sorted, 0.9),
    ci99: quantileCI(sorted, 0.99),
  };
}

/**
 * ECDF downsampled to `points` quantiles (plus the extremes), so a 100K-sample distribution is
 * drawn with a few hundred vertices without changing its shape.
 */
export function ecdf(sorted: Num, points = 256): { x: Float32Array; y: Float32Array } {
  const n = sorted.length;
  const m = Math.min(points, n);
  const x = new Float32Array(m);
  const y = new Float32Array(m);
  for (let i = 0; i < m; i++) {
    const q = m === 1 ? 1 : i / (m - 1);
    x[i] = percentileSorted(sorted, q * 100);
    y[i] = q;
  }
  return { x, y };
}

/** Small, fast, seedable PRNG so bootstrap results are reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** k-th smallest (0-based) of `a`, reordering `a` in place (Hoare quickselect). */
export function quickselect(a: Float64Array, k: number): number {
  let lo = 0;
  let hi = a.length - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >> 1]!;
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i]! < pivot) i++;
      while (a[j]! > pivot) j--;
      if (i <= j) {
        const t = a[i]!;
        a[i] = a[j]!;
        a[j] = t;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return a[k]!;
  }
  return a[k]!;
}

/** Linear-interpolation percentile of unsorted data (reorders `a`). */
export function percentileSelect(a: Float64Array, p: number): number {
  const n = a.length;
  if (n === 0) return NaN;
  const pos = ((n - 1) * p) / 100;
  const lo = Math.floor(pos);
  const vlo = quickselect(a, lo);
  if (lo + 1 >= n || pos === lo) return vlo;
  // the next order statistic is the minimum of the upper partition
  let vhi = Infinity;
  for (let i = lo + 1; i < n; i++) if (a[i]! < vhi) vhi = a[i]!;
  return vlo + (vhi - vlo) * (pos - lo);
}

export interface BootstrapDiff {
  baseline: number;
  candidate: number;
  /** (candidate - baseline) / baseline */
  change: number;
  ci: [number, number];
  significant: boolean;
}

/**
 * Bootstrap CI of the relative change in a percentile between two independent samples,
 * resampling each run's requests (as `llmbench compare` does).
 */
export function bootstrapChange(
  base: Float64Array,
  cand: Float64Array,
  p: number,
  iterations = 2000,
  seed = 0,
): BootstrapDiff {
  const rand = mulberry32(seed);
  const b0 = percentileSelect(Float64Array.from(base), p);
  const c0 = percentileSelect(Float64Array.from(cand), p);
  const rb = new Float64Array(base.length);
  const rc = new Float64Array(cand.length);
  const changes = new Float64Array(iterations);
  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < rb.length; i++) rb[i] = base[(rand() * base.length) | 0]!;
    for (let i = 0; i < rc.length; i++) rc[i] = cand[(rand() * cand.length) | 0]!;
    const b = percentileSelect(rb, p);
    changes[it] = (percentileSelect(rc, p) - b) / b;
  }
  changes.sort();
  const ci: [number, number] = [
    percentileSorted(changes, 2.5),
    percentileSorted(changes, 97.5),
  ];
  return {
    baseline: b0,
    candidate: c0,
    change: (c0 - b0) / b0,
    ci,
    significant: ci[0] > 0 || ci[1] < 0,
  };
}

/** Counts of (x, y) pairs in a regular grid; values outside the ranges are clamped. */
export function histogram2d(
  x: Num,
  y: Num,
  nx: number,
  ny: number,
  xr: [number, number],
  yr: [number, number],
): Uint32Array {
  const out = new Uint32Array(nx * ny);
  const sx = nx / (xr[1] - xr[0] || 1);
  const sy = ny / (yr[1] - yr[0] || 1);
  for (let i = 0; i < x.length; i++) {
    let ix = ((x[i]! - xr[0]) * sx) | 0;
    let iy = ((y[i]! - yr[0]) * sy) | 0;
    if (ix < 0) ix = 0;
    else if (ix >= nx) ix = nx - 1;
    if (iy < 0) iy = 0;
    else if (iy >= ny) iy = ny - 1;
    const k = iy * nx + ix;
    out[k] = out[k]! + 1;
  }
  return out;
}
