declare module "plotly.js/lib/core" {
  import type * as P from "plotly.js";
  const Plotly: typeof P & { register(modules: unknown[]): void };
  export default Plotly;
}
declare module "plotly.js/lib/bar" {
  const m: unknown;
  export default m;
}
declare module "plotly.js/lib/heatmap" {
  const m: unknown;
  export default m;
}
declare module "plotly.js/lib/scattergl" {
  const m: unknown;
  export default m;
}
