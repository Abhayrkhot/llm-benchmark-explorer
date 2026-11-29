/**
 * A partial Plotly bundle: only the trace types the explorer draws are registered, which keeps
 * the chart code a fraction of the full library.
 */
import Plotly from "plotly.js/lib/core";
import bar from "plotly.js/lib/bar";
import heatmap from "plotly.js/lib/heatmap";
import scattergl from "plotly.js/lib/scattergl";

Plotly.register([bar, heatmap, scattergl]);

export default Plotly;
