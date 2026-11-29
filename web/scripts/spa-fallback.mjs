// GitHub Pages has no rewrites. Copy index.html to each route's directory so deep links are
// served with status 200, and to 404.html for anything else.
import { copyFileSync, mkdirSync } from "node:fs";

for (const route of ["serving", "explore", "training", "runs", "reports"]) {
  mkdirSync(`dist/${route}`, { recursive: true });
  copyFileSync("dist/index.html", `dist/${route}/index.html`);
}
copyFileSync("dist/index.html", "dist/404.html");
