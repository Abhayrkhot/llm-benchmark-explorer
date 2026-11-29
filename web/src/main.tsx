import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { applyTheme, savedTheme } from "./theme";
import "./styles.css";
import { dataWorker } from "./data/client";

applyTheme(savedTheme());
dataWorker(); // start the worker (and its dataset fetch) before React renders
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
