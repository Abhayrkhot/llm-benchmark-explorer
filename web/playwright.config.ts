import { defineConfig, devices } from "@playwright/test";

// BEX_URL points at a running server (e.g. the box preview through an SSH tunnel); otherwise
// Playwright starts `vite preview` on the built app.
const url = process.env.BEX_URL ?? "http://127.0.0.1:25174";

export default defineConfig({
  testDir: "e2e",
  timeout: 120_000,
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: { baseURL: url, viewport: { width: 1440, height: 900 }, trace: "retain-on-failure" },
  projects: [
    // CI and the box: headless Chromium, WebGL in software (SwiftShader). Conservative numbers.
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } },
    },
    // A GPU-backed browser: installed Google Chrome, hardware WebGL.
    {
      name: "chrome-gpu",
      use: {
        ...devices["Desktop Chrome"],
        channel: "chrome",
        viewport: { width: 1440, height: 900 },
        launchOptions: { args: ["--enable-gpu", "--ignore-gpu-blocklist"] },
      },
    },
  ],
  webServer: process.env.BEX_URL
    ? undefined
    : {
        command: "npx vite preview --port 25174 --strictPort",
        url,
        reuseExistingServer: true,
        timeout: 60_000,
      },
});
