const { defineConfig } = require("@playwright/test");

// Against the development server (tests/devserver.py, the real panel on fakes), or, with
// PI5PANEL_URL set, against a running panel (the live Pi; then PI5PANEL_PASSWORD is needed).
const external = process.env.PI5PANEL_URL;
const port = Number(process.env.PI5PANEL_DEV_PORT || 4173);

// Development servers that make the fake backend answer differently, for the stereo
// camera's other states (the Vision tab must be honest in each).
const variants = {
  dark: ["--dark-camera"],
  failed: ["--stereo-state", "failed"],
  disabled: ["--stereo-state", "disabled"],
  missing: ["--no-stereo"],
  refused: ["--stereo-refuse", "newest frame is 3.4 s old"],
};
const variantPorts = Object.fromEntries(Object.keys(variants).map((name, i) => [name, port + 1 + i]));
process.env.PI5PANEL_VARIANT_PORTS = JSON.stringify(variantPorts);

module.exports = defineConfig({
  testDir: ".",
  testMatch: "*.spec.js",
  timeout: 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    baseURL: external || `http://127.0.0.1:${port}`,
    colorScheme: "light",
    screenshot: "off",
    // CI uses the browser the Playwright image ships; locally PI5PANEL_CHROMIUM may name another.
    launchOptions: { executablePath: process.env.PI5PANEL_CHROMIUM || undefined },
  },
  projects: [
    { name: "phone-390", use: { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true } },
    { name: "desktop-1365", use: { viewport: { width: 1365, height: 900 } } },
  ],
  webServer: external
    ? undefined
    : [
        {
          command: `python3 ../devserver.py --port ${port}`,
          url: `http://127.0.0.1:${port}/api/session`,
          reuseExistingServer: !process.env.CI,
          timeout: 30_000,
        },
        ...Object.entries(variants).map(([name, flags]) => ({
          command: `python3 ../devserver.py --port ${variantPorts[name]} ${flags.map((f) => JSON.stringify(f)).join(" ")}`,
          url: `http://127.0.0.1:${variantPorts[name]}/api/session`,
          reuseExistingServer: !process.env.CI,
          timeout: 30_000,
        })),
      ],
});
