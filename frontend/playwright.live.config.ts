/// <reference types="node" />

// Live smoke: the real dashboard against a real backend running in SIM_MODE=1.
// It is NOT part of `npx playwright test` (that config's testDir is tests/e2e).
//
//   LB_LIVE_BASE_URL=http://127.0.0.1:15173 npx playwright test -c playwright.live.config.ts
//
// The URL must serve the built dashboard with /api (HTTP and WebSocket) proxied
// to the SIM backend, e.g. `BACKEND_URL=http://127.0.0.1:18081 npx vite preview
// --host 127.0.0.1 --port 15173 --strictPort`. The specs skip themselves when
// LB_LIVE_BASE_URL is unset. They drive actuators through the API: never point
// this at the mower.
import { defineConfig, devices } from '@playwright/test'

export default defineConfig({
  testDir: './tests/e2e-live',
  fullyParallel: false,
  workers: 1, // one backend, one tractor state
  timeout: 120_000,
  expect: { timeout: 8_000 },
  reporter: [['list']],
  use: {
    baseURL: process.env.LB_LIVE_BASE_URL,
    headless: true,
    actionTimeout: 15_000,
    navigationTimeout: 15_000,
    trace: 'off',
    video: 'off',
    screenshot: 'off',
  },
  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        launchOptions: {
          ...(process.env.LB_CHROME_PATH ? { executablePath: process.env.LB_CHROME_PATH } : {}),
          args: [
            '--disable-dev-shm-usage',
            '--no-sandbox',
            '--disable-gpu',
            '--use-gl=swiftshader',
          ],
        },
      },
    },
  ],
})
