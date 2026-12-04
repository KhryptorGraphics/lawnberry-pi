// Visual QA captures for the F4 pass (shared not-available block, stop not confirmed, stored
// secrets, status-bar pills, coverage preview on Mission Planner, Teach). Not part of the normal
// suite: it only runs with F4_SHOTS_DIR set, and writes VIEWPORT captures (never full-page:
// a full-page capture paints the fixed E-stop dock in the wrong place).
import { test, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { MockSettingsExtra } from './utils/mock-settings-extra'
import { boundaryWithFloat, figureEight } from './utils/mock-teach'
import { launchApp } from './utils/test-setup'

const DIR = process.env.F4_SHOTS_DIR
const HOME: [number, number] = [37.7749, -122.4194]
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]
test.skip(!DIR, 'set F4_SHOTS_DIR to capture')

for (const size of SIZES) {
  test.describe(`f4 shots ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })
    const shot = async (page: Page, name: string, testid?: string) => {
      if (testid) await page.getByTestId(testid).first().scrollIntoViewIfNeeded().catch(() => undefined)
      await page.waitForTimeout(400)
      await page.screenshot({ path: `${DIR}/${name}-${size.name}.png` })
    }

    test('teach', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/teach')
      await shot(page, 'teach-1-idle')
      await page.getByTestId('teach-name').fill('Back lawn')
      await page.getByTestId('teach-start-btn').click()
      const lap = boundaryWithFloat(HOME)
      const floatAt = lap.findIndex((s) => s.rtk === 'float')
      backend.teach.feed(lap.slice(0, floatAt + 30))
      await page.getByTestId('teach-quality-warning').waitFor()
      await shot(page, 'teach-2-recording-float-warning')
      await shot(page, 'teach-3-recording-counts', 'teach-reasons')
      await page.getByTestId('teach-discard').waitFor({ state: 'detached' }).catch(() => undefined)
      await page.getByTestId('teach-stop').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Stop and review' }).click()
      await page.getByTestId('teach-discard').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Discard' }).click()
      await page.getByTestId('teach-name').fill('Eight')
      await page.getByTestId('teach-start-btn').click()
      backend.teach.feed(figureEight(HOME))
      await page.getByTestId('teach-stop').click()
      await shot(page, 'teach-4-stop-confirm')
      await page.getByRole('alertdialog').getByRole('button', { name: 'Stop and review' }).click()
      await page.getByTestId('teach-problem-self_intersection').waitFor()
      await shot(page, 'teach-5-review-map')
      await shot(page, 'teach-6-review-problems', 'teach-problems')
      await page.evaluate(() => document.documentElement.setAttribute('data-theme', 'pro'))
      await shot(page, 'teach-7-review-sunlight', 'teach-problems')
      await page.evaluate(() => window.scrollTo(0, 0))
      await shot(page, 'teach-8-map-sunlight')
    })

    test('settings secrets', async ({ page }) => {
      const backend = new MockBackend()
      backend.use(new MockSettingsExtra())
      backend.seedSettings('remote', { cloudflare_token: 'cf-tunnel-token-abcdef9f3c', ngrok_token: '' })
      await launchApp(page, backend, '/settings')
      await page.getByRole('tab', { name: 'Remote Access' }).click()
      await page.getByRole('button', { name: 'Replace cloudflare token' }).click()
      await shot(page, 'settings-secrets', 'secrets-remote')
    })

    test('tractor: stop not confirmed, position trust', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTelemetry({
        position: { latitude: 37.7749, longitude: -122.4194, accuracy: 0.02, satellites: 14, hdop: 0.9, rtk_status: 'RTK_FIXED', fix_state: 'stale', age_s: 7.4, stale: true, heading: null, heading_source: 'none', heading_uncertainty_deg: null, heading_age_s: null, heading_reason: 'No heading: no GPS track yet. Drive the mower forward a few metres in a straight line by hand; GPS then gives its direction of travel.' },
      })
      backend.setTractorState({
        stop_unconfirmed: true,
        stop_unconfirmed_for: ['left_lever'],
        engine: 'running',
        engine_kill_output: false,
      })
      await launchApp(page, backend, '/tractor')
      await shot(page, 'tractor-1-stop-unconfirmed')
      await shot(page, 'tractor-2-engine-na', 'engine-kill-missing')
      await shot(page, 'tractor-3-position-trust', 'position-trust')
    })

    test('mission planner: preview and trust; status bar pills', async ({ page }) => {
      const backend = new MockBackend()
      const s = backend.schedules.seedSchedule({ name: 'Front lawn' })
      backend.schedules.makeDue(s.id)
      const rows = backend.diagnostics.summary.services as any[]
      if (rows[0]) Object.assign(rows[0], { state: 'failed', available: true })
      await launchApp(page, backend, '/mission-planner')
      await shot(page, 'mission-1-top')
      await shot(page, 'mission-2-preview', 'coverage-preview')
      await launchApp(page, backend, '/controllers')
      await shot(page, 'controllers-top')
    })
  })
}
