/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// Visual QA captures for the F2b pass. Not part of the normal suite: it runs only when
// F2B_SHOTS_DIR is set, and writes VIEWPORT captures (never full-page: a full-page capture
// paints the sticky E-stop dock in the middle of the page).
import { test } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'
import { latchedPeerBack } from '../unit/helpers/controllersFixtures'

const DIR = process.env.F2B_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]

test.skip(!DIR, 'set F2B_SHOTS_DIR to capture')

for (const size of SIZES) {
  test.describe(`shots ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    const scrollShots = async (page: any, name: string, steps: number) => {
      for (let i = 0; i < steps; i += 1) {
        await page.evaluate((n: number) => window.scrollTo(0, n * Math.round(window.innerHeight * 0.75)), i)
        await page.waitForTimeout(250)
        await page.screenshot({ path: `${DIR}/${name}-${size.name}-${i + 1}.png` })
      }
    }

    const situations: Array<[string, (b: MockBackend) => void]> = [
      ['sim-ok', (b) => b.setControllers('sim-ok')],
      ['unconfigured', (b) => b.setControllers('unconfigured')],
      ['peer-lost', (b) => b.setControllers('peer-lost')],
      ['latched-peer-back', (b) => b.setControllers(latchedPeerBack())],
    ]
    for (const [name, apply] of situations) {
      test(`controllers ${name}`, async ({ page }) => {
        const backend = new MockBackend()
        apply(backend)
        await launchApp(page, backend, '/controllers')
        await page.waitForTimeout(1500)
        await scrollShots(page, `controllers-${name}`, size.name === 'phone' ? 4 : 2)
      })
    }

    // The lower panels of /controllers, each scrolled to its heading (the scroll steps above stop in the link panel).
    for (const [situationName, apply] of [situations[0], situations[1]] as Array<[string, (b: MockBackend) => void]>) {
      test(`controllers ${situationName}: cards, mux, HaLow, power`, async ({ page }) => {
        const backend = new MockBackend()
        apply(backend)
        await launchApp(page, backend, '/controllers')
        await page.waitForTimeout(1500)
        for (const id of ['ctrl-local-title', 'ctrl-peer-title', 'mux-title', 'halow-title', 'power-title']) {
          await page.locator(`#${id}`).scrollIntoViewIfNeeded()
          await page.evaluate(() => window.scrollBy(0, -60))
          await page.waitForTimeout(250)
          await page.screenshot({ path: `${DIR}/controllers-${situationName}-${id}-${size.name}.png` })
        }
      })
    }

    test('settings: security and remote access tabs, backend profile', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/settings')
      await page.waitForTimeout(1200)
      await page.getByRole('tab', { name: 'System' }).click()
      await page.locator('[data-testid="backend-profile"]').scrollIntoViewIfNeeded()
      await page.waitForTimeout(250)
      await page.screenshot({ path: `${DIR}/settings-profile-${size.name}.png` })
      await page.getByRole('tab', { name: 'Security' }).click()
      await page.waitForTimeout(250)
      await page.screenshot({ path: `${DIR}/settings-security-${size.name}.png` })
    })

    test('dashboard (battery card)', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ enabled: false })
      await launchApp(page, backend, '/')
      await page.waitForTimeout(1500)
      await page.locator('.power-card').scrollIntoViewIfNeeded()
      await page.evaluate(() => window.scrollBy(0, -80))
      await page.waitForTimeout(250)
      await page.screenshot({ path: `${DIR}/dashboard-${size.name}-1.png` })
    })

    test('dashboard (no power reading)', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ enabled: false })
      backend.setPower({ ...backend.power, simulated: false, channels: backend.power.channels.map((c: any) => (c.channel === 3 ? { ...c, state: 'unavailable', voltage_v: null, current_a: null, power_w: null, age_s: null, detail: 'The INA3221 is not online.' } : c)) })
      backend.setTelemetry({ battery: { percentage: 0, voltage: 0 } })
      await launchApp(page, backend, '/')
      await page.waitForTimeout(1500)
      await page.locator('.power-card').scrollIntoViewIfNeeded()
      await page.evaluate(() => window.scrollBy(0, -80))
      await page.waitForTimeout(250)
      await page.screenshot({ path: `${DIR}/dashboard-nopower-${size.name}-1.png` })
    })

    test('tractor (with the backend state additions)', async ({ page }) => {
      const backend = new MockBackend()
      backend.tractor.additions = true
      backend.setTractorState({ authorized: true, engine: 'running' })
      await launchApp(page, backend, '/tractor')
      await page.waitForTimeout(1500)
      await scrollShots(page, 'tractor', size.name === 'phone' ? 3 : 2)
    })

    for (const [route, name] of [['/rtk', 'rtk'], ['/telemetry', 'telemetry'], ['/ai', 'ai'], ['/settings', 'settings']] as const) {
      test(name, async ({ page }) => {
        const backend = new MockBackend()
        await launchApp(page, backend, route)
        await page.waitForTimeout(1800)
        await scrollShots(page, name, 1)
      })
    }
  })
}
