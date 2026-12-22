// Settings: the GPS policy tab (the mission fix gate's limits) against the real rules
// (mock-settings-extra.ts), and the Maps tab with open imagery only. Both shell sizes; with
// F3_SHOTS_DIR set, viewport captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { MockSettingsExtra } from './utils/mock-settings-extra'
import { launchApp } from './utils/test-setup'

const SHOTS = process.env.F3_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]

async function expectShellIntact(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
  const estop = page.getByTestId('estop-button')
  await expect(estop).toBeInViewport({ ratio: 1 })
  await estop.click({ trial: true, timeout: 3000 }) // fails if anything lies on top of it
}

async function openGpsTab(page: Page, backend: MockBackend) {
  await launchApp(page, backend, '/settings')
  await page.getByRole('tab', { name: 'GPS Policy' }).click()
  await expect(page.getByTestId('gps-saved-accuracy')).toBeVisible()
}

for (const size of SIZES) {
  test.describe(`settings gps policy ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('shows the saved policy, refuses an out-of-range value beside the field, then saves and re-reads', async ({
      page,
    }) => {
      const backend = new MockBackend()
      const extra = backend.use(new MockSettingsExtra())
      await openGpsTab(page, backend)

      await expect(page.getByTestId('gps-saved-accuracy')).toHaveText('2 m')
      await expect(page.getByTestId('gps-saved-age')).toHaveText('10 s')
      // Never saved: the gate is on config/limits.yaml, and the panel says so before anything else.
      await expect(page.getByTestId('gps-policy-state')).toContainText('Not saved: config limits')
      await expect(page.getByTestId('gps-policy-fallback')).toContainText(
        'the fix gate still runs on config/limits.yaml'
      )
      await expect(page.getByTestId('gps-range-max_accuracy_m')).toContainText(
        'Allowed 0.05 to 2 m; default 2 m'
      )
      await expect(page.getByTestId('gps-range-max_fix_age_s')).toContainText(
        'Allowed 1 to 120 s; default 10 s'
      )
      await expect(page.getByTestId('gps-policy-effect')).toContainText(
        'A saved, enabled policy is the mission fix gate'
      )
      await expect(page.locator('#gps-max-accuracy-m-applies')).toHaveText('Applies immediately')
      await expectShellIntact(page)
      // The panel, not the tab strip, at the top of the capture (the strip is a column on a phone).
      await page.getByTestId('gps-policy').evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/settings-gps-${size.name}.png` })

      const accuracy = page.getByLabel('Accuracy limit (m)')
      await accuracy.fill('60')
      await page.getByTestId('gps-policy-save').click()
      await expect(page.getByTestId('gps-error-max_accuracy_m')).toHaveText(
        'Enter a number from 0.05 to 2 m.'
      )
      await expect(accuracy).toHaveAttribute('aria-invalid', 'true')
      await expect(accuracy).toHaveAttribute('aria-describedby', /gps-max-accuracy-m-error/)
      expect(extra.policyPuts, 'nothing is sent while a field is out of range').toEqual([])
      await accuracy.evaluate((el) => el.scrollIntoView({ block: 'center' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/settings-gps-error-${size.name}.png` })

      await accuracy.fill('1.5')
      await page.getByLabel('Hold before pause (s)').fill('20')
      await page.getByRole('switch', { name: 'Use this policy for the fix gate' }).uncheck()
      await page.getByTestId('gps-policy-save').click()
      await expect(page.getByTestId('gps-policy-saved')).toContainText(
        '1.5 m and 20 s, policy off'
      )
      expect(extra.policyPuts).toEqual([{ enabled: false, max_accuracy_m: 1.5, max_fix_age_s: 20 }])
      await expect(page.getByTestId('gps-saved-accuracy')).toHaveText('1.5 m')
      await expect(page.getByTestId('gps-saved-enabled')).toContainText('Off')
      await expect(page.getByTestId('gps-policy-state')).toContainText('Off: config limits')
      await expect(page.getByTestId('gps-saved-at')).not.toContainText('defaults')
      await expect(page.getByTestId('gps-error-max_accuracy_m')).toHaveCount(0)
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
    })

    test('the mock answers a bad PUT with the backend body: field errors and unknown keys', async ({
      page,
    }) => {
      const backend = new MockBackend()
      backend.use(new MockSettingsExtra())
      await openGpsTab(page, backend)
      const answer = await page.evaluate(async () => {
        const r = await fetch('/api/v2/settings/gps-policy', {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ max_fix_age_s: 500, brightness: 3 }),
        })
        return { status: r.status, body: await r.json() }
      })
      expect(answer.status).toBe(422)
      expect(answer.body.errors).toEqual([
        { field: 'brightness', message: "Unknown setting 'brightness'." },
        { field: 'max_fix_age_s', message: 'max_fix_age_s must be a number from 1.0 to 120.0 s.' },
      ])
      expect(answer.body.detail).toBe(answer.body.errors[0].message)
    })

    test('the Maps tab offers open imagery only, and a saved Google provider is said to be unused', async ({
      page,
    }) => {
      const backend = new MockBackend()
      backend.use(new MockSettingsExtra())
      backend.setMapSettings({ provider: 'google', api_key: 'a-saved-key' })
      await launchApp(page, backend, '/settings')
      await page.getByRole('tab', { name: 'Maps' }).click()

      const style = page.getByLabel('Map Style')
      await expect(style).toHaveValue('satellite')
      await expect(style.locator('option')).toHaveText([
        'Aerial (USGS / NAIP, public domain)',
        'Aerial with labels (USGS)',
        'Street map (OpenStreetMap)',
        'Terrain (OpenTopoMap)',
      ])
      await expect(page.locator('#panel-maps')).not.toContainText(/Google Maps API key|billing/i)
      await expect(page.locator('#panel-maps select')).toHaveCount(1)
      await expect(page.getByTestId('maps-google-unused')).toContainText('not used')
      await expectShellIntact(page)
      await page.locator('#panel-maps').evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/settings-maps-${size.name}.png` })

      await style.selectOption('terrain')
      await page.getByRole('button', { name: 'Save maps settings' }).click()
      await expect(page.getByTestId('save-ok-maps')).toBeVisible()
      const put = backend
        .getRequests()
        .find((r) => r.method === 'PUT' && r.path === '/api/v2/settings/maps')
      expect(put?.body).toEqual({ style: 'terrain' })
    })
  })
}
