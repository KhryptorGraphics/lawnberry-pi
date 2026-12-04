// Map imagery: free and open sources only, aerial by default, and the mower's own
// sharp NAIP tiles once an area has been downloaded. Run at both shell sizes.
// With F3_SHOTS_DIR set it also writes viewport captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

const SHOTS = process.env.F3_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]
const PROPRIETARY = /google|gstatic|arcgisonline|esri|mapbox|bing|virtualearth/i

async function expectShellIntact(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
  await expect(page.getByTestId('estop-button')).toBeInViewport()
}

for (const size of SIZES) {
  test.describe(`map imagery ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('maps open on public-domain aerial imagery and load nothing proprietary', async ({ page }) => {
      const backend = new MockBackend()
      const outside: string[] = []
      page.on('request', (r) => {
        if (PROPRIETARY.test(new URL(r.url()).hostname)) outside.push(r.url())
      })
      await launchApp(page, backend, '/maps')

      const panel = page.getByTestId('imagery-panel')
      await expect(panel).toContainText('USDA NAIP aerial imagery')
      await expect(panel).toContainText('Public domain')
      await expect(page.getByTestId('imagery-held')).toHaveText('No sharp imagery yet')
      await expect.poll(() => backend.tileRequests.usgs.length).toBeGreaterThan(0)
      expect(backend.tileRequests.usgs.every((u) => u.includes('USGSImageryOnly'))).toBe(true)
      // The USGS tiles stop at zoom 16; deeper views enlarge them instead of asking for more.
      expect(backend.tileRequests.usgs.every((u) => Number(/tile\/(\d+)\//.exec(u)?.[1]) <= 16)).toBe(true)
      // Nothing is held, so no local tile is asked for, and no road map either.
      expect(backend.tileRequests.local).toEqual([])
      expect(backend.tileRequests.other).toEqual([])
      expect(outside, 'no proprietary map host').toEqual([])
      await expectShellIntact(page)
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/maps-imagery-empty-${size.name}.png` })
    })

    test('a saved Google provider and key are not used', async ({ page }) => {
      const backend = new MockBackend()
      const outside: string[] = []
      page.on('request', (r) => {
        if (PROPRIETARY.test(new URL(r.url()).hostname)) outside.push(r.url())
      })
      await page.route('**/api/v2/settings/maps', (route) =>
        route.fulfill({
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify({ provider: 'google', style: 'satellite', api_key: 'a-saved-key', bypass_external: false }),
        })
      )
      await launchApp(page, backend, '/maps')
      await expect.poll(() => backend.tileRequests.usgs.length).toBeGreaterThan(0)
      expect(outside).toEqual([])
    })

    test('downloads an area, shows progress, then serves the sharp tiles from the mower', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/maps')

      await page.getByLabel('Latitude').fill('37.7749')
      await page.getByLabel('Longitude').fill('-122.4194')
      await page.getByLabel('Area').selectOption('100')
      await page.getByTestId('imagery-download-place').click()

      await expect(page.getByTestId('imagery-progress')).toContainText('blocks')
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/maps-imagery-downloading-${size.name}.png` })
      await expect(page.getByTestId('imagery-done')).toBeVisible({ timeout: 15_000 })
      await expect(page.getByTestId('imagery-held')).toContainText('1 area')

      const sent = backend.getRequests().find((r) => r.path === '/api/v2/map/imagery/download')
      expect(sent?.body.bbox).toHaveLength(4)
      expect(sent?.body.bbox[0]).toBeLessThan(-122.4194)
      expect(sent?.body.bbox[2]).toBeGreaterThan(-122.4194)

      // The editor opens at zoom 18 on that spot: the local layer now asks for zoom-19 tiles there.
      await expect.poll(() => backend.tileRequests.local.length, { timeout: 10_000 }).toBeGreaterThan(0)
      expect(backend.tileRequests.local.every((u) => /\/map-tiles\/naip\/19\/\d+\/\d+\.jpg$/.test(u))).toBe(true)
      await expectShellIntact(page)
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/maps-imagery-done-${size.name}.png` })
    })

    test('a bad place is refused next to the field, and a failed download gives the reason', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/maps')

      await page.getByLabel('Latitude').fill('north')
      await page.getByLabel('Longitude').fill('-122.4')
      await page.getByTestId('imagery-download-place').click()
      await expect(page.getByTestId('imagery-place-error')).toContainText('as numbers')
      expect(backend.getRequests().some((r) => r.path === '/api/v2/map/imagery/download')).toBe(false)

      backend.imageryFailure = 'The imagery server could not be reached: timeout'
      await page.getByLabel('Latitude').fill('37.7749')
      await page.getByTestId('imagery-download-place').click()
      await expect(page.getByTestId('imagery-failed')).toContainText('could not be reached', { timeout: 15_000 })
      await expect(page.getByTestId('imagery-held')).toHaveText('No sharp imagery yet')
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/maps-imagery-failed-${size.name}.png` })
    })

    test('the mission planner map uses the same aerial sources', async ({ page }) => {
      const backend = new MockBackend()
      backend.seedImageryRegion([-122.43, 37.77, -122.41, 37.78])
      const outside: string[] = []
      page.on('request', (r) => {
        if (PROPRIETARY.test(new URL(r.url()).hostname)) outside.push(r.url())
      })
      await launchApp(page, backend, '/mission-planner')
      await expect.poll(() => backend.tileRequests.usgs.length).toBeGreaterThan(0)
      await expect.poll(() => backend.tileRequests.local.length, { timeout: 10_000 }).toBeGreaterThan(0)
      expect(backend.tileRequests.other).toEqual([])
      expect(outside).toEqual([])
      await expectShellIntact(page)
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/mission-planner-aerial-${size.name}.png` })
    })
  })
}
