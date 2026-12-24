// Coverage-plan preview on Maps and the Patterns card on Planning, against MockCoverage
// (the rules of backend/src/api/routers/coverage.py). Read-only: the preview may only
// GET /coverage/patterns and POST /coverage/preview. Both shell sizes; with F3_SHOTS_DIR
// set it writes viewport captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

const SHOTS = process.env.F3_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]

// A 60 m x 30 m lawn whose first corner is where the editor opens.
function lawn(lat = 37.7749, lng = -122.4194, eastM = 60, northM = 30) {
  const dLng = eastM / (111320 * Math.cos((lat * Math.PI) / 180))
  const dLat = northM / 111320
  const ring = [
    [lng, lat],
    [lng + dLng, lat],
    [lng + dLng, lat + dLat],
    [lng, lat + dLat],
    [lng, lat],
  ]
  return {
    zone_id: 'boundary_1',
    zone_type: 'boundary',
    name: 'Back lawn',
    geometry: { type: 'Polygon', coordinates: [ring] },
  }
}

function setup(withBoundary: boolean) {
  const backend = new MockBackend()
  if (withBoundary) backend.savedMap.zones.push(lawn())
  const coverage = backend.coverage
  return { backend, coverage }
}

async function expectShellIntact(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
  const estop = page.getByTestId('estop-button')
  await expect(estop).toBeInViewport({ ratio: 1 })
  await estop.click({ trial: true, timeout: 3000 })
  const box = (await estop.boundingBox())!
  const topmost = await page.evaluate(
    ([x, y]) => document.elementFromPoint(x, y)?.closest('[data-estop]') !== null,
    [box.x + box.width / 2, box.y + box.height / 2]
  )
  expect(topmost, 'E-stop is the topmost element at its centre').toBe(true)
}

/** Every write the page made after `from` is a preview POST: nothing else was asked of the mower. */
function expectOnlyPreviewWrites(backend: MockBackend, from: number) {
  const later = backend.getRequests().slice(from)
  const writes = later.filter((r) => r.method !== 'GET')
  expect(writes.length).toBeGreaterThan(0)
  expect(
    writes.map((r) => `${r.method} ${r.path}`).filter((w) => w !== 'POST /api/v2/coverage/preview')
  ).toEqual([])
  expect(
    later.some((r) => r.method !== 'GET' && /mission|planning|navigation|nav\//.test(r.path))
  ).toBe(false)
  const coverage = later
    .filter((r) => r.path.includes('coverage'))
    .map((r) => `${r.method} ${r.path}`)
  expect(new Set(coverage)).toEqual(new Set(['POST /api/v2/coverage/preview']))
}

/** A viewport capture once the page's load toast has gone, with `target` mid-screen. */
async function shot(page: Page, name: string, target: ReturnType<Page['locator']>) {
  if (!SHOTS) return
  await expect(
    page.locator('.toast, [role="status"]').filter({ hasText: 'Map settings loaded' })
  ).toHaveCount(0, { timeout: 6000 })
  await target.evaluate((el) => el.scrollIntoView({ block: 'center' }))
  await page.screenshot({ path: `${SHOTS}/${name}.png` })
}

const panel = (page: Page) => page.getByTestId('coverage-panel')
const planPath = (page: Page) => page.locator('.leaflet-overlay-pane path[stroke-dasharray="6 8"]')

async function openPreview(page: Page) {
  await expect(page.getByTestId('coverage-pattern')).toBeVisible()
  await page.getByTestId('coverage-preview').click()
}

for (const size of SIZES) {
  test.describe(`coverage preview ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('a saved boundary gives a drawn path and its numbers, and nothing else is sent', async ({
      page,
    }) => {
      const { backend, coverage } = setup(true)
      await launchApp(page, backend, '/maps')
      expect(
        backend
          .getRequests()
          .some((r) => r.method === 'GET' && r.path === '/api/v2/coverage/patterns')
      ).toBe(true)
      const before = backend.getRequests().length

      await openPreview(page)
      const results = page.getByTestId('coverage-results')
      await expect(results).toBeVisible()
      await expect(page.getByTestId('coverage-statement')).toHaveText(
        'This is a plan, not a recording.'
      )
      await expect(page.getByTestId('coverage-rows')).toHaveText(/^\d+$/)
      const rows = Number(await page.getByTestId('coverage-rows').textContent())
      expect(rows).toBeGreaterThan(20) // 30 m at 1.37 m
      await expect(page.getByTestId('coverage-length')).toHaveText(/ m$/)
      await expect(page.getByTestId('coverage-area')).toContainText('m²')
      await expect(page.getByTestId('coverage-time')).toContainText('at 0.8 m/s')
      await expect(page.getByTestId('coverage-match')).toContainText('Yes')
      expect(coverage.previews[0]).toEqual({
        zone_id: null,
        pattern: 'serpentine',
        spacing_m: null,
        overlap: null,
        angle_deg: null,
        ground_speed_ms: null,
      })

      await expect(planPath(page)).toHaveCount(1)
      await expect(page.getByTestId('plan-legend')).toContainText('Planned path (preview)')
      await expect(page.locator('.lb-plan-end--start')).toHaveCount(1)
      await expect(page.locator('.lb-plan-end--end')).toHaveCount(1)
      expectOnlyPreviewWrites(backend, before)
      await shot(page, `coverage-results-${size.name}`, results)
      await shot(page, `coverage-map-path-${size.name}`, planPath(page))

      // The drawn path takes no clicks: in Boundary mode a click on it adds a vertex.
      await page.getByTitle('Draw or edit outer boundary').click()
      await planPath(page).scrollIntoViewIfNeeded()
      const box = (await planPath(page).boundingBox())!
      await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2)
      await expect(page.locator('.floating-toolbar')).toBeVisible()
      await expect(page.locator('.unsaved-badge')).toBeVisible()
      await expect(page.getByTestId('coverage-unsaved')).toContainText(
        'uses the map saved on the mower'
      )
      await expectShellIntact(page)
    })

    test('a wider spacing gives fewer passes and a shorter path', async ({ page }) => {
      const { backend, coverage } = setup(true)
      await launchApp(page, backend, '/maps')
      await openPreview(page)
      await expect(page.getByTestId('coverage-results')).toBeVisible()
      const rows0 = Number(await page.getByTestId('coverage-rows').textContent())
      const len0 = await page.getByTestId('coverage-length').textContent()
      const before = backend.getRequests().length

      await page.getByTestId('coverage-param-spacing_m').fill('2')
      await expect
        .poll(async () => Number(await page.getByTestId('coverage-rows').textContent()))
        .toBeLessThan(rows0)
      await expect(page.getByTestId('coverage-length')).not.toHaveText(len0!)
      const rows1 = Number(await page.getByTestId('coverage-rows').textContent())
      expect(rows1).toBeGreaterThan(12)
      expect(rows1).toBeLessThan(18) // 30 m at 2 m
      expect(coverage.previews.at(-1).spacing_m).toBe(2)
      await expect(page.getByTestId('coverage-match')).toContainText('No')
      expectOnlyPreviewWrites(backend, before)
      await expectShellIntact(page)
    })

    test("an out-of-range spacing shows the backend's sentence beside the field and removes the path", async ({
      page,
    }) => {
      const { backend } = setup(true)
      await launchApp(page, backend, '/maps')
      await openPreview(page)
      await expect(planPath(page)).toHaveCount(1)

      await page.getByTestId('coverage-param-spacing_m').fill('9')
      const error = page.getByTestId('coverage-error-spacing_m')
      await expect(error).toHaveText('spacing_m must be a number from 0.1 to 5.0.')
      await expect(page.getByTestId('coverage-param-spacing_m')).toHaveAttribute(
        'aria-invalid',
        'true'
      )
      await expect(planPath(page)).toHaveCount(0)
      await expect(page.getByTestId('plan-legend')).toHaveCount(0)
      await error.scrollIntoViewIfNeeded()
      await expectShellIntact(page)
      await shot(page, `coverage-field-error-${size.name}`, error)
    })

    test('no saved boundary: the recovery is said, and no path is drawn', async ({ page }) => {
      const { backend } = setup(false)
      await launchApp(page, backend, '/maps')
      await openPreview(page)
      const error = page.getByTestId('coverage-error')
      await expect(error).toContainText('No boundary is saved on the map, so there is nothing to plan.')
      await expect(error).toContainText('Draw and save a boundary first.')
      await expect(planPath(page)).toHaveCount(0)
      await error.scrollIntoViewIfNeeded()
      await expectShellIntact(page)
      await shot(page, `coverage-no-boundary-${size.name}`, error)
    })

    test('the Patterns card lists the registry and links to the preview', async ({ page }) => {
      const { backend } = setup(true)
      await launchApp(page, backend, '/planning')
      await page.getByRole('tab', { name: 'Patterns' }).click()
      const card = page.getByTestId('patterns-card')
      await expect(page.getByTestId('pattern-serpentine-missions')).toHaveText(
        'Every mission uses this pattern.'
      )
      await expect(page.getByTestId('pattern-boustrophedon_shapely-preview')).toContainText(
        "The 'shapely' package is not installed"
      )
      await expect(page.getByTestId('patterns-unsupported')).toContainText(
        'headland_passes - The planner lays as many laps along the edge as the turns of the rows need.'
      )
      await expect(page.getByTestId('patterns-recorded')).toHaveText(
        'A pattern recorded from a manual drive is not available yet: the backend cannot replay a recorded drive.'
      )
      await expect(card).not.toContainText('%')
      await expectShellIntact(page)
      await shot(page, `patterns-card-${size.name}`, card)
      await page.getByTestId('patterns-maps-link').click()
      await expect(page).toHaveURL(/\/maps/)
      await expect(panel(page)).toBeVisible()
    })
  })
}
