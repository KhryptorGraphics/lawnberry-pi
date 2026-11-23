// Teach-and-repeat end to end, against a mock that applies the recorder's rules to the
// position samples a spec feeds it (tests/e2e/utils/mock-teach.ts). Three recorded tracks:
// a clean boundary, a figure of eight, and a lap with an RTK float stretch.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { boundaryWithFloat, cleanBoundary, figureEight, driveLegs } from './utils/mock-teach'
import { launchApp } from './utils/test-setup'

const HOME: [number, number] = [37.7749, -122.4194]
const SIZES = [
  { width: 360, height: 740 },
  { width: 1280, height: 800 },
]
const dialog = (page: Page) => page.getByRole('alertdialog')

async function startRecording(
  page: Page,
  kind: 'boundary' | 'exclusion' | 'path',
  name: string,
  allowFloat = false
) {
  // The radio fills its 44 px label; press the label, as a finger would.
  await page.locator('label.teach__kind', { has: page.getByTestId(`teach-kind-${kind}`) }).click()
  await expect(page.getByTestId(`teach-kind-${kind}`)).toBeChecked()
  await page.getByTestId('teach-name').fill(name)
  if (allowFloat) await page.getByTestId('teach-allow-float').check()
  await page.getByTestId('teach-start-btn').click()
  await expect(page.getByTestId('teach-recording')).toBeVisible()
}
async function stopAndReview(page: Page) {
  await page.getByTestId('teach-stop').click()
  await dialog(page).getByRole('button', { name: 'Stop and review' }).click()
  await expect(page.getByTestId('teach-review')).toBeVisible()
}
/** Nothing the page sent could move the mower: only recorder routes are ever written to. */
function expectOnlyRecorderWrites(backend: MockBackend) {
  const writes = backend
    .getRequests()
    .filter((r) => r.method !== 'GET')
    .map((r) => `${r.method} ${r.path}`)
  expect(writes.filter((w) => !w.includes('/api/v2/teach/'))).toEqual([])
}
/** The shell E-stop is on top at its own centre, and the action bar ends above the dock. */
async function expectEstopClear(page: Page) {
  const r = await page.evaluate(() => {
    const b = document.querySelector('[data-testid="estop-button"]')!.getBoundingClientRect()
    const top = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2)
    const bar = document.querySelector('[data-testid="teach-bar"]')!.getBoundingClientRect()
    const dock = document.querySelector('.app-dock')!.getBoundingClientRect()
    return {
      onTop: !!top?.closest('[data-estop]'),
      barBottom: bar.bottom,
      dockTop: dock.top,
      overflow: document.documentElement.scrollWidth - window.innerWidth,
    }
  })
  expect(r.onTop, 'the E-stop is the top element at its centre').toBe(true)
  // Sticky on a phone or tablet (it must stop above the dock); on a wide screen it sits in the page flow.
  if ((page.viewportSize()?.width ?? 0) < 1024)
    expect(r.barBottom, 'the action bar ends above the dock').toBeLessThanOrEqual(r.dockTop + 0.5)
  expect(r.overflow, 'no horizontal scroll').toBeLessThanOrEqual(0)
}

for (const size of SIZES) {
  test.describe(`Teach at ${size.width}x${size.height}`, () => {
    test.beforeEach(async ({ page }) => {
      await page.setViewportSize(size)
    })

    test('a clean boundary: record, review with the simplify slider, save into the map; nothing is started', async ({
      page,
    }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/teach')
      await expect(page.getByTestId('teach-fix')).toContainText('Good: recorded')
      await expectEstopClear(page)

      await startRecording(page, 'boundary', 'Back lawn')
      backend.teach.feed(cleanBoundary(HOME))
      await expect(page.getByTestId('teach-points')).not.toHaveText('0')
      await expect(page.getByTestId('teach-distance')).toContainText(/3\d\.\d m/) // about 39.7 m of a 40 m lap
      await expect(page.getByTestId('teach-rejected')).toHaveText('0')
      await expect(page.locator('.teach-map path.teach-trace')).toHaveCount(1)
      // 44 px targets in the bar, and it never reaches the dock.
      for (const id of ['teach-pause', 'teach-stop']) {
        const box = await page.getByTestId(id).boundingBox()
        expect(box!.height).toBeGreaterThanOrEqual(44)
      }
      await expectEstopClear(page)

      await stopAndReview(page)
      await expect(page.getByTestId('teach-review-area')).toHaveText(/9[0-9] m²/) // 12 x 8 m
      // 0.3 m short of the start, plus up to one 0.25 m spacing that was not stored.
      await expect(page.getByTestId('teach-review-gap')).toHaveText(/0\.[3-5]\d m/)
      await expect(page.getByTestId('teach-no-problems')).toBeVisible()
      const before = Number(
        (await page.getByTestId('teach-review-points').innerText()).split(' ')[0]
      )
      // The slider is a native range: End takes it to 1 m and the shape is redrawn with fewer points.
      await page.getByTestId('teach-tolerance').focus()
      await page.keyboard.press('End')
      await expect
        .poll(async () =>
          Number((await page.getByTestId('teach-review-points').innerText()).split(' ')[0])
        )
        .toBeLessThanOrEqual(before)
      await expect(page.getByTestId('teach-review-points')).toContainText(/^[4-6] kept of/)
      await expect(page.locator('.teach-map path.teach-review')).toHaveCount(1)
      await expectEstopClear(page)

      await page.getByTestId('teach-save').click()
      await expect(dialog(page)).toContainText('Saving starts nothing')
      await dialog(page).getByRole('button', { name: 'Save' }).click()
      await expect(page.getByTestId('teach-saved')).toContainText('Nothing was started.')
      const zone = backend.savedMap.zones.find((z: any) => z.zone_type === 'boundary')
      expect(zone.name).toBe('Back lawn')
      expect(zone.geometry.coordinates[0].length).toBeGreaterThanOrEqual(5)
      expectOnlyRecorderWrites(backend)
      expect(backend.unknownRequests).toEqual([])
    })

    test('a figure of eight is refused: Save is locked and the crossing is named and shown', async ({
      page,
    }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/teach')
      await startRecording(page, 'boundary', 'Eight')
      backend.teach.feed(figureEight(HOME))
      await expect(page.getByTestId('teach-points')).not.toHaveText('0')
      await stopAndReview(page)
      await expect(page.getByTestId('teach-problem-self_intersection')).toContainText(
        'Must be fixed'
      )
      await expect(page.getByTestId('teach-problem-self_intersection')).toContainText(
        'crosses itself'
      )
      await expect(page.getByTestId('teach-save')).toBeDisabled()
      await expect(page.getByTestId('teach-cannot-save')).toBeVisible()
      await expect(page.locator('.teach-map path.teach-problem')).toHaveCount(1)
      await page
        .getByTestId('teach-problem-self_intersection')
        .getByRole('button', { name: 'Show on the map' })
        .click()
      // Discard asks first, and Keep it keeps it.
      await page.getByTestId('teach-discard').click()
      await dialog(page).getByRole('button', { name: 'Keep it' }).click()
      await expect(page.getByTestId('teach-review')).toBeVisible()
      await page.getByTestId('teach-discard').click()
      await dialog(page).getByRole('button', { name: 'Discard' }).click()
      await expect(page.getByTestId('teach-start')).toBeVisible()
      expect(backend.savedMap.zones).toEqual([])
      expectOnlyRecorderWrites(backend)
    })

    test('a float stretch: not recorded and warned about by default; recorded and flagged when allowed', async ({
      page,
    }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/teach')
      const lap = boundaryWithFloat(HOME)
      const floatAt = lap.findIndex((s) => s.rtk === 'float')
      const lastFloat = lap.length - 1 - [...lap].reverse().findIndex((s) => s.rtk === 'float')

      await startRecording(page, 'boundary', 'Float lap')
      backend.teach.feed(lap.slice(0, floatAt + 30)) // the mower is now in the float stretch
      const warning = page.getByTestId('teach-quality-warning')
      await expect(warning).toContainText('Points are not being recorded.')
      await expect(warning).toHaveAttribute('role', 'alert')
      await expect(page.getByTestId('teach-reasons')).toContainText('30 × RTK float (not allowed)')
      await expect(page.getByTestId('teach-fix')).toContainText('Not recorded')
      await expectEstopClear(page)
      backend.teach.feed(lap.slice(floatAt + 30))
      await expect(warning).toHaveCount(0) // fixed again: the alert goes
      await expect(page.getByTestId('teach-rejected')).toHaveText(String(lastFloat - floatAt + 1))
      await stopAndReview(page)
      // The float stretch left a hole of about 8 m in the lap, but the shape still closes.
      await expect(page.getByTestId('teach-review-area')).toBeVisible()
      await page.getByTestId('teach-discard').click()
      await dialog(page).getByRole('button', { name: 'Discard' }).click()

      await startRecording(page, 'boundary', 'Float lap 2', true)
      backend.teach.feed(lap)
      await expect(page.getByTestId('teach-float-count')).toContainText('RTK float (flagged)')
      await expect(page.getByTestId('teach-rejected')).toHaveText('0')
      await expect(page.locator('.teach-map path.teach-float')).toHaveCount(1)
      await stopAndReview(page)
      await expect(page.getByTestId('teach-problem-float_points')).toContainText('Check')
      await expect(page.getByTestId('teach-save')).toBeEnabled()
      expectOnlyRecorderWrites(backend)
    })

    test('a path is saved as a job; a backend restart leaves the recording paused with its points', async ({
      page,
    }) => {
      const backend = new MockBackend()
      backend.savedMap.zones.push({
        zone_id: 'boundary_1',
        zone_type: 'boundary',
        name: 'Lawn',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              ...cleanBoundary(HOME)
                .filter((_, i) => i % 40 === 0)
                .map((s) => [s.lon, s.lat]),
              [HOME[1], HOME[0]],
            ],
          ],
        },
      })
      await launchApp(page, backend, '/teach')
      await startRecording(page, 'path', 'Fence run')
      const run = driveLegs(HOME, [
        [2, 2],
        [10, 2],
        [10, 6],
      ])
      backend.teach.feed(run.slice(0, 60))
      await expect(page.getByTestId('teach-points')).not.toHaveText('0')
      const held = Number(await page.getByTestId('teach-points').innerText())

      backend.teach.restart()
      await expect(page.getByTestId('teach-restarted')).toContainText(
        'restarted during this recording'
      )
      backend.teach.feed(run.slice(60, 80)) // paused: the mower moved, nothing is recorded
      await expect(page.getByTestId('teach-points')).toHaveText(String(held))
      await page.getByTestId('teach-resume').click()
      await expect(page.getByTestId('teach-restarted')).toHaveCount(0)
      backend.teach.feed(run.slice(80))
      await expect
        .poll(async () => Number(await page.getByTestId('teach-points').innerText()))
        .toBeGreaterThan(held)

      await stopAndReview(page)
      await expect(page.getByTestId('teach-review-length')).toBeVisible()
      await page.getByTestId('teach-save').click()
      await dialog(page).getByRole('button', { name: 'Save' }).click()
      await expect(page.getByTestId('teach-saved')).toContainText('a planning job')
      // The planning start now drives a taught path through the gated mission start: no "cannot run" notice.
      await expect(page.getByTestId('teach-path-not-runnable')).toHaveCount(0)
      expect(backend.teach.savedJobs[0]).toMatchObject({
        kind: 'taught_path',
        id: expect.stringMatching(/^teach-/),
      })
      expect(backend.teach.savedJobs).toHaveLength(1)
      expectOnlyRecorderWrites(backend)
    })

    test('a status that cannot be read is said so with a retry; Teach is in the nav and the command palette', async ({
      page,
    }) => {
      const backend = new MockBackend()
      backend.teach.statusFailure = 500
      await launchApp(page, backend, '/teach')
      await expect(page.getByTestId('teach-status-error')).toContainText('Recorder status')
      backend.teach.statusFailure = null
      await page.getByTestId('teach-status-error').getByRole('button', { name: 'Retry' }).click()
      await expect(page.getByTestId('teach-status-error')).toHaveCount(0)
      // Starting without a name is refused on the page, with the reason by the field.
      await page.getByTestId('teach-start-btn').click()
      await expect(page.locator('#teach-name-help')).toContainText('Give the recording a name')
      await expect(page.getByTestId('teach-name')).toBeFocused()
      expect(backend.getRequests().filter((r) => r.method === 'POST')).toEqual([])
      await expect(page.locator('a[href="/teach"]').first()).toBeAttached()
      await expectEstopClear(page)
    })
  })
}
