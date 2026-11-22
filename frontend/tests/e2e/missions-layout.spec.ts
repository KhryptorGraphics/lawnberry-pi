// Missions after an E-stop, and the phone layouts of Mission Planner, Planning
// and Docs search. Mocked backend only (tests/e2e/utils/tractor-sim.ts).
// LB_SHOT_DIR=<dir> also writes a full-page screenshot per page and size.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

const SIZES = [
  { name: '360x740', width: 360, height: 740 },
  { name: '1280x800', width: 1280, height: 800 },
]
const SHOT_DIR = process.env.LB_SHOT_DIR

async function shot(page: Page, name: string, size: string) {
  if (!SHOT_DIR) return
  await page.screenshot({ path: `${SHOT_DIR}/${name}-${size}.png`, fullPage: true })
  // What is on screen right now, dock included: a full-page capture paints the sticky dock mid-page.
  await page.screenshot({ path: `${SHOT_DIR}/${name}-${size}-view.png` })
}

async function noHorizontalScroll(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
}

/** The control is fully above the E-stop dock when scrolled into view. */
async function reachableAboveDock(page: Page, testid: string) {
  const el = page.getByTestId(testid)
  // Scroll it to the middle of the viewport: the sticky dock only ever covers the edge.
  await el.evaluate((node) => node.scrollIntoView({ block: 'center' }))
  const box = (await el.boundingBox())!
  const dock = (await page.locator('.app-dock').boundingBox())!
  expect(box.y + box.height, `${testid} bottom edge is above the dock`).toBeLessThanOrEqual(dock.y + 1)
  expect(box.height, `${testid} is a 44 px target`).toBeGreaterThanOrEqual(43)
}

const waypoints = [
  { id: 'a', lat: 37.7749, lon: -122.4194, blade_on: false, speed: 50 },
  { id: 'b', lat: 37.775, lon: -122.4193, blade_on: false, speed: 50 },
]

function seedMission(backend: MockBackend, status: string) {
  backend.tractor.missions = [{ id: 'm1', name: 'Front lawn', waypoints, created_at: '2026-11-22T00:00:00Z' }]
  backend.tractor.missionStatuses = {
    m1: { mission_id: 'm1', status, current_waypoint_index: 1, completion_percentage: 50 },
  }
}

for (const size of SIZES) {
  test.describe(`Missions at ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('an E-stop parks a running mission as paused; resume needs an explicit, confirmed step', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'running' })
      seedMission(backend, 'running')
      await launchApp(page, backend, '/mission-planner')
      await expect(page.getByTestId('mission-status-badge')).toHaveText('Running')

      await page.getByTestId('estop-button').click()
      await expect(page.getByTestId('estop-latched')).toBeVisible()
      // The next status read says paused; Pause/poll runs every 2 s.
      await expect(page.getByTestId('mission-status-badge')).toHaveText('Paused', { timeout: 6000 })
      // The status carries the backend's own reason (pause_reason 'estop'), shown in words.
      await expect(page.getByTestId('paused-reason')).toContainText('Paused by the E-stop')
      await expect(page.getByTestId('paused-reason')).toContainText('Emergency stop (tractor_api).')
      await expect(page.getByTestId('paused-reason')).toContainText('drives back to the waypoint it stopped at')
      await expect(page.getByTestId('mission-resume')).toBeDisabled()
      await expect(page.getByTestId('resume-why')).toContainText('Emergency stop active')
      await shot(page, 'mission-paused-by-estop', size.name)

      // Clear the latch; the mission stays paused until resumed.
      await page.getByTestId('estop-clear').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Clear E-stop' }).click()
      await expect(page.getByTestId('estop-latched')).toBeHidden()
      await expect(page.getByTestId('mission-status-badge')).toHaveText('Paused')
      await expect(page.getByTestId('mission-resume')).toBeEnabled()

      await page.getByTestId('mission-resume').scrollIntoViewIfNeeded()
      await page.getByTestId('mission-resume').click()
      const dialog = page.getByRole('alertdialog')
      await expect(dialog).toContainText('Resume from where it stopped?')
      await expect(dialog).toContainText('straight line back to waypoint 2, with the blade off')
      await shot(page, 'mission-resume-confirm', size.name)
      await dialog.getByRole('button', { name: 'Keep paused' }).click()
      expect(backend.getRequests().some((r) => r.path.endsWith('/resume'))).toBe(false)

      await page.getByTestId('mission-resume').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Resume', exact: true }).click()
      await expect.poll(() => backend.getRequests().some((r) => r.path === '/api/v2/missions/m1/resume')).toBe(true)
    })

    test('a start is refused while the engine is not running, with the backend\'s reason', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'off' })
      seedMission(backend, 'idle')
      await launchApp(page, backend, '/mission-planner')

      await page.locator('.mission-item').click()
      await expect(page.getByTestId('mission-start')).toBeDisabled()
      await expect(page.getByTestId('start-why')).toHaveText(
        'Cannot start: the engine is not running (crank it with the press-and-hold starter first).'
      )
      await reachableAboveDock(page, 'mission-start')
      await noHorizontalScroll(page)
      await shot(page, 'mission-start-refused', size.name)
    })

    test('Mission Planner: no horizontal scroll, usable map, controls reachable above the dock', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'running' })
      seedMission(backend, 'idle')
      await launchApp(page, backend, '/mission-planner')

      await noHorizontalScroll(page)
      const map = (await page.locator('.map-container').boundingBox())!
      expect(map.height, 'map is tall enough to place waypoints').toBeGreaterThanOrEqual(260)
      expect(map.width).toBeLessThanOrEqual(size.width)
      await page.locator('.mission-item').click()
      for (const id of ['mission-start', 'mission-pause', 'mission-resume', 'mission-abort']) {
        await reachableAboveDock(page, id)
      }
      await shot(page, 'mission-planner', size.name)
    })

    test('Planning: honest empty states, no horizontal scroll', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'running' })
      await launchApp(page, backend, '/planning')

      await expect(page.getByTestId('jobs-empty')).toBeVisible()
      await noHorizontalScroll(page)
      await shot(page, 'planning', size.name)
      await page.getByRole('tab', { name: 'Patterns' }).click()
      await expect(page.getByTestId('pattern-serpentine')).toBeVisible()
      await expect(page.getByTestId('patterns-recorded')).toContainText('not available yet')
      await page.getByRole('tab', { name: 'Scheduling' }).click()
      await expect(page.getByTestId('schedules-empty')).toBeVisible()
      await page.getByRole('tab', { name: 'History' }).click()
      await expect(page.getByTestId('history-empty')).toBeVisible()
      await noHorizontalScroll(page)
      await shot(page, 'planning-scheduling', size.name)
    })

    test('Planning: Quick Mow is refused with the backend reason while the engine is not running', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'off' })
      await launchApp(page, backend, '/planning')
      await expect(page.getByTestId('quick-mow')).toBeDisabled()
      await expect(page.getByTestId('quick-why')).toContainText('the engine is not running')
      await shot(page, 'planning-refused', size.name)
    })

    test('Settings: the GPS Policy tab shows the real policy panel', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/settings')
      await page.getByRole('tab', { name: 'GPS Policy' }).click()
      await expect(page.getByTestId('gps-policy')).toBeVisible()
      await noHorizontalScroll(page)
      await shot(page, 'settings-gps', size.name)
    })

    test('Docs: search results appear under the search box, in view, with no horizontal scroll', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/docs')
      await noHorizontalScroll(page)
      await shot(page, 'docs', size.name)

      const input = page.getByPlaceholder('Search documentation...')
      await input.fill('hardware')
      const results = page.getByTestId('docs-search-results')
      await expect(results).toBeVisible()
      const box = (await results.boundingBox())!
      const inputBox = (await input.boundingBox())!
      expect(box.y, 'results are right under the search box').toBeLessThan(inputBox.y + inputBox.height + 120)
      expect(box.y + Math.min(box.height, 120), 'at least the top of the results is on screen').toBeLessThan(size.height)
      await noHorizontalScroll(page)
      await shot(page, 'docs-search', size.name)
    })
  })
}
