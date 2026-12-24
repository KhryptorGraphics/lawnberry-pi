import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

// Every real route. /control is the old push-mower URL and must land on /tractor.
const ROUTES = [
  '/', '/tractor', '/maps', '/planning', '/mission-planner', '/ai', '/ops',
  '/telemetry', '/rtk', '/docs', '/settings', '/login', '/control', '/controllers', '/diagnostics',
]
const VIEWPORTS = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]

const estop = (page: Page) => page.getByRole('button', { name: 'Emergency stop' }).first()

/** The button is on screen, at least 56 px, enabled, and nothing lies on top of it. */
async function expectEStopReachable(page: Page) {
  const button = page.getByTestId('estop-button')
  await expect(button).toBeVisible()
  await expect(button).toBeEnabled()
  await expect(button).toBeInViewport({ ratio: 1 })
  const box = await button.boundingBox()
  expect(box, 'E-stop has a box').not.toBeNull()
  expect(box!.height).toBeGreaterThanOrEqual(56)
  expect(box!.width).toBeGreaterThanOrEqual(56)
  // toBeVisible() does not detect occlusion; a trial click does (it fails if
  // another element would receive the pointer event).
  await button.click({ trial: true, timeout: 3000 })
  // And the topmost element at the button's centre is the button itself.
  const topmost = await page.evaluate(
    ([x, y]) => document.elementFromPoint(x, y)?.closest('[data-estop]') !== null,
    [box!.x + box!.width / 2, box!.y + box!.height / 2]
  )
  expect(topmost, 'E-stop is the topmost element at its centre').toBe(true)
}

for (const viewport of VIEWPORTS) {
  test.describe(`E-stop in the app shell at ${viewport.width}x${viewport.height}`, () => {
    test.use({ viewport: { width: viewport.width, height: viewport.height } })

    for (const route of ROUTES) {
      test(`is visible, enabled and uncovered on ${route}`, async ({ page }) => {
        const backend = new MockBackend()
        await launchApp(page, backend, route, { auth: route !== '/login' })
        await expectEStopReachable(page)
        // Every request a page makes on load has a modelled answer. A new entry here means
        // the mock no longer describes what the page asks the backend for.
        expect(backend.unknownRequests, `requests the mock has no route for on ${route}`).toEqual([])
        // No horizontal page scroll at this width.
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth - document.documentElement.clientWidth
        )
        expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
      })
    }

    test('stays uncovered with the command palette open', async ({ page }) => {
      await launchApp(page, new MockBackend(), '/')
      await page.keyboard.press('?')
      await expect(page.getByRole('dialog', { name: 'Command Palette' })).toBeVisible()
      await expectEStopReachable(page)
    })

    test('stays uncovered and keyboard-reachable with the confirm dialog open', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ emergency_stop_active: true })
      await launchApp(page, backend, '/')
      await page.getByTestId('estop-clear').click()
      await expect(page.getByRole('alertdialog')).toBeVisible()
      await expectEStopReachable(page)
      // The dialog's focus trap includes the E-stop: Tab reaches it.
      let reached = false
      for (let i = 0; i < 4 && !reached; i++) {
        await page.keyboard.press('Tab')
        reached = await page.evaluate(() => document.activeElement?.hasAttribute('data-estop') ?? false)
      }
      expect(reached, 'Tab reaches the E-stop from inside the dialog').toBe(true)
    })

    test('stays uncovered with the navigation menu open', async ({ page }) => {
      await launchApp(page, new MockBackend(), '/')
      const menu = page.getByRole('button', { name: 'Menu' })
      if (await menu.isVisible()) await menu.click()
      await expectEStopReachable(page)
    })
  })
}

test.describe('E-stop flow', () => {
  test('latches through the one endpoint, then clears only after confirmation', async ({ page }) => {
    const backend = new MockBackend()
    await launchApp(page, backend, '/maps')

    await estop(page).click()
    await expect(page.getByTestId('estop-latched')).toBeVisible()
    await expect(page.getByTestId('status-estop')).toContainText('Latched')
    expect(backend.emergencyCalls).toHaveLength(1)
    expect(backend.getRequests().filter((r) => r.path.includes('emergency'))).toEqual([
      expect.objectContaining({ method: 'POST', path: '/api/v2/tractor/emergency-stop' }),
    ])

    await page.getByTestId('estop-clear').click()
    await page.getByRole('button', { name: 'Keep latched' }).click()
    expect(backend.clearCalls).toHaveLength(0)
    await expect(page.getByTestId('estop-latched')).toBeVisible()

    await page.getByTestId('estop-clear').click()
    await page.getByRole('alertdialog').getByRole('button', { name: 'Clear E-stop' }).click()
    await expect(page.getByTestId('estop-latched')).toBeHidden()
    expect(backend.clearCalls).toHaveLength(1)
  })

  test('reports an unconfirmed stop instead of a latch when the request fails', async ({ page }) => {
    const backend = new MockBackend()
    backend.setEmergencyStopFailure(500)
    await launchApp(page, backend, '/')

    await estop(page).click()
    await expect(page.getByTestId('estop-unconfirmed')).toBeVisible()
    await expect(page.getByTestId('estop-latched')).toBeHidden()
    await expect(page.getByTestId('estop-button')).toBeEnabled()
  })

  test('/control redirects to the manual-control page', async ({ page }) => {
    await launchApp(page, new MockBackend(), '/control')
    await expect(page).toHaveURL(/\/tractor/)
    await expect(page.getByRole('heading', { name: 'Manual Control' })).toBeVisible()
  })
})
