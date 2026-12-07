// Manual Control when the backend sends its state additions
// (plan/2026-11-22-alignment/06-backend-state-additions.md), against the mocked API only.
import { test, expect } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

for (const viewport of [
  { width: 360, height: 740 },
  { width: 1280, height: 800 },
]) {
  test.describe(`Manual Control with the backend additions at ${viewport.width}x${viewport.height}`, () => {
    test.use({ viewport })

    test('tilt protection is stated at the top, the tilt interlock is inactive (a warning, not a pass), the engine is only assumed', async ({ page }) => {
      const backend = new MockBackend()
      backend.tractor.additions = true
      backend.setTractorState({ authorized: true, engine: 'running' })
      await launchApp(page, backend, '/tractor')

      const warning = page.getByTestId('tilt-warning')
      await expect(warning).toBeVisible()
      await expect(warning).toContainText('Tilt protection is not active on this hardware')
      await expect(page.getByTestId('interlock-tilt')).toHaveAttribute('data-state', 'inactive')
      await expect(page.getByTestId('interlock-count')).toHaveText('1 INACTIVE')
      await expect(page.getByTestId('tilt-protection')).toHaveText('NOT ACTIVE')
      await expect(page.getByTestId('fact-engine')).toHaveText('assumed running, no engine switch')
      await expect(page.getByTestId('starter-limits')).toContainText('max crank 5.0 s')
      await expect(page.getByTestId('estop-button')).toBeVisible()
    })

    test('without the additions it still says so, from the safety chain, and uses the derived interlock list', async ({ page }) => {
      const backend = new MockBackend()
      backend.tractor.additions = false // an older backend: the client falls back to its own list
      backend.setTractorState({ authorized: true })
      await launchApp(page, backend, '/tractor')
      await expect(page.getByTestId('tilt-warning')).toBeVisible()
      await expect(page.getByTestId('interlocks-source')).toContainText('worked out here')
    })
  })
}
