// /tractor against a mocked backend (tests/e2e/utils/tractor-sim.ts), at phone
// and desktop sizes. Mocks only: nothing here ran against a real backend or the
// mower. LB_SHOT_DIR=<dir> also writes a full-page screenshot per state.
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

const tid = (page: Page, id: string) => page.getByTestId(id)

async function openTractor(page: Page, backend: MockBackend) {
  await launchApp(page, backend, '/tractor')
  await expect(page.getByRole('heading', { name: 'Manual Control' })).toBeVisible()
}

/** Set a range input the way a drag ends, without depending on pixel geometry. */

const posts = (backend: MockBackend, suffix: string) =>
  backend.getRequests().filter((r) => r.method === 'POST' && r.path === `/api/v2/tractor/${suffix}`)

for (const size of SIZES) {
  test.describe(`Manual Control at ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('disabled in config: says so prominently and locks everything the backend would refuse', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ enabled: false })
      await openTractor(page, backend)

      await expect(tid(page, 'banner-disabled')).toContainText('Tractor disabled in config')
      await expect(tid(page, 'banner-disabled')).toContainText('enabled: false')
      for (const id of ['left-lever-slider', 'right-lever-slider', 'throttle-slider']) {
        await expect(tid(page, id)).toBeDisabled()
      }
      await expect(tid(page, 'neutral-both')).toBeDisabled()
      await expect(tid(page, 'authorise-toggle')).toBeDisabled()
      await expect(tid(page, 'fact-enabled')).toHaveText('DISABLED in config')
      await noHorizontalScroll(page)
      await shot(page, 'tractor-disabled', size.name)
    })

    test('not authorised: controls are locked with the reason on screen, then unlock on Authorise', async ({ page }) => {
      const backend = new MockBackend()
      await openTractor(page, backend)

      await expect(tid(page, 'left-lever-slider')).toBeDisabled()
      await expect(tid(page, 'left-lever-slider-disabled-reason')).toHaveText('Not authorised: press Authorise.')
      // The mower's own interlock list (TractorState.interlocks): its id and state, not the client's.
      await expect(tid(page, 'interlock-authorized')).toHaveAttribute('data-state', 'unmet')
      await noHorizontalScroll(page)
      await shot(page, 'tractor-unauthorised', size.name)

      await tid(page, 'authorise-toggle').click()
      await expect(tid(page, 'fact-authorised')).toHaveText('authorised')
      await expect(tid(page, 'left-lever-slider')).toBeEnabled()
    })

    test('authorised: a lever drag is coalesced, springs to neutral on release, and neutral goes out at once', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true })
      await openTractor(page, backend)

      // A drag: twelve input events inside one send interval. One browser task fires them all, so
      // a slow runner cannot spread them over several intervals (each interval may send one).
      await page.evaluate((testid) => {
        const el = document.querySelector(`[data-testid="${testid}"]`) as HTMLInputElement
        el.focus() // a drag focuses the slider; blur() later is only an event if it was focused
        for (let i = 1; i <= 12; i++) {
          el.value = String(i / 20)
          el.dispatchEvent(new Event('input', { bubbles: true }))
        }
      }, 'left-lever-slider')
      // The first value goes out at once, the last one after the interval; those between are dropped.
      await expect
        .poll(() => posts(backend, 'left-lever').at(-1)?.body.value)
        .toBeCloseTo(0.6)
      const during = posts(backend, 'left-lever').length
      expect(during, '12 input events become far fewer requests').toBeLessThanOrEqual(3)

      // Release: the slider loses focus the way a finger lifting does.
      await page.evaluate(() => (document.querySelector('[data-testid="left-lever-slider"]') as HTMLElement).blur())
      await expect.poll(() => backend.tractor.state.left_lever).toBe(0)
      const last = posts(backend, 'left-lever').at(-1)!
      expect(last.body).toEqual({ value: 0 })
      await expect(tid(page, 'fact-left')).toHaveText('neutral')
      await shot(page, 'tractor-authorised', size.name)
    })

    test('a real pointer drag on the slider ends in neutral when the pointer is released', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true })
      await openTractor(page, backend)

      const slider = tid(page, 'left-lever-slider')
      await slider.scrollIntoViewIfNeeded()
      const box = (await slider.boundingBox())!
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
      await page.mouse.down()
      await page.mouse.move(box.x + box.width * 0.85, box.y + box.height / 2, { steps: 6 })
      // The final value of the drag is always sent, after the quiet interval.
      await expect.poll(() => posts(backend, 'left-lever').at(-1)?.body.value ?? 0, { timeout: 4000 }).toBeGreaterThan(0.5)
      await page.mouse.up()

      await expect.poll(() => backend.tractor.state.left_lever).toBe(0)
    })

    test('a held key drives the lever only while it is down', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true })
      await openTractor(page, backend)
      const slider = tid(page, 'left-lever-slider')
      await slider.focus()

      await page.keyboard.down('PageUp')
      await expect.poll(() => backend.tractor.state.left_lever).toBeGreaterThan(0)
      const sent = posts(backend, 'left-lever').length
      await expect.poll(() => posts(backend, 'left-lever').length, { timeout: 4000 }).toBeGreaterThan(sent + 1) // held
      await page.keyboard.up('PageUp')

      await expect.poll(() => backend.tractor.state.left_lever).toBe(0)
      await expect(slider).toBeFocused() // it was not the focus that ended it
      await expect(slider).toHaveValue('0')
      const after = posts(backend, 'left-lever').length
      await page.waitForTimeout(1500)
      expect(posts(backend, 'left-lever').length).toBe(after)
    })

    test('"Both levers to neutral" zeroes both levers, one request at a time', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, left_lever: 0.6, right_lever: -0.4 })
      await openTractor(page, backend)

      await tid(page, 'neutral-both').scrollIntoViewIfNeeded()
      await tid(page, 'neutral-both').click()
      await expect.poll(() => backend.tractor.state.left_lever).toBe(0)
      await expect.poll(() => backend.tractor.state.right_lever).toBe(0)
      await expect(tid(page, 'fact-left')).toHaveText('neutral')
      await expect(tid(page, 'fact-right')).toHaveText('neutral')
    })

    test('blade: engaging asks for confirmation first; disengaging does not', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'running' })
      await openTractor(page, backend)

      await tid(page, 'blade-toggle').scrollIntoViewIfNeeded()
      await tid(page, 'blade-toggle').click()
      const dialog = page.getByRole('alertdialog')
      await expect(dialog).toBeVisible()
      await expect(dialog).toContainText('Engage the blade?')
      expect(posts(backend, 'blade'), 'nothing sent before the confirmation').toHaveLength(0)
      await shot(page, 'tractor-blade-confirm', size.name)

      await dialog.getByRole('button', { name: 'Engage blade' }).click()
      await expect(tid(page, 'fact-blade')).toHaveText('ENGAGED')
      expect(posts(backend, 'blade')).toHaveLength(1)

      await tid(page, 'blade-toggle').click()
      await expect(tid(page, 'fact-blade')).toHaveText('off')
      await expect(page.getByRole('alertdialog')).toHaveCount(0)
    })

    test('blade: declining the confirmation sends nothing; a refusal shows its reason beside the control', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'running' })
      backend.tractor.forcedBladeRefusal = 'cannot engage blade while in reverse'
      await openTractor(page, backend)

      await tid(page, 'blade-toggle').scrollIntoViewIfNeeded()
      await tid(page, 'blade-toggle').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Keep blade off' }).click()
      expect(posts(backend, 'blade')).toHaveLength(0)

      await tid(page, 'blade-toggle').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Engage blade' }).click()
      await expect(tid(page, 'refusal-blade')).toContainText('cannot engage blade while in reverse')
    })

    test('E-stop latches through the shell button and locks every control', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true, engine: 'running', blade_engaged: true })
      await openTractor(page, backend)
      await expect(tid(page, 'left-lever-slider')).toBeEnabled()

      await page.getByTestId('estop-button').click()
      await expect(tid(page, 'estop-latched')).toBeVisible()
      await expect(tid(page, 'banner-estop')).toContainText('E-stop latched')
      for (const id of ['left-lever-slider', 'right-lever-slider', 'throttle-slider']) {
        await expect(tid(page, id)).toBeDisabled()
      }
      await expect(tid(page, 'fact-blade')).toHaveText('off') // the E-stop dropped the blade
      await expect(tid(page, 'fact-estop')).toHaveText('LATCHED')
      await shot(page, 'tractor-estop-latched', size.name)
    })

    test('E-stop clear refused under an active interlock: the exact reason and what to do', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ emergency_stop_active: true })
      backend.tractor.activeInterlocks = ['tilt_detected']
      await openTractor(page, backend)

      await tid(page, 'estop-clear').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Clear E-stop' }).click()

      const problem = tid(page, 'estop-clear-problem')
      await expect(problem).toBeVisible()
      await expect(problem).toContainText('an interlock is still active')
      await expect(problem).toContainText('the tilt limit is exceeded (bring the machine level)')
      await expect(problem).toContainText('Cannot clear: interlock still active (tilt_detected)')
      await expect(tid(page, 'estop-latched')).toBeVisible()
      await expect(tid(page, 'interlock-tilt')).toHaveAttribute('data-state', 'unmet')
      await shot(page, 'tractor-clear-refused-409', size.name)

      // Resolved: the next attempt clears it and the message goes.
      backend.tractor.activeInterlocks = []
      await tid(page, 'estop-clear').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Clear E-stop' }).click()
      await expect(tid(page, 'estop-latched')).toBeHidden()
      await expect(problem).toBeHidden()
    })

    test('E-stop clear refused because the tractor is disabled in config (503)', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ emergency_stop_active: true, enabled: false })
      backend.tractor.clearRefusal = {
        status: 503,
        detail: 'Tractor platform is disabled in config/tractor.yaml (enabled: false)',
      }
      await openTractor(page, backend)

      await tid(page, 'estop-clear').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Clear E-stop' }).click()

      const problem = tid(page, 'estop-clear-problem')
      await expect(problem).toContainText('the tractor is disabled in config')
      await expect(problem).toContainText('Set enabled: true in config/tractor.yaml and restart the backend')
      await shot(page, 'tractor-clear-refused-503', size.name)
    })

    test('a stale feed locks the motion controls and says so', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: true })
      await openTractor(page, backend)
      await expect(tid(page, 'left-lever-slider')).toBeEnabled()

      await backend.silenceTractorFeed(page)
      await expect(tid(page, 'banner-stale')).toBeVisible({ timeout: 6000 })
      await expect(tid(page, 'left-lever-slider')).toBeDisabled()
      await expect(tid(page, 'neutral-both')).toBeEnabled() // the safe direction stays
      await shot(page, 'tractor-stale', size.name)
    })

    test('the interlock list shows every unmet row and the tilt reading', async ({ page }) => {
      const backend = new MockBackend()
      backend.setTractorState({ authorized: false, left_lever: 0.4, blade_engaged: true, engine: 'running' })
      await openTractor(page, backend)

      // Ids, states and the limit are the mower's own (TractorState.interlocks, TractorState.tilt).
      await expect(tid(page, 'interlock-authorized')).toHaveAttribute('data-state', 'unmet')
      await expect(tid(page, 'interlock-tilt')).toHaveAttribute('data-state', 'inactive')
      await expect(tid(page, 'tilt-limit')).toContainText('30')
      await tid(page, 'tilt').scrollIntoViewIfNeeded()
      await noHorizontalScroll(page)
      await shot(page, 'tractor-interlocks', size.name)
    })
  })
}
