// The Controllers page against a mocked API (nothing here was checked against a live
// backend or the mower): the three documented situations at a phone and a desktop size,
// the E-stop staying reachable, the status-bar item, the re-arm flow, and a quiet feed.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'
import { latchedPeerBack, patched } from '../unit/helpers/controllersFixtures'

const VIEWPORTS = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]

const tid = (page: Page, id: string) => page.getByTestId(id)

async function expectEStopReachable(page: Page) {
  const button = tid(page, 'estop-button')
  await expect(button).toBeVisible()
  await expect(button).toBeEnabled()
  await expect(button).toBeInViewport({ ratio: 1 })
  await button.click({ trial: true, timeout: 3000 })
}

/** axe-style checks without the dependency (none is installed): names, one h1, a main landmark. */
async function expectBasicAccessibility(page: Page) {
  const problems = await page.evaluate(() => {
    const out: string[] = []
    const name = (el: Element) => {
      const labelled = el.getAttribute('aria-labelledby')
      const byRef = labelled
        ? labelled.split(/\s+/).map((id) => document.getElementById(id)?.textContent ?? '').join(' ')
        : ''
      return (el.getAttribute('aria-label') ?? byRef ?? '').trim() || (el.textContent ?? '').trim()
    }
    for (const el of document.querySelectorAll('button, a[href], input, select, textarea, [role="button"]')) {
      if (el instanceof HTMLElement && el.offsetParent === null && getComputedStyle(el).position !== 'fixed') continue
      if (!name(el)) out.push(`unnamed control: ${el.outerHTML.slice(0, 80)}`)
    }
    if (document.querySelectorAll('h1').length !== 1) out.push(`expected one h1, found ${document.querySelectorAll('h1').length}`)
    if (!document.querySelector('main')) out.push('no main landmark')
    for (const meter of document.querySelectorAll('[role="meter"]')) {
      if (!meter.getAttribute('aria-label')) out.push('meter without a name')
    }
    return out
  })
  expect(problems).toEqual([])
}

async function expectNoHorizontalScroll(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
}

for (const viewport of VIEWPORTS) {
  test.describe(`/controllers at ${viewport.width}x${viewport.height}`, () => {
    test.use({ viewport: { width: viewport.width, height: viewport.height } })

    test('SIM, everything healthy: simulated is marked, the peer is ok, nothing is called protected', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/controllers')

      await expect(page.getByRole('heading', { level: 1, name: 'Controllers' })).toBeVisible()
      await expect(tid(page, 'controllers-simulated')).toBeVisible()
      await expect(tid(page, 'peer-status')).toContainText('OK')
      await expect(tid(page, 'failover-state')).toContainText('Peer validated')
      await expect(tid(page, 'authority-note')).toContainText('The software does not yet act on a lost peer')
      await expect(tid(page, 'not-detected')).toContainText('controller that hangs while it still sends heartbeats')
      await expect(tid(page, 'rearm-button')).toHaveCount(0)
      // Both controllers are drawn, Pi 5 first, the one this backend is marked.
      await expect(page.getByRole('heading', { level: 2, name: 'Raspberry Pi 5' })).toBeVisible()
      await expect(page.getByRole('heading', { level: 2, name: 'Libre Alta' })).toBeVisible()
      await expect(page.getByText('This backend')).toBeVisible()
      // Thresholds come from the payload.
      await expect(tid(page, 'thresholds')).toContainText('late at 400 ms')
      await expect(tid(page, 'thresholds')).toContainText('lost at 600 ms')
      // Every output is commanded-vs-contact, never a bare "on".
      await expect(tid(page, 'relay-local-pto')).toContainText('No read-back')
      await expect(tid(page, 'relay-local-engine_stop')).toContainText('Not wired')
      await expectEStopReachable(page)
      await expectNoHorizontalScroll(page)
      await expectBasicAccessibility(page)
    })

    test('nothing configured: says so and lists what is missing, as the payload reports it', async ({ page }) => {
      const backend = new MockBackend()
      backend.setControllers('unconfigured')
      await launchApp(page, backend, '/controllers')

      const panel = tid(page, 'not-configured')
      await expect(panel).toBeVisible()
      await expect(panel).toContainText('Controller link not configured')
      const missing = tid(page, 'missing-list').locator('li')
      await expect(missing).toHaveCount(6)
      await expect(missing.nth(0)).toContainText('controllers.local.role (primary | backup)')
      await expect(missing.nth(5)).toContainText('LAWNBERRY_CONTROLLER_LINK_KEY')
      await expect(tid(page, 'peer-status')).toContainText('Not configured')
      await expect(tid(page, 'failover-state')).toContainText('Not running')
      await expect(tid(page, 'controllers-simulated')).toHaveCount(0)
      // The mux and every relay are named states, not green ticks.
      await expect(tid(page, 'mux-detail')).toContainText('The select line cannot be read')
      // HaLow: this controller's link from the backend; the peer's is not reported, and says why.
      await expect(tid(page, 'halow-detail')).toContainText('not observable from this controller')
      await expect(tid(page, 'halow-local')).toContainText('Up')
      await expect(tid(page, 'halow-peer')).toContainText('No link report for this controller')
      // Tilt protection cannot act on this hardware: said on this page too.
      await expect(tid(page, 'tilt-warning')).toBeVisible()
      await expectEStopReachable(page)
      await expectNoHorizontalScroll(page)
      await expectBasicAccessibility(page)
    })

    test('peer lost: the fault is latched, shown as a fault, and not described as the mower being stopped', async ({ page }) => {
      const backend = new MockBackend()
      backend.setControllers('peer-lost')
      await launchApp(page, backend, '/controllers')

      await expect(tid(page, 'peer-status')).toContainText('Lost')
      await expect(tid(page, 'failover-state')).toContainText('Fault latched')
      await expect(tid(page, 'latch-reason')).toContainText('went silent')
      await expect(tid(page, 'last-heard')).toContainText('2000 ms')
      await expect(tid(page, 'rearm-button')).toBeVisible()
      await expect(tid(page, 'authority-note')).toContainText('nothing is stopped, switched or driven')
      await expect(page.getByText(/the mower was stopped/i)).toHaveCount(0)
      await expect(tid(page, 'status-controllers')).toContainText(/Latched|Fault latched/)
      await expectEStopReachable(page)
      await expectNoHorizontalScroll(page)
      await expectBasicAccessibility(page)
    })
  })
}

test.describe('the status-bar item', () => {
  test('is a link to /controllers and reads the situation', async ({ page }) => {
    const backend = new MockBackend()
    backend.setControllers('peer-lost')
    await launchApp(page, backend, '/')
    const pill = tid(page, 'status-controllers')
    await expect(pill).toContainText(/Fault latched/)
    await pill.getByRole('link').click()
    await expect(page).toHaveURL(/\/controllers/)
  })

  test('at 360 px, with everything nominal, folds the ok pills behind Status but never the E-stop or Data', async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 740 })
    const backend = new MockBackend()
    backend.setControllers(patched(latchedPeerBack(), { simulated: false, failover: { state: 'peer_validated', reason: null, rearm_required: false }, heartbeat: { state: 'running' } }))
    await launchApp(page, backend, '/')
    await expect(tid(page, 'status-estop')).toBeVisible()
    await expect(tid(page, 'status-mode')).toBeVisible()
    const more = tid(page, 'status-more')
    await expect(more).toBeVisible()
    await expect(tid(page, 'status-controllers')).toHaveCount(0)
    await more.click()
    await expect(tid(page, 'status-controllers')).toBeVisible()
    await expect(more).toHaveAttribute('aria-expanded', 'true')
    await expectEStopReachable(page)
  })

  test('at 360 px a lost peer is never folded away', async ({ page }) => {
    await page.setViewportSize({ width: 360, height: 740 })
    const backend = new MockBackend()
    backend.setControllers('peer-lost')
    await launchApp(page, backend, '/')
    await expect(tid(page, 'status-controllers')).toBeVisible()
    await expect(tid(page, 'status-estop')).toBeVisible()
    await expectEStopReachable(page)
  })
})

test.describe('re-arm', () => {
  test('is confirmed first, shows the backend’s 409 reason, then clears the latch once it is allowed', async ({ page }) => {
    const backend = new MockBackend()
    backend.setControllers(latchedPeerBack())
    backend.rearmRefusal = { status: 409, detail: 'Cannot re-arm: the peer controller is still lost or does not hear this one.' }
    await launchApp(page, backend, '/controllers')

    await expect(tid(page, 'latched-peer-back')).toContainText('The peer is back and the fault is still latched')

    // Declining the confirmation sends nothing.
    await tid(page, 'rearm-button').click()
    await page.getByRole('button', { name: 'Keep latched' }).click()
    expect(backend.rearmCalls).toHaveLength(0)

    // Confirmed, but the backend refuses: its reason is shown, the latch stays.
    await tid(page, 'rearm-button').click()
    await page.getByRole('alertdialog').getByRole('button', { name: 'Clear fault' }).click()
    await expect(tid(page, 'rearm-message')).toContainText('Not cleared (HTTP 409): Cannot re-arm')
    expect(backend.rearmCalls).toEqual([{ operator_confirmed: true }])
    await expect(tid(page, 'failover-state')).toContainText('Fault latched')

    // Allowed now: the 200 body replaces the status.
    backend.rearmRefusal = null
    await tid(page, 'rearm-button').click()
    await page.getByRole('alertdialog').getByRole('button', { name: 'Clear fault' }).click()
    await expect(tid(page, 'failover-state')).toContainText('Peer validated')
    await expect(tid(page, 'rearm-message')).toContainText('Nothing on the mower changed')
  })
})

test.describe('a feed that goes quiet', () => {
  test('is marked stale after 3 s, with the fault kept as a fault', async ({ page }) => {
    const backend = new MockBackend()
    backend.setControllers('peer-lost')
    await launchApp(page, backend, '/controllers')
    await expect(tid(page, 'peer-status')).toContainText('Lost')
    backend.silenceControllersFeed()
    await expect(tid(page, 'controllers-stale')).toBeVisible({ timeout: 10_000 })
    await expect(tid(page, 'failover-state')).toContainText('Fault latched')
  })
})

test.describe('request failures', () => {
  test('a failing status route shows a visible error with Retry, and nothing reads ok', async ({ page }) => {
    const backend = new MockBackend()
    backend.setControllersFailure(503)
    backend.setPowerFailure(503)
    backend.silenceControllersFeed()
    await launchApp(page, backend, '/controllers')
    await expect(tid(page, 'controllers-error')).toContainText('controller link service unavailable')
    await expect(tid(page, 'power-error')).toBeVisible()
    await expect(tid(page, 'status-controllers')).toContainText(/Unknown/)
    backend.setControllersFailure(null)
    backend.setPowerFailure(null)
    await tid(page, 'controllers-retry').click()
    await expect(tid(page, 'controllers-error')).toHaveCount(0)
    await tid(page, 'power-retry').click().catch(() => undefined)
  })

  test('an empty object from the backend is an unreadable answer, not a status', async ({ page }) => {
    const backend = new MockBackend()
    backend.setControllers(null)
    await launchApp(page, backend, '/controllers')
    await expect(tid(page, 'controllers-error')).toContainText('could not be read')
    await expect(tid(page, 'peer-status')).toHaveCount(0)
  })
})

test.describe('a real phone (touch, coarse pointer)', () => {
  test.use({ viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true })

  test('the E-stop stays reachable and the interactive pills are 44 px', async ({ page }) => {
    const backend = new MockBackend()
    backend.setControllers('unconfigured')
    await launchApp(page, backend, '/controllers')
    await expectEStopReachable(page)
    const pill = tid(page, 'status-controllers').getByRole('link')
    await expect(pill).toBeVisible()
    const box = await pill.boundingBox()
    expect(box!.height).toBeGreaterThanOrEqual(44)
    const more = tid(page, 'status-more')
    await expect(more).toBeVisible()
    expect((await more.boundingBox())!.height).toBeGreaterThanOrEqual(44)
    await expectNoHorizontalScroll(page)
  })
})
