// /diagnostics against the real rules (mock-diagnostics.ts): services and safety events, the
// log filter, search, Load older and Follow, and the path boundary (only fixed file ids; the
// mock refuses a hand-made traversal). Both shell sizes; F3_SHOTS_DIR writes viewport captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { MockDiagnostics, logLine } from './utils/mock-diagnostics'
import { launchApp } from './utils/test-setup'

const SHOTS = process.env.F3_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]
const FIXED = ['current', '1', '2', '3', '4', '5']

async function expectShellIntact(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
  const estop = page.getByTestId('estop-button')
  await expect(estop).toBeInViewport({ ratio: 1 })
  await estop.click({ trial: true, timeout: 3000 })
}

/** 600 lines: more than one 200-line page, with a secret, a long line and an HTML-looking one. */
function sampleLog() {
  const t0 = Date.UTC(2026, 10, 22, 9, 0, 0)
  const lines: string[] = []
  for (let i = 0; i < 600; i++) {
    const at = new Date(t0 + i * 1000)
    const level = i % 50 === 7 ? 'ERROR' : i % 10 === 3 ? 'WARNING' : 'INFO'
    lines.push(
      logLine(
        `tick ${String(i).padStart(3, '0')} gps fix rtk_fixed hdop 0.9`,
        level,
        'backend.src.services.sensor_manager',
        at
      )
    )
  }
  lines.push(
    logLine(
      'NTRIP login ok password=hunter2 user=kp',
      'INFO',
      'backend.src.services.ntrip_client',
      new Date(t0 + 601_000)
    )
  )
  lines.push(
    logLine(`long ${'x'.repeat(900)}`, 'DEBUG', 'backend.src.main', new Date(t0 + 602_000))
  )
  lines.push(
    logLine(
      '<img src=x onerror="window.__pwned=1"> markup stays text',
      'WARNING',
      'backend.src.main',
      new Date(t0 + 603_000)
    )
  )
  return lines
}

for (const size of SIZES) {
  test.describe(`diagnostics ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('services, the E-stop latch and safety events, with the SIM flag', async ({ page }) => {
      const backend = new MockBackend()
      const diag = backend.use(new MockDiagnostics({ files: { current: sampleLog() } }))
      diag.summary.safety_events = [
        {
          at: '2026-11-22T09:30:00+00:00',
          kind: 'estop_trigger',
          reason: null,
          detail: 'audit action control.emergency_stop (the audit row holds no reason)',
          source: 'audit_log',
        },
        {
          at: '2026-11-22T09:10:00+00:00',
          kind: 'interlock_activate',
          reason: 'tilt_detected',
          detail: 'interlock state active',
          source: 'safety_monitor',
        },
      ]
      await launchApp(page, backend, '/diagnostics')

      await expect(page.getByRole('heading', { name: 'Diagnostics', level: 1 })).toBeVisible()
      await expect(page.getByTestId('diag-version')).toHaveText('2.0.0')
      await expect(page.getByTestId('diag-sim')).toContainText('Simulated')
      await expect(page.getByTestId('diag-uptime')).toHaveText(/^01:02:\d\d$/)
      const camera = page.getByTestId('diag-service-camera')
      await expect(camera.getByTestId('diag-service-state')).toContainText('Not available')
      await expect(camera.getByTestId('diag-service-reason')).toContainText('not running')
      await expect(
        page.getByTestId('diag-service-gps').getByTestId('diag-service-state')
      ).toHaveAttribute('data-tone', 'ok')
      await expect(page.getByTestId('diag-estop-state')).toContainText('Not latched')
      await expect(page.getByTestId('diag-event')).toHaveCount(2)
      await expect(page.getByTestId('diag-event').first()).toContainText('E-stop triggered')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/diagnostics-top-${size.name}.png` })

      // The nav and the command palette both reach the page.
      await page.goto('/?e2e=1')
      await page.keyboard.press('?')
      await page
        .getByRole('dialog', { name: 'Command Palette' })
        .getByRole('textbox')
        .fill('safety events')
      await expect(page.getByRole('dialog', { name: 'Command Palette' })).toContainText(
        'Diagnostics'
      )
    })

    test('an empty event list says so, with what is and is not recorded', async ({ page }) => {
      const backend = new MockBackend()
      backend.use(new MockDiagnostics())
      await launchApp(page, backend, '/diagnostics')
      await expect(page.getByTestId('diag-events-empty')).toContainText(
        'No safety event is recorded'
      )
      // Open without a click when the list is empty: an E-stop from the dock is not recorded.
      await expect(page.getByTestId('diag-events-note')).toBeVisible()
      await expect(page.getByTestId('diag-events-note')).toContainText(
        'E-stop clears are not recorded'
      )
      await expect(page.getByTestId('log-missing')).toContainText('No log file yet')
      await expectShellIntact(page)
    })

    test('log filter, search, Load older, redaction and text-only lines', async ({ page }) => {
      const backend = new MockBackend()
      const diag = backend.use(new MockDiagnostics({ files: { current: sampleLog() } }))
      await launchApp(page, backend, '/diagnostics')

      const lines = page.getByTestId('log-line')
      await expect(lines).toHaveCount(200)
      await expect(page.getByTestId('log-line-message').first()).toContainText('markup stays text')
      expect(await page.evaluate(() => (window as any).__pwned)).toBeUndefined()
      await expect(page.locator('[data-testid="log-line-message"] img')).toHaveCount(0)
      await expect(page.getByTestId('log-redactions')).toHaveText('1 value hidden by the backend.')
      await expect(page.getByTestId('log-lines')).toContainText('password=[redacted]')
      await expect(page.getByTestId('log-lines')).not.toContainText('hunter2')

      await page.getByTestId('log-older').click()
      await expect(lines).toHaveCount(400)
      await expect(page.getByTestId('log-older-why')).toHaveCount(0)
      const older = new URLSearchParams(diag.logQueries.at(-1))
      expect(Number(older.get('before'))).toBeGreaterThan(0)

      await page.getByTestId('log-level').selectOption('ERROR')
      await expect(page.getByTestId('log-line-level').first()).toHaveText('ERROR')
      await expect(lines).toHaveCount(12)
      await page.getByTestId('log-search').fill('tick 557')
      await expect(lines).toHaveCount(1)
      await expect(lines.first()).toContainText('tick 557')
      const q = new URLSearchParams(diag.logQueries.at(-1))
      expect(q.get('level')).toBe('ERROR')
      expect(q.get('q')).toBe('tick 557')
      await page.getByTestId('log-search').fill('no such text')
      await expect(page.getByTestId('log-empty')).toContainText('No line matches')

      // Long lines wrap inside the page.
      await page.getByTestId('log-search').fill('long xxx')
      await page.getByTestId('log-level').selectOption('')
      await expect(lines).toHaveCount(1)
      await expectShellIntact(page)
      await page.getByTestId('log-search').fill('')
      await expect(lines).toHaveCount(200)
      await page.getByTestId('log-viewer').scrollIntoViewIfNeeded()
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/diagnostics-logs-${size.name}.png` })
    })

    test('Follow polls for new lines and stops when switched off', async ({ page }) => {
      const backend = new MockBackend()
      const diag = backend.use(new MockDiagnostics({ files: { current: [logLine('first line')] } }))
      await launchApp(page, backend, '/diagnostics')
      await expect(page.getByTestId('log-line')).toHaveCount(1)

      await page.getByRole('switch', { name: 'Follow (every 3 s)' }).check()
      await expect(page.getByTestId('log-follow-state')).toHaveText(/Following/)
      diag.append([logLine('second line'), logLine('third line', 'WARNING')])
      await expect(page.getByTestId('log-line-message').first()).toHaveText('third line', {
        timeout: 8000,
      })
      await expect(page.getByTestId('log-announce')).toHaveText('2 new log lines.')
      await expect(page.getByTestId('log-lines')).toHaveAttribute('aria-live', 'off')
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/diagnostics-follow-${size.name}.png` })

      await page.getByRole('switch', { name: 'Follow (every 3 s)' }).uncheck()
      const asked = diag.logQueries.length
      await page.waitForTimeout(3500)
      expect(diag.logQueries.length).toBe(asked)
    })

    test('only the fixed file ids can be asked for; the mock refuses a hand-made traversal', async ({
      page,
    }) => {
      const backend = new MockBackend()
      const diag = backend.use(
        new MockDiagnostics({ files: { current: [logLine('now')], '1': [logLine('then')] } })
      )
      await launchApp(page, backend, '/diagnostics')
      const file = page.getByTestId('log-file')
      await expect(file.locator('option')).toHaveCount(6)
      expect(
        await file
          .locator('option')
          .evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value))
      ).toEqual(FIXED)
      await file.selectOption('1')
      await expect(page.getByTestId('log-line-message').first()).toHaveText('then')
      await file.selectOption('2')
      await expect(page.getByTestId('log-missing')).toContainText('No log file yet')
      for (const q of diag.logQueries) expect(FIXED).toContain(new URLSearchParams(q).get('file'))

      const answers = await page.evaluate(async () => {
        const out: Array<{ status: number; field: string | undefined }> = []
        for (const f of ['../../etc/passwd', '..%2F..%2Fetc%2Fpasswd', 'lawnberry.log', '6', '']) {
          const r = await fetch(`/api/v2/diagnostics/logs?file=${f}`)
          const body = await r.json()
          out.push({ status: r.status, field: body.errors?.[0]?.field })
        }
        return out
      })
      for (const a of answers) expect(a).toEqual({ status: 422, field: 'file' })
    })
  })
}
