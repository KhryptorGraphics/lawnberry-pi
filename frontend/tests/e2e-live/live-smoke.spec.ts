// Live smoke: the built dashboard against a REAL backend in SIM_MODE=1.
// No route mocking anywhere in this file. It runs only when LB_LIVE_BASE_URL is
// set (see playwright.live.config.ts) and is outside the normal `npx playwright
// test` run. It drives the simulated tractor through the API: never point it at
// the mower. A workstation SIM run validates nothing on the machine.
//
//   LB_LIVE_OUT=<dir>  also writes viewport screenshots to <dir>/shots and the
//                      per-route console errors / non-2xx responses to <dir>/live-report.json
import { test, expect, type APIRequestContext, type Page } from '@playwright/test'
import { mkdirSync, writeFileSync, existsSync, readFileSync } from 'node:fs'

const LIVE = process.env.LB_LIVE_BASE_URL
const OUT = process.env.LB_LIVE_OUT
const SHOTS = OUT ? `${OUT}/shots` : null
if (SHOTS) mkdirSync(SHOTS, { recursive: true })

test.skip(!LIVE, 'LB_LIVE_BASE_URL is not set: the live smoke needs a running SIM backend')

const SIZES = [
  { name: '1280x800', width: 1280, height: 800 },
  { name: '360x740', width: 360, height: 740 },
]

// Its own rate-limit bucket (the backend keys the bucket on X-Client-Id).
const SETUP_HEADERS = { 'X-Client-Id': 'live-smoke-setup' }
const tid = (page: Page, id: string) => page.getByTestId(id)

async function post(request: APIRequestContext, path: string, data: unknown = {}) {
  const res = await request.post(path, { data, headers: SETUP_HEADERS })
  return { status: res.status(), body: await res.json().catch(() => null) }
}
async function tractorState(request: APIRequestContext) {
  return (await request.get('/api/v2/tractor/state', { headers: SETUP_HEADERS })).json()
}
/** Clear, revoke, engine mark off, starter rested: the same start for every test. */
async function resetTractor(request: APIRequestContext) {
  await post(request, '/api/v2/tractor/starter/stop')
  await post(request, '/api/v2/tractor/blade', { engaged: false })
  await post(request, '/api/v2/tractor/clear-emergency')
  await post(request, '/api/v2/tractor/revoke')
  await post(request, '/api/v2/tractor/stop-engine')
  await expect
    .poll(async () => (await tractorState(request)).rest_remaining_s, {
      timeout: 15_000,
      intervals: [500],
    })
    .toBe(0)
  const s = await tractorState(request)
  expect(s.enabled, 'the SIM backend must run with tractor.yaml enabled: true').toBe(true)
  expect(s.authorized).toBe(false)
  expect(s.emergency_stop_active).toBe(false)
}

// The simulated GPS sits here (backend SIM); mission waypoints go next to it.
const SIM_LAT = 37.42201
const SIM_LON = -122.08411
let waypointSeq = 0
/**
 * Two waypoints with ids no other mission has. The ids must be unique across
 * missions: the backend finds a waypoint's mission by waypoint id, and a
 * reused id makes a started mission report "running" without ever driving.
 */
function waypoints() {
  const n = `${Date.now()}-${waypointSeq++}`
  return [
    { id: `wp-${n}-a`, lat: SIM_LAT + 0.0003, lon: SIM_LON, blade_on: false, speed: 50 },
    { id: `wp-${n}-b`, lat: SIM_LAT + 0.0003, lon: SIM_LON + 0.0003, blade_on: false, speed: 50 },
  ]
}

/** Authorise, then hold the starter for about 0.8 s and release: the engine mark becomes "running (assumed)". */
async function authoriseAndCrank(request: APIRequestContext) {
  await post(request, '/api/v2/tractor/authorize')
  const start = await post(request, '/api/v2/tractor/starter/start')
  expect(start.body.status, `starter refused: ${start.body.reason}`).toBe('ok')
  for (let i = 0; i < 3; i++) {
    await new Promise((resolve) => setTimeout(resolve, 250))
    await post(request, '/api/v2/tractor/starter/keepalive')
  }
  const stop = await post(request, '/api/v2/tractor/starter/stop')
  expect(stop.body.crank_end_reason).toBe('released')
}

interface Finding {
  route: string
  size: string
  consoleErrors: string[]
  badResponses: string[]
  failedRequests: string[]
}
const findings: Finding[] = []

/** Collects console errors, page errors, non-2xx/3xx responses and failed requests for one route. */
function watch(page: Page, route: string, size: string): Finding {
  const f: Finding = { route, size, consoleErrors: [], badResponses: [], failedRequests: [] }
  page.on('console', (m) => {
    if (m.type() === 'error') f.consoleErrors.push(m.text().slice(0, 300))
  })
  page.on('pageerror', (e) => f.consoleErrors.push(`pageerror: ${String(e).slice(0, 300)}`))
  page.on('response', (r) => {
    if (r.status() >= 400) {
      const u = new URL(r.url())
      f.badResponses.push(`${r.status()} ${r.request().method()} ${u.pathname}`)
    }
  })
  page.on('requestfailed', (r) => {
    const u = new URL(r.url())
    // An aborted request on navigation is the browser, not the backend.
    if (r.failure()?.errorText !== 'net::ERR_ABORTED')
      f.failedRequests.push(`${r.method()} ${u.pathname} ${r.failure()?.errorText ?? ''}`)
  })
  findings.push(f)
  return f
}

async function shot(page: Page, name: string, size: string) {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}-${size}.png` })
}

test.afterAll(() => {
  if (!OUT) return
  const file = `${OUT}/live-report.json`
  const prior: Finding[] = existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) : []
  writeFileSync(file, JSON.stringify([...prior, ...findings], null, 1))
})

for (const size of SIZES) {
  test.describe(`live smoke at ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test.beforeEach(async ({ request }) => {
      await resetTractor(request)
    })
    test.afterEach(async ({ request }) => {
      // Leave the simulated machine stopped and unauthorised whatever happened.
      await post(request, '/api/v2/tractor/starter/stop')
      await post(request, '/api/v2/tractor/blade', { engaged: false })
      await post(request, '/api/v2/tractor/revoke')
    })

    test('dashboard: SIMULATED marker, live telemetry age, status bar', async ({ page }) => {
      const f = watch(page, '/', size.name)
      await page.goto('/')
      await expect(tid(page, 'status-mode')).toContainText(/simulated/i)
      await expect(page.locator('.retro-app')).toHaveAttribute('data-mode', 'sim')
      await expect(page.locator('.retro-app')).toHaveAttribute('data-telemetry', 'live')
      await expect(tid(page, 'status-estop')).toBeVisible()
      await expect(tid(page, 'status-controllers')).toContainText(/sim/i)
      // On a phone the nominal pills (link, telemetry age) fold behind "Status +N".
      if (await tid(page, 'status-more').isVisible()) await tid(page, 'status-more').click()
      await expect(tid(page, 'status-link')).toContainText(/live/i)
      // The age counts from real telemetry ticks: it must be fresh, and still fresh later.
      const fresh = tid(page, 'status-freshness')
      await expect(fresh).toBeVisible()
      const first = (await fresh.innerText()).trim()
      await page.waitForTimeout(3000)
      const later = (await fresh.innerText()).trim()
      test.info().annotations.push({ type: 'freshness', description: `${first} -> ${later}` })
      expect(later, 'telemetry is not reported stale').not.toMatch(/stale|no data|unknown/i)
      expect(later, 'the age is a number of seconds').toMatch(/\d+(\.\d+)?\s*s/i)
      await expect(tid(page, 'estop-button')).toBeVisible()
      // With the tractor enabled the dashboard shows the engine card, not the battery card;
      // the banner carries the battery estimate from the real telemetry.power topic.
      await expect(page.getByText(/POWER:\s*\d+\.\d+V\s*\|\s*EST\./i)).toBeVisible()
      await shot(page, 'dashboard', size.name)
      expect(f.consoleErrors, 'console errors on /').toEqual([])
    })

    test('/tractor: locked -> authorise -> lever -> neutral -> crank -> blade -> E-stop -> clear -> locked', async ({
      page,
      request,
    }) => {
      const f = watch(page, '/tractor', size.name)
      await page.goto('/tractor')
      await expect(page.getByRole('heading', { name: 'Manual Control' })).toBeVisible()

      // Locked, with the reason in words.
      await expect(tid(page, 'fact-authorised')).toHaveText('not authorised')
      await expect(tid(page, 'left-lever-slider')).toBeDisabled()
      await expect(tid(page, 'starter-hold')).toBeDisabled()
      await expect(page.getByText('Not authorised: press Authorise.').first()).toBeVisible()
      await expect(tid(page, 'interlocks-source')).toContainText("mower's own list")
      await shot(page, 'tractor-1-locked', size.name)

      // Authorise.
      await tid(page, 'authorise-toggle').click()
      await expect(tid(page, 'fact-authorised')).toHaveText('authorised')
      await expect(tid(page, 'left-lever-slider')).toBeEnabled()
      expect((await tractorState(request)).authorized).toBe(true)

      // Move a lever: the backend, not the page, must hold the value.
      await tid(page, 'spring-toggle').uncheck()
      await page.evaluate(() => {
        const el = document.querySelector('[data-testid="left-lever-slider"]') as HTMLInputElement
        el.focus()
        el.value = '0.4'
        el.dispatchEvent(new Event('input', { bubbles: true }))
      })
      await expect.poll(async () => (await tractorState(request)).left_lever).toBeCloseTo(0.4, 1)
      await expect(tid(page, 'fact-left')).not.toHaveText('neutral')
      await shot(page, 'tractor-2-lever', size.name)

      // Both levers to neutral.
      await tid(page, 'neutral-both').scrollIntoViewIfNeeded()
      await tid(page, 'neutral-both').click()
      await expect.poll(async () => (await tractorState(request)).left_lever).toBe(0)
      await expect(tid(page, 'fact-left')).toHaveText('neutral')

      // Hold to crank for about a second, then release.
      const hold = tid(page, 'starter-hold')
      await hold.scrollIntoViewIfNeeded()
      await expect(hold).toBeEnabled()
      const box = (await hold.boundingBox())!
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
      await page.mouse.down()
      await expect(hold).toContainText('CRANKING')
      await expect.poll(async () => (await tractorState(request)).cranking).toBe(true)
      await page.waitForTimeout(1100)
      await shot(page, 'tractor-3-cranking', size.name)
      await page.mouse.up()
      await expect.poll(async () => (await tractorState(request)).cranking).toBe(false)
      const afterCrank = await tractorState(request)
      expect(afterCrank.crank_end_reason).toBe('released')
      expect(afterCrank.engine_state).toBe('assumed_running')
      await expect(tid(page, 'engine-badge')).toHaveText('RUNNING (ASSUMED)')
      await expect(tid(page, 'starter-last')).toContainText('released by you')
      await expect(tid(page, 'fact-engine')).toContainText(/assumed running/i)
      await shot(page, 'tractor-4-cranked', size.name)

      // Engage the blade, with the confirmation.
      await tid(page, 'blade-toggle').scrollIntoViewIfNeeded()
      await tid(page, 'blade-toggle').click()
      const dialog = page.getByRole('alertdialog')
      await expect(dialog).toBeVisible()
      await shot(page, 'tractor-5-blade-confirm', size.name)
      await dialog.getByRole('button').last().click()
      await expect.poll(async () => (await tractorState(request)).blade_engaged).toBe(true)
      await expect(tid(page, 'blade-state')).toHaveText('ENGAGED')

      // Shell E-stop.
      await tid(page, 'estop-button').click()
      await expect(tid(page, 'estop-latched')).toBeVisible()
      await expect(tid(page, 'banner-estop')).toBeVisible()
      const latched = await tractorState(request)
      expect(latched.emergency_stop_active).toBe(true)
      expect(latched.authorized).toBe(false)
      expect(latched.blade_engaged).toBe(false)
      await expect(tid(page, 'left-lever-slider')).toBeDisabled()
      await expect(tid(page, 'starter-hold')).toBeDisabled()
      await expect(tid(page, 'fact-estop')).toHaveText('LATCHED')
      // The backend would accept an authorise under the latch; the page does not offer one.
      await expect(tid(page, 'authorise-toggle')).toBeDisabled()
      await shot(page, 'tractor-6-estop', size.name)

      // Clear: still locked until authorised again.
      await tid(page, 'estop-clear').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Clear E-stop' }).click()
      await expect.poll(async () => (await tractorState(request)).emergency_stop_active).toBe(false)
      await expect(tid(page, 'fact-estop')).toHaveText('clear')
      await expect(tid(page, 'fact-authorised')).toHaveText('not authorised')
      await expect(tid(page, 'left-lever-slider')).toBeDisabled()
      await shot(page, 'tractor-7-cleared-locked', size.name)

      await tid(page, 'authorise-toggle').scrollIntoViewIfNeeded()
      await tid(page, 'authorise-toggle').click()
      await expect(tid(page, 'left-lever-slider')).toBeEnabled()

      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth
      )
      expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
      expect(f.consoleErrors, 'console errors on /tractor').toEqual([])
      expect(f.badResponses, 'non-2xx on /tractor').toEqual([])
    })

    test('/controllers: the real SIM payload and the power panel', async ({ page }) => {
      const f = watch(page, '/controllers', size.name)
      await page.goto('/controllers')
      await expect(tid(page, 'controllers-view')).toBeVisible()
      await expect(tid(page, 'controllers-simulated')).toBeVisible()
      await expect(tid(page, 'peer-status')).toBeVisible()
      await expect(page.locator('.retro-app')).toHaveAttribute('data-telemetry', 'live')
      // telemetry.sensors carries a (simulated) roll and pitch, but the tilt cutoff itself reports
      // no reading (tractor.tilt_protection_active false): the warning must follow the cutoff.
      await page.waitForTimeout(1500)
      await expect(tid(page, 'tilt-warning')).toBeVisible()
      await expect(tid(page, 'power-table')).toBeVisible()
      await expect(tid(page, 'power-ch-3')).toContainText(/battery/i)
      await expect(tid(page, 'controllers-error')).toHaveCount(0)
      await shot(page, 'controllers', size.name)
      await tid(page, 'power-table').scrollIntoViewIfNeeded()
      await shot(page, 'controllers-power', size.name)
      expect(f.consoleErrors, 'console errors on /controllers').toEqual([])
      expect(f.badResponses, 'non-2xx on /controllers').toEqual([])
    })

    test('mission planner: a refused start shows the backend reason in plain words', async ({
      page,
      request,
    }) => {
      const created = await post(request, '/api/v2/missions/create', {
        name: `live-smoke-${size.name}-${Date.now()}`,
        waypoints: waypoints(),
      })
      expect(created.status).toBe(200)
      const name = created.body.name as string

      // Engine marked running but NOT authorised: only the backend can refuse this one.
      await authoriseAndCrank(request)
      await post(request, '/api/v2/tractor/revoke')
      const s = await tractorState(request)
      expect(s.engine_running).toBe(true)
      expect(s.authorized).toBe(false)

      const f = watch(page, '/mission-planner', size.name)
      await page.goto('/mission-planner')
      await page.getByRole('button', { name: new RegExp(name) }).click()
      await tid(page, 'mission-start').scrollIntoViewIfNeeded()
      await shot(page, 'mission-1-selected', size.name)
      const start = tid(page, 'mission-start')
      const text = page.locator('[data-testid="mission-error"], [data-testid="start-why"]')
      if (await start.isEnabled()) await start.click()
      await expect(text.first()).toBeVisible()
      const shown = (await text.allInnerTexts()).join(' | ')
      test.info().annotations.push({ type: 'refusal-shown', description: shown })
      expect(shown, 'no raw enum on screen').not.toMatch(
        /not_authorized|engine_not_running|invalid_state/
      )
      expect(shown).toMatch(/not authorised/i)
      await shot(page, 'mission-2-refused', size.name)
      // The refusal is a 409 the UI handles; nothing else may fail.
      expect(
        f.badResponses.filter((r) => !/^409 POST \/api\/v2\/missions\/[^/]+\/start$/.test(r))
      ).toEqual([])
      expect(
        f.consoleErrors.filter((e) => !/409/.test(e)),
        'console errors on /mission-planner'
      ).toEqual([])
      await post(request, '/api/v2/tractor/stop-engine')
    })

    test('mission planner: a mission that drives is paused by a revoke, and the page says why in words', async ({
      page,
      request,
    }) => {
      // A boundary around the simulated GPS position, so the backend's geofence check passes.
      const d = 0.0006
      const ring = [
        [SIM_LON - d, SIM_LAT - d],
        [SIM_LON + d, SIM_LAT - d],
        [SIM_LON + d, SIM_LAT + d],
        [SIM_LON - d, SIM_LAT + d],
        [SIM_LON - d, SIM_LAT - d],
      ]
      const saved = await request.put('/api/v2/map/configuration?config_id=default', {
        headers: SETUP_HEADERS,
        data: {
          zones: [{ zone_id: 'yard', zone_type: 'boundary', name: 'yard', geometry: { type: 'Polygon', coordinates: [ring] } }],
          provider: 'osm',
          markers: [],
        },
      })
      expect(saved.status()).toBe(200)
      const created = await post(request, '/api/v2/missions/create', {
        name: `live-drive-${size.name}-${Date.now()}`,
        waypoints: waypoints(),
      })
      const id = created.body.id as string
      const name = created.body.name as string
      await authoriseAndCrank(request)

      const f = watch(page, '/mission-planner (driving)', size.name)
      await page.goto('/mission-planner')
      await page.getByRole('button', { name: new RegExp(name) }).click()
      await tid(page, 'mission-start').scrollIntoViewIfNeeded()
      await expect(tid(page, 'mission-start')).toBeEnabled()
      await tid(page, 'mission-start').click()
      await expect(tid(page, 'mission-status-badge')).toHaveText('Running')
      await expect.poll(async () => (await tractorState(request)).moving, { timeout: 8000 }).toBe(true)
      await shot(page, 'mission-3-running', size.name)

      // Revoke: the levers go to neutral and the backend pauses the mission with pause_reason not_authorized.
      await post(request, '/api/v2/tractor/revoke')
      await expect.poll(async () => (await tractorState(request)).left_lever, { timeout: 5000 }).toBe(0)
      await expect(tid(page, 'mission-status-badge')).toHaveText('Paused', { timeout: 8000 })
      const reason = tid(page, 'paused-reason')
      await expect(reason).toContainText('The tractor is not authorised')
      expect(await reason.innerText(), 'no raw enum on screen').not.toMatch(/not_authorized/)
      await shot(page, 'mission-4-paused-by-revoke', size.name)

      await tid(page, 'mission-abort').scrollIntoViewIfNeeded()
      await tid(page, 'mission-abort').click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Abort mission' }).click()
      await expect
        .poll(async () => (await (await request.get(`/api/v2/missions/${id}/status`, { headers: SETUP_HEADERS })).json()).status)
        .toBe('aborted')
      expect(f.badResponses, 'non-2xx while a mission drives').toEqual([])
      expect(f.consoleErrors, 'console errors while a mission drives').toEqual([])
      await post(request, '/api/v2/tractor/stop-engine')
    })

    test('/telemetry shows the real readings, each with its age', async ({ page }) => {
      const f = watch(page, '/telemetry (values)', size.name)
      await page.goto('/telemetry')
      const card = (label: string) => page.locator('.metric-widget', { hasText: label }).first()
      // The SIM backend reports RTK_FIXED with 18 satellites and a battery voltage.
      await expect(card('RTK Fix')).toContainText(/RTK fixed/i)
      await expect(card('Satellites')).toContainText(/\d+/)
      await expect(card('Battery Voltage')).toContainText(/\d+\.\d/)
      await expect(card('Roll')).not.toContainText('No stream reported')
      await expect(page.locator('.stream-table tbody tr').first()).toBeVisible()
      // Roll and pitch are being read, but the tilt cutoff says it is not protecting: say so.
      await expect(tid(page, 'tilt-warning')).toBeVisible()
      await shot(page, 'telemetry-values', size.name)
      expect(f.consoleErrors, 'console errors on /telemetry').toEqual([])
      expect(f.badResponses, 'non-2xx on /telemetry').toEqual([])
    })

    for (const route of ['/rtk', '/telemetry', '/ai', '/settings', '/maps', '/planning', '/docs']) {
      test(`${route} loads without console errors or failed requests`, async ({ page }) => {
        const f = watch(page, route, size.name)
        await page.goto(route)
        await expect(page.locator('h1, h2').first()).toBeVisible()
        await page.waitForLoadState('networkidle', { timeout: 6000 }).catch(() => undefined)
        await page.waitForTimeout(1500)
        await shot(page, `route${route.replace(/\//g, '-')}`, size.name)
        expect(f.failedRequests, `failed requests on ${route}`).toEqual([])
        expect(f.consoleErrors, `console errors on ${route}`).toEqual([])
        expect(f.badResponses, `non-2xx on ${route}`).toEqual([])
      })
    }
  })
}
