// The shell E-stop must take a press on every route that carries a map, at phone size,
// while the page around it is busy: tiles loading, the map panned and zoomed, a popup
// open, the imagery download progressing, the coverage preview drawn, the "due"
// banner coming and going, the page scrolled, the route changing mid-load, and the
// feed going stale or the socket dropping.
//
// Three things are asserted, each of which a covered or moving E-stop would break:
//   1. every press reaches the backend (the mock counts POST /tractor/emergency-stop);
//   2. on every animation frame the topmost element at the button's centre is the
//      button, and the button is inside the viewport (a per-frame sampler, so a
//      one-frame cover is seen, not just the moment Playwright looked);
//   3. the button keeps ONE box (x, y, width, height) from the first stable frame on,
//      whether the feed is live, stale or down, and whether the stop is idle, in
//      flight or latched.
//
// The popup is synthetic: the app opens no Leaflet popup today, so one is injected
// into the map's popup pane with an absurd z-index and the size of the whole map.
// The CPU-throttled variant slows the page 4x through CDP (the machine is untouched).
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

const ROUTES = ['/maps', '/mission-planner', '/planning'] as const
const PRESSES = 60

function lawn(lat = 37.7749, lng = -122.4194, eastM = 60, northM = 30) {
  const dLng = eastM / (111320 * Math.cos((lat * Math.PI) / 180))
  const dLat = northM / 111320
  return {
    zone_id: 'boundary_1',
    zone_type: 'boundary',
    name: 'Back lawn',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [lng, lat],
          [lng + dLng, lat],
          [lng + dLng, lat + dLat],
          [lng, lat + dLat],
          [lng, lat],
        ],
      ],
    },
  }
}

/** Installed before the app: samples the E-stop on every frame for the whole test. */
async function installSampler(page: Page) {
  await page.addInitScript(() => {
    const w = window as any
    w.__estop = { frames: 0, covered: [] as string[], outside: 0, rects: [] as string[], t0: performance.now() }
    const tick = () => {
      const s = w.__estop
      s.frames++
      const b = document.querySelector('[data-testid="estop-button"]') as HTMLElement | null
      if (b) {
        const r = b.getBoundingClientRect()
        const settled = performance.now() - s.t0 > 1500 // font swap and first layout are done
        const key = `${r.x.toFixed(1)},${r.y.toFixed(1)},${r.width.toFixed(1)}x${r.height.toFixed(1)}`
        if (settled && s.rects[s.rects.length - 1] !== key) s.rects.push(key)
        const cx = r.x + r.width / 2
        const cy = r.y + r.height / 2
        const top = document.elementFromPoint(cx, cy)
        if (!top?.closest('[data-estop]') && s.covered.length < 20) {
          s.covered.push(`${top?.tagName}.${String((top as HTMLElement | null)?.className).slice(0, 60)}`)
        }
        if (r.top < 0 || r.bottom > innerHeight + 0.5 || r.left < 0 || r.right > innerWidth + 0.5) s.outside++
      }
      requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
  })
}

/** Something the size of the map, on top of everything inside it, as a popup would be. */
async function injectFakePopup(page: Page) {
  await page.evaluate(() => {
    const pane = document.querySelector('.leaflet-popup-pane') ?? document.querySelector('.leaflet-container')
    if (!pane || document.getElementById('fake-popup')) return
    const el = document.createElement('div')
    el.id = 'fake-popup'
    el.className = 'leaflet-popup'
    el.setAttribute('style', 'position:fixed;left:0;top:0;width:100vw;height:100vh;z-index:2147483000;background:rgba(0,0,0,.3)')
    pane.appendChild(el)
  })
}
async function removeFakePopup(page: Page) {
  await page.evaluate(() => document.getElementById('fake-popup')?.remove())
}

async function drag(page: Page, dx: number, dy: number) {
  const map = page.locator('.leaflet-container').first()
  const box = await map.boundingBox()
  if (!box || box.y > 700 || box.y + box.height < 100) return
  const x = box.x + box.width / 2
  const y = Math.max(120, Math.min(box.y + 80, 600))
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + dx, y + dy, { steps: 4 })
  await page.mouse.up()
}

type Disturb = (page: Page, backend: MockBackend, i: number) => Promise<void>

const common: Disturb[] = [
  async (page) => { await page.evaluate(() => window.scrollTo(0, Math.floor(Math.random() * document.documentElement.scrollHeight))) },
  async (page) => { await page.evaluate(() => window.scrollTo(0, 0)) },
  async (page) => { await page.mouse.wheel(0, 400) },
  async (page) => { await injectFakePopup(page) },
  async (page) => { await removeFakePopup(page) },
  async (page) => { await drag(page, 70, -40) },
  async (page) => { await drag(page, -60, 50) },
  // route change mid-load, with no wait for the new view
  async (page, _b, i) => {
    const to = ROUTES[i % ROUTES.length]
    await page.evaluate((path) => {
      const app = (document.querySelector('#app') as any)?.__vue_app__
      void app?.config.globalProperties.$router.push(path)
    }, to)
  },
]

function perRoute(route: string): Disturb[] {
  const own: Disturb[] = []
  if (route === '/maps') {
    own.push(
      async (page) => {
        // start (or restart) an imagery download: the panel grows a progress block
        const start = page.getByTestId('imagery-download-place')
        if (await start.isVisible().catch(() => false)) await start.click({ timeout: 500 }).catch(() => undefined)
      },
      async (page) => {
        const preview = page.getByTestId('coverage-preview')
        if (await preview.isVisible().catch(() => false)) await preview.click({ timeout: 500 }).catch(() => undefined)
      }
    )
  }
  if (route === '/planning') {
    own.push(async (_page, backend) => {
      const s = backend.schedules.seedSchedule({ name: `Strip ${Math.random().toString(36).slice(2, 6)}` })
      backend.schedules.makeDue(s.id)
    })
  }
  return [...common, ...own]
}

for (const throttle of [1, 4]) {
  for (const route of ROUTES) {
    test(`E-stop takes ${PRESSES} presses on ${route} at 360x740${throttle > 1 ? ` with the page throttled ${throttle}x` : ''}`, async ({ page }) => {
      test.setTimeout(240_000)
      await page.setViewportSize({ width: 360, height: 740 })
      const backend = new MockBackend()
      backend.savedMap.zones.push(lawn())
      await installSampler(page)
      if (throttle > 1) {
        const cdp = await page.context().newCDPSession(page)
        await cdp.send('Emulation.setCPUThrottlingRate', { rate: throttle })
      }
      await launchApp(page, backend, route)
      await page.waitForTimeout(1600) // idle and live: the box every later state must match

      const disturb = perRoute(route)
      const estop = page.getByTestId('estop-button')
      let pressed = 0
      for (let i = 0; i < PRESSES; i++) {
        // Phases: live, then a silent feed (stale), then a dropped socket (link down).
        if (i === 20) await backend.silenceTractorFeed(page)
        if (i === 40) await page.evaluate(() => { for (const ws of (window as any).__FAKE_WEBSOCKETS__ ?? []) ws.close?.() })
        // A disturbance, started and NOT waited for settling: the press follows at once.
        await disturb[i % disturb.length](page, backend, i).catch(() => undefined)
        await estop.click({ timeout: 3000 })
        pressed++
        await expect.poll(() => backend.emergencyCalls.length, { timeout: 5000, message: `press ${pressed} reached the backend` }).toBe(pressed)
      }
      await removeFakePopup(page)

      const s = await page.evaluate(() => (window as any).__estop)
      console.log(`[hammer ${route} x${throttle}] frames=${s.frames} covered=${s.covered.length} outside=${s.outside} rects=${JSON.stringify(s.rects)}`)
      expect(backend.emergencyCalls.length, 'every press hit').toBe(PRESSES)
      expect(s.covered, 'nothing lay over the E-stop on any frame').toEqual([])
      expect(s.outside, 'the E-stop stayed inside the viewport on every frame').toBe(0)
      expect(s.rects.length, `the E-stop kept one box across live, stale, down and latched: ${s.rects.join(' | ')}`).toBeLessThanOrEqual(1)
    })
  }
}

// The E-stop is reachable with the maps' own panels open, checked on every frame too.
test('E-stop is reachable with the imagery download and the coverage preview open at 360x740', async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 740 })
  const backend = new MockBackend()
  backend.savedMap.zones.push(lawn())
  await installSampler(page)
  await launchApp(page, backend, '/maps')
  await page.getByLabel('Latitude').fill('37.7749')
  await page.getByLabel('Longitude').fill('-122.4194')
  await page.getByTestId('imagery-download-place').click()
  await expect(page.getByTestId('imagery-progress')).toBeVisible()
  await page.getByTestId('coverage-preview').click()
  await injectFakePopup(page)
  await page.getByTestId('estop-button').click({ timeout: 3000 })
  await expect.poll(() => backend.emergencyCalls.length).toBe(1)
  const s = await page.evaluate(() => (window as any).__estop)
  expect(s.covered).toEqual([])
})
