// The stereo camera card on /tractor against the mocked backend (tests/e2e/utils/mock-stereo.ts
// models camera.py's /camera/stereo/* routes). Mocks only: nothing here ran against the real
// camera. Each eye of the mock picture is one flat colour, so the brightness the page measures on
// the displayed image is known. The card opens on the depth view; the raw eyes are one click away.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

const SIZES = [
  { name: '390x844', width: 390, height: 844 },
  { name: '1280x800', width: 1280, height: 800 },
]

const tid = (page: Page, id: string) => page.getByTestId(id)

async function openTractor(page: Page, backend: MockBackend, theme?: 'pro') {
  if (theme) {
    await page.addInitScript((value) => window.localStorage.setItem('lb_theme', value), theme)
  }
  await launchApp(page, backend, '/tractor')
  await expect(page.getByRole('heading', { name: 'Manual Control' })).toBeVisible()
  await expect(tid(page, 'stereo-card')).toBeVisible()
}

async function noHorizontalScroll(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
}

const readout = async (page: Page, id: string) => (await tid(page, id).innerText()).trim()
const numbers = (text: string) => (text.match(/\d+(?:\.\d+)?/g) ?? []).map(Number)

/** WCAG contrast of an element's text colour on the card's surface. */
async function contrast(page: Page, selector: string) {
  return page.evaluate((sel) => {
    const channels = (css: string) => (css.match(/[\d.]+/g) ?? []).slice(0, 3).map(Number)
    const luminance = ([r, g, b]: number[]) => {
      const lin = (v: number) => ((v /= 255) <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
      return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    }
    const el = document.querySelector(sel) as HTMLElement
    const card = document.querySelector('[data-testid="stereo-card"]') as HTMLElement
    const a = luminance(channels(getComputedStyle(el).color))
    const b = luminance(channels(getComputedStyle(card).backgroundColor))
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)
  }, selector)
}

for (const size of SIZES) {
  test.describe(`Stereo camera card at ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('opens on the depth view: the bottom camera panel shows the depth map, with its key', async ({ page }) => {
      const errors: string[] = []
      page.on('console', (message) => {
        if (message.type() === 'error') errors.push(message.text())
      })
      const backend = new MockBackend()
      await openTractor(page, backend)

      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE')
      await expect(tid(page, 'stereo-eye-depth')).toBeChecked()
      const image = tid(page, 'stereo-image')
      await expect(image).toBeVisible()
      await expect(image).toHaveAttribute('src', /eye=depth/)
      await expect(image).toHaveAttribute('alt', /depth map/)
      expect(await image.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
      await expect(tid(page, 'stereo-depth-note')).toContainText('not metres')
      await expect(tid(page, 'stereo-coverage')).toHaveText('41 % of the picture')
      // a depth map says nothing about the room's light: no brightness, no dark-scene verdict
      await expect(tid(page, 'stereo-brightness')).toHaveCount(0)

      expect(backend.stereo.requests.some((r) => r.includes('stream.mjpeg?eye=depth'))).toBe(true)
      expect(backend.stereo.requests.some((r) => r.includes('eye=both'))).toBe(false)
      expect(backend.unknownRequests).toEqual([])
      expect(errors).toEqual([])
      await noHorizontalScroll(page)
      if (process.env.LB_SHOT_DIR) {
        await tid(page, 'stereo-card').screenshot({
          path: `${process.env.LB_SHOT_DIR}/stereo-depth-${size.name}.png`,
        })
      }
    })

    test('shows both eyes live when asked, with the state line and the brightness of what it shows', async ({ page }) => {
      const errors: string[] = []
      page.on('console', (message) => {
        if (message.type() === 'error') errors.push(message.text())
      })
      const backend = new MockBackend()
      await openTractor(page, backend)
      await tid(page, 'stereo-eye-both').check()

      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE')
      const image = tid(page, 'stereo-image')
      await expect(image).toBeVisible()
      expect(await image.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
      await expect(tid(page, 'stereo-state')).toHaveText('Active')
      await expect(tid(page, 'stereo-resolution')).toHaveText('2560×960 (1280×960 per eye)')
      await expect(tid(page, 'stereo-age')).toHaveText('0.04 s')
      // Mock picture: left eye 120, right eye 40 (Rec. 709 luma of flat grey = its value).
      await expect(tid(page, 'stereo-brightness')).toContainText('left')
      const [left, right] = numbers(await readout(page, 'stereo-brightness'))
      expect(left).toBeCloseTo(120, 0)
      expect(right).toBeCloseTo(40, 0)

      expect(backend.stereo.requests.some((r) => r.includes('stream.mjpeg?eye=both'))).toBe(true)
      expect(backend.unknownRequests).toEqual([])
      expect(errors).toEqual([])
      await noHorizontalScroll(page)
    })

    test('says which camera is which, next to the Pi Camera v2 feed', async ({ page }) => {
      await openTractor(page, new MockBackend())
      await expect(tid(page, 'stereo-which')).toContainText('Hailo detector')
      await expect(tid(page, 'csi-which')).toContainText('Alta NPU detector')
      await expect(page.getByRole('heading', { name: 'Stereo camera' })).toBeVisible()
      await expect(page.getByRole('heading', { name: 'Pi Camera v2 feed' })).toBeVisible()
    })

    test('switches eye by keyboard and measures the eye it shows', async ({ page }) => {
      const backend = new MockBackend()
      await openTractor(page, backend)
      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE')

      await tid(page, 'stereo-eye-both').check()
      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE')
      await tid(page, 'stereo-eye-both').focus()
      await page.keyboard.press('ArrowLeft') // Both -> Right
      await expect(tid(page, 'stereo-eye-right')).toBeChecked()
      await expect(tid(page, 'stereo-image')).toHaveAttribute('src', /eye=right/)
      await expect(tid(page, 'stereo-brightness')).toContainText('right')
      const [right] = numbers(await readout(page, 'stereo-brightness'))
      expect(right).toBeCloseTo(40, 0)

      await page.keyboard.press('ArrowLeft') // Right -> Left
      await expect(tid(page, 'stereo-image')).toHaveAttribute('src', /eye=left/)
      await expect(tid(page, 'stereo-brightness')).toContainText('left')
      const [left] = numbers(await readout(page, 'stereo-brightness'))
      expect(left).toBeCloseTo(120, 0)
      expect(backend.stereo.requests.filter((r) => r.includes('eye=left'))).not.toEqual([])
    })

    test('a dark room is a dark scene, not a fault, in the eyes; the depth map is never called dark', async ({ page }) => {
      const backend = new MockBackend()
      backend.stereo.dark()
      await openTractor(page, backend)
      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE') // depth: no brightness verdict
      await expect(tid(page, 'stereo-dark')).toHaveCount(0)
      await tid(page, 'stereo-eye-both').check()
      await expect(tid(page, 'stereo-badge')).toHaveText('DARK')
      await expect(tid(page, 'stereo-dark')).toContainText('not a fault')
      await expect(tid(page, 'stereo-state')).toHaveText('Active')
      await noHorizontalScroll(page)
    })

    test('a camera service that cannot make depth says so and offers the two eyes', async ({ page }) => {
      const backend = new MockBackend()
      backend.stereo.noDepth('OpenCV is not available to compute depth')
      await openTractor(page, backend)
      await expect(tid(page, 'stereo-badge')).toHaveText('NO DEPTH')
      await expect(tid(page, 'stereo-overlay')).toContainText('Depth view unavailable')
      await expect(tid(page, 'stereo-overlay-detail')).toContainText('OpenCV')
      await expect(tid(page, 'stereo-image')).toHaveCount(0)
      expect(backend.stereo.requests.some((r) => r.includes('eye=depth'))).toBe(false) // not asked for

      await tid(page, 'stereo-raw-view').click()
      await expect(tid(page, 'stereo-eye-both')).toBeChecked()
      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE')
      await noHorizontalScroll(page)
    })

    test('a failed camera shows the service reason and no picture', async ({ page }) => {
      const backend = new MockBackend()
      backend.stereo.set({
        state: 'failed',
        error: 'no frame from the stereo camera in 15 reads',
        width: null,
        height: null,
        eye_width: null,
        last_frame_age_s: null,
      })
      await openTractor(page, backend)
      await expect(tid(page, 'stereo-badge')).toHaveText('FAILED')
      await expect(tid(page, 'stereo-overlay')).toContainText('Camera not delivering')
      await expect(tid(page, 'stereo-overlay-detail')).toHaveText(
        'no frame from the stereo camera in 15 reads'
      )
      await expect(tid(page, 'stereo-image')).toHaveCount(0)
      expect(backend.stereo.requests.some((r) => r.includes('stream.mjpeg'))).toBe(false)
      await noHorizontalScroll(page)
      if (process.env.LB_SHOT_DIR) {
        await tid(page, 'stereo-card').screenshot({
          path: `${process.env.LB_SHOT_DIR}/stereo-failed-${size.name}.png`,
        })
      }
    })

    test('a camera service that is not running, and a camera that went stale', async ({ page }) => {
      const backend = new MockBackend()
      backend.stereo.set({ state: 'unavailable' })
      await openTractor(page, backend)
      await expect(tid(page, 'stereo-overlay')).toContainText('Camera service not running')
      await expect(tid(page, 'stereo-image')).toHaveCount(0)

      backend.stereo.set({ state: 'active', last_frame_age_s: 5.5 })
      await tid(page, 'stereo-retry').click()
      await expect(tid(page, 'stereo-overlay')).toContainText('No fresh frame')
      await expect(tid(page, 'stereo-overlay-detail')).toContainText('5.5 s old')
      await expect(tid(page, 'stereo-badge')).toHaveText('NO FRAMES')
      await expect(tid(page, 'stereo-image')).toHaveCount(0)

      backend.stereo.set({ last_frame_age_s: 0.04 })
      await expect(tid(page, 'stereo-badge')).toHaveText('LIVE', { timeout: 10_000 })
    })

    for (const theme of [undefined, 'pro'] as const) {
      test(`is readable in the ${theme === 'pro' ? 'high-contrast (Sunlight)' : 'default'} theme`, async ({ page }) => {
        await openTractor(page, new MockBackend(), theme)
        await expect(tid(page, 'stereo-badge')).toHaveText('LIVE')
        await expect(page.locator('html')).toHaveAttribute('data-theme', theme ?? 'retro')
        expect(await contrast(page, '[data-testid="stereo-which"]')).toBeGreaterThanOrEqual(4.5)
        expect(await contrast(page, '[data-testid="stereo-state"]')).toBeGreaterThanOrEqual(4.5)
        const shot = process.env.LB_SHOT_DIR
        if (shot) {
          await tid(page, 'stereo-card').screenshot({
            path: `${shot}/stereo-${theme ?? 'default'}-${size.name}.png`,
          })
        }
      })
    }
  })
}
