// /ai: the detectors card and the Thor card against the real route shapes (mock-ai.ts): the
// shipped state, both detectors online, zero detections, a stale Alta, and a running Thor link
// in a safe hold. Both shell sizes; F3_SHOTS_DIR writes captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { ALTA_NEVER, HAILO_UNLOADED, THOR_LINK_RUNNING } from './utils/mock-ai'
import { launchApp } from './utils/test-setup'

const SHOTS = process.env.F3_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]

async function expectShellIntact(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
  const estop = page.getByTestId('estop-button')
  await expect(estop).toBeInViewport({ ratio: 1 })
  await estop.click({ trial: true, timeout: 3000 })
}

for (const size of SIZES) {
  test.describe(`ai page thor card ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('the shipped state: the link off in config, the reasons shown, uploads off', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('thor-card')
      await expect(card.getByTestId('thor-badge')).toContainText('Off')
      await expect(card.getByTestId('thor-off')).toContainText('config/thor_link.yaml sets enabled: false')
      await expect(card.getByTestId('thor-geofence')).toContainText('the link has no geofence')
      await expect(card.getByTestId('thor-detections')).toContainText('Not sent: camera geometry not measured')
      await expect(card.getByTestId('thor-uploads-off')).toContainText('THOR_UPLOAD_ENABLED=1')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-thor-off-${size.name}.png` })
    })

    test('a running link in a safe hold says why in words, with the upload queue', async ({ page }) => {
      const backend = new MockBackend()
      backend.ai.thorLink = {
        ...THOR_LINK_RUNNING,
        fresh: false,
        plan_age_s: null,
        safe_hold: true,
        hold_reason: 'link_timeout',
        // In a hold the follower drives nothing: its own stand-down reason, as the backend reports it.
        follower: { ...THOR_LINK_RUNNING.follower, state: 'idle', reason: 'no usable plan', driving: false },
      }
      backend.ai.thorUploads = {
        enabled: true,
        running: true,
        server: 'http://thor.local:8000',
        tasks: [
          {
            task_id: 't1',
            session_id: 'session-20261207-0900',
            status: 'uploading',
            progress_percent: 62.5,
            last_error: '',
            created_at: '2026-12-07T09:00:00+00:00',
          },
        ],
      }
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('thor-card')
      await expect(card.getByTestId('thor-badge')).toContainText('Safe hold')
      await expect(card.getByTestId('thor-hold')).toHaveText('Holding: no downlink inside the timeout.')
      await expect(card.getByTestId('thor-plan-age')).toHaveText('No plan')
      await expect(card.getByTestId('thor-follower')).toHaveText('idle: no usable plan')
      await expect(card.getByTestId('thor-geofence')).toContainText('Same')
      await expect(card.getByTestId('thor-queue')).toHaveText('1 uploading')
      await expect(card.getByTestId('thor-newest')).toHaveText('session-20261207-0900: uploading, 63 %')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-thor-hold-${size.name}.png` })
    })

    test('detectors, shipped state: Hailo offline and Alta never reported, with the cameras and models named', async ({
      page,
    }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('detectors-card')
      await expect(card.getByTestId('detector-hailo-badge')).toContainText('Offline: unloaded')
      await expect(card.getByTestId('detector-hailo-what')).toContainText("USB stereo camera's left eye (YOLO26s)")
      await expect(card.getByTestId('detector-hailo-note')).toHaveText('No analysed frame yet')
      await expect(card.getByTestId('detector-alta_npu-badge')).toContainText('Never reported')
      await expect(card.getByTestId('detector-alta_npu-what')).toContainText('Pi Camera v2 stream (SSDLite MobileDet)')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-detectors-off-${size.name}.png` })
    })

    test('detectors online with zero detections are not called healthy or broken; a stale Alta says so', async ({
      page,
    }) => {
      const backend = new MockBackend()
      backend.ai.detectors = [
        {
          ...HAILO_UNLOADED,
          online: true,
          state: 'active',
          model: 'zoo-yolo26s-coco',
          hardware_available: true,
          detections_error: undefined,
          frame: { frame_id: 'stereo_left_000412', age_s: 0.05, width: 1280, height: 960, source: 'stereo_left' },
          detections: [],
        },
        {
          ...ALTA_NEVER,
          delegate: 'npu',
          age_ms: 5400,
          detail: 'The last set (NPU) is 5400 ms old: offline after 2000 ms.',
        },
      ]
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('detectors-card')
      await expect(card.getByTestId('detector-hailo-badge')).toContainText('Online')
      await expect(card.getByTestId('detector-hailo-count')).toHaveText('0 detections')
      await expect(card.getByTestId('detector-hailo-note')).toContainText('neither a healthy nor a broken reading')
      await expect(card.getByTestId('detector-alta_npu-badge')).toContainText('Offline: last set is old')
      await expect(card.getByTestId('detector-alta_npu-age')).toHaveText('5.4 s old')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-detectors-zero-${size.name}.png` })
    })
  })
}
