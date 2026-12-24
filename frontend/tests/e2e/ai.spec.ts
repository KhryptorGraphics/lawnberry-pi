// /ai: the detectors card, the cut-line card and the Thor card against the real route shapes
// (mock-ai.ts): the shipped state, both detectors online, zero detections, a stale Alta, a cut
// line drawn on its full 40 x 40 grid, and a running Thor link in a safe hold. Both shell sizes;
// F3_SHOTS_DIR writes captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { ALTA_NEVER, CUTLINE_NEVER, HAILO_UNLOADED, THOR_LINK_RUNNING } from './utils/mock-ai'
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

    test('detectors, shipped state: Hailo down and Alta never reported, with the cameras and models named', async ({
      page,
    }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('detectors-card')
      await expect(card.getByTestId('detector-hailo-badge')).toContainText('Down')
      await expect(card.getByTestId('detector-hailo-service')).toHaveText('unloaded')
      await expect(card.getByTestId('detector-hailo-what')).toContainText("USB stereo camera's left eye (YOLO26s)")
      await expect(card.getByTestId('detector-hailo-note')).toHaveText('No analysed frame yet')
      await expect(card.getByTestId('detector-alta_npu-badge')).toContainText('Never reported')
      await expect(card.getByTestId('detector-alta_npu-what')).toContainText('Pi Camera v2 stream')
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
          detector: { state: 'live', age_s: 0.1 },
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
      await expect(card.getByTestId('detector-hailo-badge')).toContainText('Live')
      await expect(card.getByTestId('detector-hailo-count')).toHaveText('0 detections')
      await expect(card.getByTestId('detector-hailo-note')).toContainText('neither a healthy nor a broken reading')
      await expect(card.getByTestId('detector-alta_npu-badge')).toContainText('Offline: last set is old')
      await expect(card.getByTestId('detector-alta_npu-age')).toHaveText('5.4 s old')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-detectors-zero-${size.name}.png` })
    })

    test('cut line, shipped state: never reported, the receiver says why, no grid drawn', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('cutline-card')
      await expect(card.getByTestId('cutline-badge')).toContainText('Never reported')
      await expect(card.getByTestId('cutline-note')).toContainText('no cut-line frame from 10.73.56.2 yet')
      await expect(card.getByTestId('cutline-line')).toHaveText('No fresh frame.')
      await expect(card.getByTestId('cutline-grid')).toHaveCount(0)
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-cutline-off-${size.name}.png` })
    })

    test('cut line online: the full 40 x 40 grid and its line fit the page; no ground position yet', async ({
      page,
    }) => {
      const backend = new MockBackend()
      // One hex digit per cell, (confidence level 3 << 2) | class: c cut on the left, d uncut on the right.
      const row = 'c'.repeat(20) + 'd'.repeat(20)
      backend.ai.cutline = {
        ...CUTLINE_NEVER,
        online: true,
        delegate: 'npu',
        age_ms: 140,
        trained: true,
        model_id: 'a1b2c3d4',
        infer_ms: 9,
        grid: [40, 40],
        cells: row.repeat(40),
        shares: { cut: 0.5, uncut: 0.5, not_grass: 0 },
        boundary: {
          uncut_side: 'right',
          top: [0.5, 0],
          bottom: [0.5, 1],
          x_at_frame_bottom: 0.5,
          slope: 0,
          rows_used: 40,
          rows_with_candidates: 40,
          residual_cells: 0,
          side_agreement: 1,
        },
        boundary_detail: 'Line through 40 rows.',
        ground_detail: 'The camera is not calibrated (camera.intrinsics in config/cutline.yaml).',
        accepted: 12,
        detail: '40 x 40 cells on the NPU (trained model), frame 140 ms old.',
      }
      await launchApp(page, backend, '/ai')
      const card = page.getByTestId('cutline-card')
      await expect(card.getByTestId('cutline-badge')).toContainText('Online')
      await expect(card.getByTestId('cutline-grid')).toBeVisible()
      await expect(card.getByTestId('cutline-line')).toContainText("uncut grass on the right; 50 % across at the frame's bottom (40 rows")
      await expect(card.getByTestId('cutline-ground')).toContainText('The camera is not calibrated')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/ai-cutline-online-${size.name}.png` })
    })
  })
}
