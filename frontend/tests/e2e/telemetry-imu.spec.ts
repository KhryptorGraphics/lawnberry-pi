// /telemetry: the IMU source card against the route's real shapes (mock-imu.ts): the SIM default,
// the Alta's stream, and a stream that stopped. Both shell sizes; F3_SHOTS_DIR writes captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { IMU_ALTA_LOST, IMU_ALTA_REAL } from './utils/mock-imu'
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
  test.describe(`telemetry imu source ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('the SIM backend: simulated, never real, and no age', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/telemetry')
      const card = page.getByTestId('imu-source')
      await expect(card.getByTestId('imu-source-badge')).toContainText('Simulated')
      await expect(card.getByTestId('imu-where')).toHaveText('Simulated: no sensor is being read')
      await expect(card.getByTestId('imu-age')).toHaveCount(0)
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
    })

    test('the Alta stream: real, where it is read, the frame age and the counters', async ({ page }) => {
      const backend = new MockBackend()
      backend.imu.status = { ...IMU_ALTA_REAL }
      await launchApp(page, backend, '/telemetry')
      const card = page.getByTestId('imu-source')
      await expect(card.getByTestId('imu-source-badge')).toContainText('Real')
      await expect(card.getByTestId('imu-where')).toHaveText('Sense HAT on the Alta, over Ethernet')
      await expect(card.getByTestId('imu-age')).toHaveText('40 ms old')
      await expect(card.getByTestId('imu-stream')).toHaveText(
        'from 10.73.56.2: 18342 frames accepted, 2 rejected'
      )
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/telemetry-imu-real-${size.name}.png` })
    })

    test('the stream stopped: no reading, the driver’s reason, the age it reached', async ({ page }) => {
      const backend = new MockBackend()
      backend.imu.status = { ...IMU_ALTA_LOST }
      await launchApp(page, backend, '/telemetry')
      const card = page.getByTestId('imu-source')
      await expect(card.getByTestId('imu-source-badge')).toContainText('No reading')
      await expect(card.getByTestId('imu-age')).toHaveText('12 s old')
      await expect(card.getByTestId('imu-detail')).toHaveText(
        'last sample is 12.40 s old (stale after 0.2 s)'
      )
      await expect(card).not.toContainText('Real')
      expect(backend.unknownRequests).toEqual([])
      await expectShellIntact(page)
      await card.evaluate((el) => el.scrollIntoView({ block: 'start' }))
      if (SHOTS) await page.screenshot({ path: `${SHOTS}/telemetry-imu-lost-${size.name}.png` })
    })
  })
}
