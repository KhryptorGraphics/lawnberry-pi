// GET /api/v2/sensors/imu/status for the Playwright mock (backend/src/api/routers/sensors.py,
// IMUSummary). The default is what the SIM backend answers; a spec sets `status` to the Alta's
// stream (real) or to a stream that stopped (unavailable).
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

/** SIM_MODE=1: the driver's simulated orientation; the age is a constant 0.0, not an age. */
export const IMU_SIMULATED = {
  initialized: true,
  running: true,
  last_read_age_s: 0.0,
  last_reading: { roll: 1.2, pitch: -0.4, yaw: 36.0, source: 'simulated' },
  source: 'simulated',
  detail: 'simulated orientation',
  stream: null,
}

const STREAM = {
  accepted: 18342,
  rejected: 2,
  boot_id: 305419896,
  seq: 18342,
  yaw_epoch: 0,
  peer: '10.73.56.2',
}

/** transport remote-udp, frames arriving: the Sense HAT on the Alta. */
export const IMU_ALTA_REAL = {
  initialized: true,
  running: true,
  last_read_age_s: 0.04,
  last_reading: { roll: 1.2, pitch: -0.4, yaw: null, source: 'real' },
  source: 'real',
  detail: null,
  stream: STREAM,
}

/** The stream stopped: no reading, the driver's own sentence, and the age it reached. */
export const IMU_ALTA_LOST = {
  initialized: true,
  running: true,
  last_read_age_s: 12.4,
  last_reading: null,
  source: 'unavailable',
  detail: 'last sample is 12.40 s old (stale after 0.2 s)',
  stream: STREAM,
}

export class MockImu implements MockFeature {
  public status: Record<string, unknown> = { ...IMU_SIMULATED }

  handle(method: HttpMethod, pathname: string): MockAnswer | null {
    if (method === 'GET' && pathname === '/api/v2/sensors/imu/status') {
      return { status: 200, payload: this.status }
    }
    return null
  }
}
