// The ops inventory for the Playwright mock: GET /api/v2/ops/inventory
// (backend/src/api/routers/ops.py), which the AI page (its model choices) and the ops page
// read. By default it answers what a fresh Pi answers: no HEF deployed, the Thor offline, the
// Alta's model not readable from the Pi, no stereo calibration, nothing recorded or backed up.
// A spec sets `inventory` to another body the backend can send.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

/** ops.py inventory() on a Pi with nothing deployed, measured, recorded or backed up. */
export const OPS_INVENTORY_FRESH = {
  models: [
    {
      host: 'pi5',
      kind: 'hailo-hef',
      path: '/opt/lawnberry/models/detector.hef',
      link: null,
      present: false,
      sha256: null,
      model: null,
      classes: null,
      state: 'missing',
      detail: '/opt/lawnberry/models/detector.hef does not exist: no detector is deployed',
    },
    {
      host: 'thor',
      kind: 'stereo-depth',
      state: 'offline',
      model: null,
      classes: null,
      calibration_id: null,
      age_ms: null,
      depth_valid: false,
      path: null,
    },
    {
      host: 'alta',
      kind: 'npu-tflite',
      state: 'not readable',
      model: null,
      classes: null,
      path: null,
      detail: 'reported by the Alta panel, not readable from the Pi',
    },
  ],
  calibration: {
    path: 'config/stereo_calibration.yaml',
    present: false,
    rms: null,
    baseline_m: null,
    created_at: null,
    mount: {
      height_m: 0.55,
      pitch_down_deg: 12.0,
      yaw_deg: 0.0,
      forward_offset_m: 0.0,
      right_offset_m: 0.0,
    },
    detail:
      'config/stereo_calibration.yaml does not exist: run scripts/stereo_calibrate.py on the Thor',
    guard_enabled: true,
    guard_min_score: 0.0,
  },
  datasets: {
    recordings: 0,
    newest_recording_at: null,
    captures: 0,
    newest_capture_at: null,
    root: '/apps/lawnberry-pi/data',
  },
  backup: {
    path: '/apps/lawnberry-pi/backups',
    newest_at: null,
    count: 0,
    timer: 'lawnberry-backup.timer',
    next_run: null,
    privileged: false,
  },
}

export class MockOps implements MockFeature {
  public inventory: Record<string, unknown> = { ...OPS_INVENTORY_FRESH }

  handle(method: HttpMethod, pathname: string): MockAnswer | null {
    if (method === 'GET' && pathname === '/api/v2/ops/inventory')
      return { status: 200, payload: this.inventory }
    return null
  }
}
