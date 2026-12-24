// The AI page's read-only status routes for the Playwright mock: GET /api/v2/thor/link and
// GET /api/v2/thor/uploads (backend/src/api/routers/thor.py), GET /api/v2/ai/detectors and
// GET /api/v2/ai/cutline (backend/src/api/routers/ai_control.py). By default they answer what the
// shipped backend answers: the link off in config/thor_link.yaml, training uploads off, both
// detectors and the cut line not reporting. A spec sets a field below to another body the
// backend can send.
import type { HttpMethod } from './mock-backend'
import type { MockAnswer, MockFeature } from './mock-feature'

/** thor.py, link off and not running: the settings are read for the geofence and detections. */
export const THOR_LINK_OFF = {
  running: false,
  enabled: false,
  error: null,
  fresh: false,
  plan_age_s: null,
  geofence: { equal: null, reason: 'the link has no geofence' },
  detections: {
    reason:
      'camera geometry not measured (hfov_deg, vfov_deg, height_m, pitch_down_deg null in config/thor_link.yaml)',
  },
}

/** thor.py with the link running (ThorLinkRuntime.status() merged in). */
export const THOR_LINK_RUNNING = {
  running: true,
  enabled: true,
  error: null,
  fresh: true,
  plan_age_s: 0.3,
  geofence: { equal: true, reason: null },
  session_id: 3,
  safe_hold: false,
  hold_reason: null,
  hold_fault: false,
  hold_error: null,
  rejected: 0,
  rejects: {},
  verifications: 412,
  bytes_sent: 48_120,
  bytes_received: 96_300,
  uplink_errors: 0,
  builder_errors: 0,
  uplinks_degraded: 0,
  detections_dropped: 0,
  follower: {
    state: 'following',
    reason: null,
    refusal: null,
    plan_id: 9,
    index: 2,
    reached: 1,
    driving: true,
    errors: 0,
    stand_downs: {},
  },
  detections: { reason: null },
}

export const THOR_UPLOADS_OFF = {
  enabled: false,
  running: false,
  server: 'http://thor.local:8000',
  tasks: [] as unknown[],
}

// services/hailo_detections.py and peer_detector_service.py: the shipped state before the camera
// service has analysed a frame and before the Alta has sent a set.
export const HAILO_UNLOADED = {
  id: 'hailo',
  online: false,
  state: 'unloaded',
  model: null,
  hardware_available: false,
  error: null,
  detector: { state: 'down', age_s: null as number | null },
  frame: null,
  detections: [] as unknown[],
  detections_error: 'No analysed frame yet',
}
export const ALTA_NEVER = {
  id: 'alta_npu',
  online: false,
  delegate: null,
  age_ms: null,
  model_id: null,
  class_list: null,
  detections: [] as unknown[],
  accepted: 0,
  rejected: 0,
  boot_id: null,
  infer_ms: null,
  last_rejection: null,
  detail: 'Listening on 10.73.56.1:47802; no detection set from 10.73.56.2 yet.',
}

/** cutline_service.py on the Pi: listening on the link, no cut-line frame from the Alta yet. */
export const CUTLINE_NEVER = {
  id: 'alta_cutline',
  online: false,
  advisory: true,
  delegate: null,
  age_ms: null,
  trained: null,
  model_id: null,
  boot_id: null,
  infer_ms: null,
  grid: null,
  cells: '',
  shares: null,
  boundary: null,
  boundary_detail: 'No fresh frame.',
  ground: null,
  ground_detail: 'No fresh frame.',
  accepted: 0,
  rejected: 0,
  last_rejection: null,
  detail: 'Listening on 10.73.56.1:47803; no cut-line frame from 10.73.56.2 yet.',
}

export class MockAi implements MockFeature {
  public thorLink: Record<string, unknown> = { ...THOR_LINK_OFF }
  public thorUploads: Record<string, unknown> = { ...THOR_UPLOADS_OFF }
  public detectors: unknown[] = [{ ...HAILO_UNLOADED }, { ...ALTA_NEVER }]
  public cutline: Record<string, unknown> = { ...CUTLINE_NEVER }

  handle(method: HttpMethod, pathname: string): MockAnswer | null {
    if (method !== 'GET') return null
    if (pathname === '/api/v2/ai/detectors') return { status: 200, payload: { detectors: this.detectors } }
    if (pathname === '/api/v2/ai/cutline') return { status: 200, payload: this.cutline }
    if (pathname === '/api/v2/thor/link') return { status: 200, payload: this.thorLink }
    if (pathname === '/api/v2/thor/uploads') return { status: 200, payload: this.thorUploads }
    return null
  }
}
