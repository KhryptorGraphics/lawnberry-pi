// A complete GET /tractor/state body, as backend/src/models/tractor_control.py
// serialises it. Tests override the fields they care about.
import type { TractorState, StarterReply } from '@/types/control'

export function makeTractorState(overrides: Partial<TractorState> = {}): TractorState {
  return {
    left_lever: 0,
    right_lever: 0,
    throttle: 0,
    blade_engaged: false,
    engine: 'off',
    enabled: true,
    emergency_stop_active: false,
    authorized: false,
    interlock_reason: null,
    cranking: false,
    crank_id: 0,
    crank_elapsed_s: 0,
    last_crank_s: null,
    crank_end_reason: null,
    last_updated: new Date(2026, 0, 1, 12, 0, 0).toISOString(),
    engine_running: false,
    moving: false,
    reversing: false,
    ...overrides,
  }
}

export function starterOk(overrides: Partial<StarterReply> = {}): StarterReply {
  return {
    status: 'ok',
    cranking: true,
    crank_id: 1,
    crank_elapsed_s: 0,
    crank_end_reason: null,
    engine: 'starting',
    max_crank_s: 5,
    keepalive_timeout_s: 0.6,
    ...overrides,
  }
}

/**
 * The backend state additions (plan/2026-11-22-alignment/06-backend-state-additions.md):
 * authorised, engine off, tilt sensor not reading, as the document's example shows it.
 */
export function withAdditions(overrides: Partial<TractorState> = {}): TractorState {
  const item = (
    id: string,
    label: string,
    state: 'met' | 'unmet' | 'inactive',
    blocks: string[],
    detail: string
  ) => ({ id, label, state, met: state === 'met', blocks: state === 'inactive' ? [] : blocks, detail })
  return makeTractorState({
    authorized: true,
    engine_state: 'off',
    engine_run_sensor: false,
    engine_kill_output: false,
    min_crank_s: 0.5,
    max_crank_s: 5,
    keepalive_timeout_s: 0.6,
    rest_s: 10,
    rest_remaining_s: 0,
    tilt: {
      source: 'unavailable',
      roll_deg: null,
      pitch_deg: null,
      limit_deg: 30,
      age_s: null,
      tilt_protection_active: false,
      detail: 'tilt sensor not reading — tilt protection inactive',
    },
    tilt_protection_active: false,
    interlocks: [
      item('platform_enabled', 'Platform enabled', 'met', ['levers', 'throttle', 'blade_on', 'starter', 'authorize', 'clear_emergency'], 'enabled in config/tractor.yaml'),
      item('estop_clear', 'E-stop clear', 'met', ['levers', 'throttle', 'blade_on', 'starter'], 'no emergency stop is latched'),
      item('authorized', 'Authorised', 'met', ['blade_on', 'starter'], 'authorised (the levers and throttle are not gated by this)'),
      item('engine_running', 'Engine marked running', 'unmet', ['blade_on'], 'engine must be running to engage blade'),
      item('tilt', 'Tilt within limit', 'inactive', ['clear_emergency'], 'tilt sensor not reading — tilt protection inactive'),
    ],
    ...overrides,
  })
}
