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
