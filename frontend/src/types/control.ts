// Types mirroring real backend response shapes for the tractor, autonomy and
// maintenance endpoints. Sources of truth (read them, do not guess):
// backend/src/api/routers/tractor.py, backend/src/services/tractor_service.py,
// backend/src/models/tractor_control.py, backend/src/services/autonomy_service.py,
// backend/src/api/routers/maintenance.py.

// Autonomy/navigation surface: autonomy_service.py methods return dict[str, Any], not
// Pydantic models. `start` answers HTTP 200 with status 'rejected' (and a `detail`)
// when the run is refused (E-stop latched); it never answers an error status.
export interface AutonomyStartResult {
  status: 'started'
  mode: 'autonomous'
  mission_id: string
  waypoint_count: number
}
export interface AutonomyRejected {
  status: 'rejected'
  mode: string
  mission_id: string | null
  detail: string
}
/** pause / resume / stop / start, as autonomy_service answers them. */
export interface AutonomyResult {
  status: string
  mode?: string
  mission_id?: string | null
  detail?: string | null
  waypoint_count?: number
}

// Zero-turn mower: twin-lever hydrostatic drive (two servos push the mower's
// existing drive levers), the engine stays stock.
export type EngineState = 'off' | 'starting' | 'running'

/** Why the starter relay last dropped (TractorState.crank_end_reason). */
export type CrankEndReason =
  | 'released'
  | 'keepalive_timeout'
  | 'max_time'
  | 'emergency_stop'
  | 'interlock'
  | 'stop_engine'

// GET /tractor/state: a Pydantic model serialised 1:1 via model_dump(mode="json").
// engine_running / moving / reversing are computed fields (derived server-side).
// `enabled` is fixed at backend start from config/tractor.yaml. left_lever /
// right_lever run -1 (full reverse) .. 0 (neutral) .. +1 (full forward).
// Reverse is BOTH levers negative; one lever negative is a pivot turn.
// There is NO engine-run sensor: `engine === 'running'` is assumed from the
// operator releasing the starter, it is never measured.
// last_updated is bumped only by an accepted/rejected actuator call, a crank
// end and an E-stop; authorize/revoke and crank_elapsed_s change without it.
export interface TractorState {
  left_lever: number
  right_lever: number
  throttle: number
  blade_engaged: boolean
  engine: EngineState
  enabled: boolean
  emergency_stop_active: boolean
  authorized: boolean
  interlock_reason: string | null
  cranking: boolean
  crank_id: number
  crank_elapsed_s: number
  last_crank_s: number | null
  crank_end_reason: CrankEndReason | null
  last_updated: string
  engine_running: boolean
  moving: boolean
  reversing: boolean
}

// POST /tractor/{left-lever,right-lever,throttle,blade,stop-engine,emergency-stop,
// clear-emergency}: tractor_service.py's _reject/_ok pattern. A rejection is HTTP 200.
export type TractorActuatorResponse =
  | { status: 'rejected'; reason: string }
  | ({ status: 'ok' } & Record<string, unknown>)

// POST /tractor/starter/{start,keepalive,stop}. HTTP 200 for every answer except
// 503 (platform disabled) and 401 (operator auth). `start` refused by an interlock
// answers only {status:'rejected', reason}; keepalive's 'not cranking' carries the rest.
export interface StarterReply {
  status: 'ok' | 'rejected'
  reason?: string
  cranking?: boolean
  crank_id?: number
  crank_elapsed_s?: number
  crank_end_reason?: CrankEndReason | null
  engine?: EngineState
  max_crank_s?: number
  keepalive_timeout_s?: number
}

// POST /tractor/authorize, /tractor/revoke: ad-hoc literals, not from the service layer
export interface TractorAuthResult {
  status: 'authorized' | 'revoked'
}

// IMU calibration (maintenance)
export interface IMUCalibrationResult {
  status: string
  calibration_status?: string
  calibration_score: number
  steps: Record<string, unknown>[]
  timestamp: string
  started_at?: string
  notes?: string
}
export interface IMUCalibrationStatus {
  in_progress: boolean
  last_result?: IMUCalibrationResult
  supported?: boolean
}
