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
  /** What the coverage plan mows and leaves; null for a taught path. */
  detail?: string | null
}
export interface AutonomyRejected {
  status: 'rejected'
  mode: string
  mission_id: string | null
  detail: string
}
/** pause / resume / stop / start / return, as autonomy_service answers them. */
export interface AutonomyResult {
  status: string
  mode?: string
  mission_id?: string | null
  detail?: string | null
  waypoint_count?: number
}

/** The running or last return to Home: `return_home` in GET /navigation/status. */
export interface ReturnHomeRun {
  state: 'none' | 'returning' | 'arrived' | 'stopped'
  detail: string | null
  leg: number
  legs: number
  ended_at: string | null
}

/**
 * A run that drives by itself standing still because of the obstacle stop, as the mission, the
 * navigation and the AI status and `jobs.progress` carry it (`obstacle_hold`, ObstacleHold in
 * backend/src/models/mission.py). The run's state does not change and it drives on by itself.
 */
export interface ObstacleHold {
  run: 'mission' | 'return_home' | 'ai' | 'thor_plan'
  cause: 'obstacle' | 'sensor' | 'clearing'
  /** The backend's sentence for the operator. */
  detail: string
  distance_m: number | null
  sensors: string[]
  /** When this hold began (ISO 8601). */
  since: string
  /** What the dashboard calls the GPU machine, for run `thor_plan`. */
  gpu_host_name?: string
}

/** GET /navigation/status. `mode` is `return_home` while the mower drives to Home. */
export interface NavigationStatus {
  mode: string
  active: boolean
  mission_id: string | null
  mission_status: string | null
  completion_percentage: number
  return_home?: ReturnHomeRun
  obstacle_hold?: ObstacleHold | null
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
  // Added by the backend (06-backend-state-additions.md section 2).
  | 'too_short'
  | 'revoked'
  | 'shutdown'

// GET /tractor/state: a Pydantic model serialised 1:1 via model_dump(mode="json").
// engine_running / moving / reversing are computed fields (derived server-side).
// `enabled` is fixed at backend start from config/tractor.yaml. left_lever /
// right_lever run -1 (full reverse) .. 0 (neutral) .. +1 (full forward).
// Reverse is BOTH levers negative; one lever negative is a pivot turn.
// There is NO engine-run sensor: `engine === 'running'` is assumed from the
// operator releasing the starter, it is never measured.
// last_updated is bumped only by an accepted/rejected actuator call, a crank
// end and an E-stop; authorize/revoke and crank_elapsed_s change without it.
/** The engine mark without the claim (06-backend-state-additions.md section 1). */
export type EngineMark = 'off' | 'cranking' | 'assumed_running'

/** One gate the backend enforces. `inactive` gates nothing: not working, or off in config. */
export interface TractorInterlockItem {
  id: string
  label: string
  state: 'met' | 'unmet' | 'inactive'
  met: boolean
  /** Commands refused while unmet: levers, throttle, blade_on, starter, authorize, clear_emergency. */
  blocks: string[]
  detail: string
}

/** Roll and pitch as the tilt cutoff sees them. Values are null, never 0.0, when there is no reading. */
export interface TiltStatus {
  source: 'real' | 'simulated' | 'unavailable'
  roll_deg: number | null
  pitch_deg: number | null
  limit_deg: number | null
  age_s: number | null
  tilt_protection_active: boolean
  detail: string | null
}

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
  /** Why the mower switched off a hand-engaged blade by itself (the operator's commands stopped). */
  blade_dropped_reason?: string | null
  cranking: boolean
  crank_id: number
  crank_elapsed_s: number
  last_crank_s: number | null
  crank_end_reason: CrankEndReason | null
  last_updated: string
  engine_running: boolean
  moving: boolean
  reversing: boolean
  // Backend state additions (plan/2026-11-22-alignment/06-backend-state-additions.md).
  // Optional: an older backend does not send them, and every consumer has a
  // fallback (client-derived interlocks, the safety chain's own roll and pitch).
  interlocks?: TractorInterlockItem[]
  tilt?: TiltStatus
  tilt_protection_active?: boolean
  engine_state?: EngineMark
  /** True: the mark is inferred from the INA3221 charging voltage, never commanded. */
  engine_run_sensor?: boolean
  /** True when an engine-kill relay is fitted (energise-to-run; R23/R14). */
  engine_kill_output?: boolean
  /** Why the engine mark is what it is ("not calibrated", the voltage, ...). */
  engine_detail?: string | null
  /** Charging voltage of the last reading (V). */
  engine_voltage_v?: number | null
  /** GET /tractor/state only: a stop could not confirm every output (the `stop_confirmed` interlock). */
  stop_unconfirmed?: boolean
  /** The outputs that are not confirmed safe, e.g. ["left_lever"]. */
  stop_unconfirmed_for?: string[]
  /** Operator attestation (R17): one is in force. Absent on an older backend. */
  attested?: boolean
  /** Seconds left on one nothing has used yet; null once a use holds it, or with none. */
  attestation_expires_in_s?: number | null
  /** The clear distance N it attests, in metres; null with none. */
  attestation_distance_m?: number | null
  /** What holds it: blade, mission, ai, caller_leg; null while nothing has used it. */
  attestation_in_use_by?: string | null
}

// GET /tractor/attest (owner ruling R17): the sentence the operator confirms, null while the
// clear distance N is not set (`cannot_attest` then says so), and the attestation in force.
export interface AttestationInfo {
  sentence: string | null
  wording_version: number
  required_distance_m: number | null
  valid_for_s: number
  /** Why no attestation can be given now (distance not set, E-stop, disabled); null when one can. */
  cannot_attest: string | null
  armed: boolean
  attested: boolean
  attestation_expires_in_s: number | null
  attestation_distance_m: number | null
  attestation_in_use_by: string | null
  detail: string
}

// POST /tractor/attest answered 200. A refusal is HTTP 409 (503 while disabled) with `detail`.
export interface AttestationAccepted {
  status: 'attested'
  attestation_id: number
  distance_m: number
  wording_version: number
  expires_in_s: number
  detail: string
}

// POST /tractor/{left-lever,right-lever,throttle,blade,stop-engine,emergency-stop,
// clear-emergency}: tractor_service.py's _reject/_ok pattern. A rejection is HTTP 200.
export type TractorActuatorResponse =
  | { status: 'rejected'; reason: string }
  | ({ status: 'ok' } & Record<string, unknown>)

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
