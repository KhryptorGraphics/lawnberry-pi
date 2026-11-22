// Types mirroring real backend response shapes for tractor/autonomy/maintenance
// endpoints. See backend/src/api/rest.py, backend/src/services/tractor_service.py, backend/src/models/tractor_control.py,
// backend/src/services/autonomy_service.py, backend/src/api/routers/maintenance.py.

// Autonomy/navigation surface — autonomy_service.py methods return dict[str, Any], not
// Pydantic models; these mirror the concrete shape each one actually returns.
export interface AutonomyStartResult {
  status: 'started'
  mode: 'autonomous'
  mission_id: string
  waypoint_count: number
}
// Zero-turn mower platform: twin-lever hydrostatic drive (two servos
// actuate the mower's existing drive levers), engine stays stock.
export type EngineState = 'off' | 'starting' | 'running'

// GET /tractor/state — Pydantic model, serialized 1:1 via model_dump(mode="json").
// engine_running/moving/reversing are @computed_field properties (derived
// server-side, not independently settable); enabled reflects
// TractorControlService.enabled (fixed at backend process start from
// config/tractor.yaml, not live-repolled). left_lever/right_lever: -1 (full
// reverse) .. 0 (neutral/stopped) .. +1 (full forward), one per drive wheel.
// reversing is true only when BOTH levers are negative — a single lever
// negative is a routine pivot turn, not reverse.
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
  last_updated: string
  engine_running: boolean
  moving: boolean
  reversing: boolean
}

// POST /tractor/{left-lever,right-lever,throttle,blade,starter,stop-engine,
// emergency-stop,clear-emergency} — all follow tractor_service.py's _reject/_ok pattern
export type TractorActuatorResponse =
  | { status: 'rejected'; reason: string }
  | ({ status: 'ok' } & Record<string, unknown>)

// POST /tractor/authorize, /tractor/revoke — ad-hoc literals, not from the service layer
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
