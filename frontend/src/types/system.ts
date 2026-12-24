export type SystemStatus = 'active' | 'warning' | 'error' | 'unknown' | 'maintenance'
export type ConnectionStatus = 'connected' | 'disconnected' | 'connecting' | 'error'

// GET /dashboard/status (response_model=MowerStatus, backend/src/api/routers/sensors.py)
export interface Position {
  latitude?: number | null
  longitude?: number | null
  altitude?: number | null
  accuracy?: number | null
  gps_mode?: string | null
}

export interface SafetyStatus {
  emergency_stop_active: boolean
  /** null: nothing measures it (this and the two below). */
  tilt_detected: boolean | null
  obstacle_detected: boolean | null
  blade_safety_ok: boolean | null
  safety_interlocks: string[]
}

export interface MowerStatus {
  position: Position | null
  battery_percentage: number
  power_mode: string
  navigation_state: string
  safety_status: SafetyStatus
  /** Observed blade state; null: the PTO relay has no contact readback. */
  blade_active: boolean | null
  /** The PTO relay's last commanded state, not proof the clutch engaged. */
  blade_commanded: boolean
  last_updated: string
}

// GET /api/v2/status (backend/src/api/status.py). `tilt_detected` and
// `obstacle_detected` are true only while that interlock is ACTIVE, and null
// while nothing measures what it watches. The `safety_interlocks` list also
// carries cleared-pending-acknowledgement entries, so a name in it does not
// mean the interlock is still tripping.
export interface StatusV2 {
  battery_percentage: number
  navigation_state: string
  safety_status: SafetyStatus
  motor_status: string
  last_updated: string
}
