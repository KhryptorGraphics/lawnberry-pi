/**
 * Telemetry types for LawnBerry Pi v2
 * Hardware telemetry data structures for frontend consumption
 */
import type { ObstacleHold, TractorState } from './control'
import type { ControllersStatus } from './controllers'

export interface TelemetryLatencyBadge {
  latency_ms: number
  status: 'healthy' | 'warning' | 'critical'
  target_ms: number
  device: 'pi5' | 'pi4'
}

export interface RTKStatus {
  fix_type: 'no_fix' | 'gps_fix' | 'dgps_fix' | 'rtk_float' | 'rtk_fixed'
  status_message: string
  satellites: number
  hdop: number
  requires_remediation: boolean
  remediation_link?: string
}

/** From the `imu` block of GET /api/v2/dashboard/telemetry. Null means no reading, never 0. */
export interface IMUOrientation {
  roll_deg: number | null
  pitch_deg: number | null
  yaw_deg: number | null
  /** One overall level, 0 (uncalibrated) to 3; the backend reports no per-sensor levels. */
  calibration: number | null
  health_status: string | null
}

/** From the `battery` and `power` blocks of GET /api/v2/dashboard/telemetry. */
export interface PowerMetrics {
  battery: {
    voltage: number | null
    current: number | null
    power: number | null
    /** Read off the pack voltage (battery.percent_source 'voltage_estimate'), not counted. */
    soc_percent: number | null
    /** True: the last INA3221 read failed and these are the last good numbers. */
    stale: boolean | null
  }
  timestamp: string
}

export interface HardwareTelemetryStream {
  timestamp: string
  component_id: string
  value: any
  status: 'healthy' | 'warning' | 'fault'
  latency_ms: number
  gps_data?: {
    latitude: number
    longitude: number
    altitude_m: number
    speed_mps: number
    heading_deg: number
    hdop: number
    satellites: number
    fix_type: string
    rtk_status_message: string | null
  }
  imu_data?: {
    roll_deg: number
    pitch_deg: number
    yaw_deg: number
    quaternion_w: number
    quaternion_x: number
    quaternion_y: number
    quaternion_z: number
    accel_x: number
    accel_y: number
    accel_z: number
    gyro_x: number
    gyro_y: number
    gyro_z: number
    calibration_sys: number
    calibration_gyro: number
    calibration_accel: number
    calibration_mag: number
  }
  power_data?: {
    battery_voltage: number
    battery_current: number
    battery_power: number
    battery_soc_percent: number | null
    battery_health: 'healthy' | 'warning' | 'fault'
  }
  tof_data?: {
    distance_mm: number
    range_status: string
    signal_rate: number
  }
  metadata?: Record<string, any>
  verification_artifact_id?: string | null
}

/** One row of GET /api/v2/telemetry/stream `items`. `metadata` holds placeholders and is not shown. */
export interface TelemetryStreamItem {
  timestamp: string
  component_id: string
  latency_ms: number
  status: string
  metadata?: Record<string, unknown>
}

/** GET /api/v2/telemetry/stream as the backend answers it (checked against the SIM backend). */
export interface TelemetryStreamResponse {
  items: TelemetryStreamItem[]
  latency_summary_ms: { avg: number; min: number; max: number }
  next_since: string | null
}

/**
 * GET /api/v2/dashboard/telemetry: the one REST read that carries sensor values.
 * Only the fields the Telemetry page reads are typed.
 */
export interface TelemetrySnapshot {
  timestamp?: string
  simulated?: boolean
  source?: string
  battery?: {
    percentage?: number | null
    voltage?: number | null
    stale?: boolean | null
    age_s?: number | null
  } | null
  power?: {
    battery_current?: number | null
    battery_power?: number | null
    timestamp?: string
  } | null
  position?: {
    latitude?: number | null
    longitude?: number | null
    satellites?: number | null
    hdop?: number | null
    rtk_status?: string | null
    rtk_fallback_message?: string | null
  } | null
  imu?: {
    roll?: number | null
    pitch?: number | null
    yaw?: number | null
    calibration?: number | null
    orientation_health?: string | null
  } | null
}

export interface TelemetryExportData {
  export_timestamp: string
  filters: {
    component_id: string | null
    start_time: string | null
    end_time: string | null
  }
  statistics: {
    avg_latency_ms: number
    max_latency_ms: number
    min_latency_ms: number
    stream_count: number
  }
  stream_count: number
  streams: HardwareTelemetryStream[]
}

export interface TelemetryPingResponse {
  component_id: string
  sample_count: number
  latency_ms: number
  avg_latency_ms: number
  min_latency_ms: number
  max_latency_ms: number
  p95_latency_ms: number
  meets_target: boolean
  target_ms: number
  device: 'pi5' | 'pi4'
  remediation?: {
    message: string
    doc_link: string
  }
}

export interface DashboardTelemetry {
  timestamp: string
  latency_badge: TelemetryLatencyBadge
  rtk_status: RTKStatus | null
  imu_orientation: IMUOrientation | null
  power_metrics: PowerMetrics
  gps: {
    latitude: number | null
    longitude: number | null
    altitude: number | null
    accuracy: number | null
    satellites: number
    fix_type: string
  }
  motors: {
    drive_left_pwm: number
    drive_right_pwm: number
    blade_pwm: number
    status: 'idle' | 'running' | 'error'
  }
  safety: {
    state: 'safe' | 'warning' | 'emergency'
    messages: string[]
  }
}

// ---------------------------------------------------------------------------
// WebSocket topic payloads (services/websocket.ts onTopic/subscribe), distinct
// from the REST telemetry-stream types above. Ported from the broadcast sites in
// backend/src/services/websocket_hub.py (_broadcast_telemetry_topics /
// _broadcast_additional_topics) and backend/src/safety/safety_monitor.py
// (handle_interlock_event).
// ---------------------------------------------------------------------------

export interface TelemetryPositionData {
  latitude: number | null
  longitude: number | null
  altitude: number | null
  accuracy: number | null
  gps_mode: string | null
  hdop: number | null
  speed: number | null
  rtk_status: string | null
  satellites: number | null
}

export interface TelemetryNavigationMessage {
  position: TelemetryPositionData
  source: string
  speed_mps?: number
  accuracy_m?: number
  hdop?: number
}

export interface TelemetryPowerBattery {
  voltage?: number
  current?: number
  power?: number
  percentage?: number
  charging_state?: 'charging' | 'discharging' | 'idle'
}

export interface TelemetryPowerMessage {
  source: string
  // Raw power-sensor readings; shape depends on the active driver (hardware or simulated).
  power?: Record<string, unknown>
  battery?: TelemetryPowerBattery
  timestamp?: unknown
}

// imu/environmental/motor_status have a fixed shape in _generate_telemetry
// (backend/src/services/websocket_hub.py, both the hardware and simulated branches
// always populate exactly these keys, defaulting to null when a reading is unavailable).
export interface TelemetryImuData {
  roll: number | null
  pitch: number | null
  yaw: number | null
  gyro_z: number | null
  calibration: number | null
  calibration_status: string | null
}

export interface TelemetrySensorsMessage {
  imu: TelemetryImuData
  source: string
}

export interface TelemetryEnvironmentalData {
  temperature_c: number | null
  humidity_percent: number | null
  pressure_hpa: number | null
  altitude_m: number | null
}

export interface TelemetryEnvironmentalMessage {
  environmental: TelemetryEnvironmentalData
  source: string
}

// tof's shape has drifted across sensor-driver versions (see the multi-candidate field
// lookups in DashboardView's coerceTofReading), so it's left untyped rather than
// asserting a schema that isn't actually guaranteed.
export interface TelemetryTofMessage {
  tof: unknown
  source: string
}

export interface TelemetrySystemMessage {
  safety_state: string
  uptime_seconds: number
  source: string
}

export interface TelemetryWeatherMessage {
  temperature_c: number | null
  humidity_percent: number | null
  pressure_hpa: number | null
  altitude_m: number | null
  wind_speed_ms: number | null
  precipitation_mm: number | null
  source: string
}

// jobs.progress comes from the live MissionService (mission_service.build_jobs_progress_payload):
// the running (else paused) mission's name and completion, or an idle payload.
// `current_job` is the mission name; it is not a Planning job id.
export interface JobsProgressMessage {
  current_job: string
  progress_percent: number
  remaining_time_min: number
  status: 'running' | 'paused' | 'idle'
  source: string
  /** The obstacle stop's hold on the run that drives now, of any kind (a return and AI too). */
  obstacle_hold?: ObstacleHold | null
}

export interface SystemSafetyInterlock {
  interlock_id: string
  interlock_type: string
  triggered_at_us: number
  cleared_at_us: number | null
  acknowledged_at_us: number | null
  state: string
  trigger_value: number | null
  description: string
}

export interface SystemSafetyMessage {
  action: 'activate' | 'clear'
  interlock: SystemSafetyInterlock
  timestamp: string
}

// telemetry.tractor — see websocket_hub.py _broadcast_additional_topics(). Unlike
// GET /tractor/state (a bare TractorState), the WS topic wraps it: {tractor, source}.
// `tractor` is null when server-side derivation fails (source: 'unavailable').
export interface TelemetryTractorMessage {
  tractor: TractorState | null
  source: string
}

export interface TelemetryTopicPayloadMap {
  'telemetry.power': TelemetryPowerMessage
  'telemetry.navigation': TelemetryNavigationMessage
  'telemetry.sensors': TelemetrySensorsMessage
  'telemetry.environmental': TelemetryEnvironmentalMessage
  'telemetry.tof': TelemetryTofMessage
  'telemetry.system': TelemetrySystemMessage
  'telemetry.weather': TelemetryWeatherMessage
  'jobs.progress': JobsProgressMessage
  'system.safety': SystemSafetyMessage
  'telemetry.tractor': TelemetryTractorMessage
  // `data` is exactly the body of GET /api/v2/controllers (05-controller-api.md, section 5).
  'telemetry.controllers': ControllersStatus
}
