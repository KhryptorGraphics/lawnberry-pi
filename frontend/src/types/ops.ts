// The ops inventory (GET /api/v2/ops/inventory): what is deployed, measured, captured and
// backed up. Every field is optional in practice - the backend reports null for what it could
// not read rather than inventing a value, so the page has to render "not reported" honestly.

/** One host's model, as the Pi can see it. */
export interface OpsModel {
  host: string
  kind?: string | null
  /** 'deployed' | 'missing' | 'no sidecar' | 'online' | 'offline' | 'not readable' | 'unknown' */
  state: string
  model: string | null
  classes: number | null
  path: string | null
  link?: string | null
  sha256?: string | null
  present?: boolean
  detail?: string | null
  calibration_id?: string | null
  age_ms?: number | null
  depth_valid?: boolean | null
}

export interface OpsCalibration {
  path: string
  present: boolean
  rms: number | null
  baseline_m: number | null
  created_at: string | null
  mount: Record<string, number> | null
  detail: string | null
  /** Why config/stereo.local.yaml is not used; null or absent when it is. */
  local_problem?: string | null
  guard_enabled?: boolean
  guard_min_score?: number
}

export interface OpsDatasets {
  recordings: number
  newest_recording_at: string | null
  captures: number
  newest_capture_at: string | null
  root: string
}

export interface OpsBackup {
  path: string
  newest_at: string | null
  count: number
  timer: string
  next_run: string | null
  /** True only when the deployment set OPS_ALLOW_PRIVILEGED=1. */
  privileged: boolean
}

export interface OpsInventory {
  /** What the dashboard calls the GPU machine (GPU_HOST_NAME). */
  gpu_host_name?: string
  models: OpsModel[]
  calibration: OpsCalibration
  datasets: OpsDatasets
  backup: OpsBackup
}

export interface OpsCalibrationCheck {
  calibration: OpsCalibration
  detections_active: boolean
  ready: boolean
  problems: string[]
}

export interface OpsBackupRun {
  ok: boolean
  exit: number
  last_line: string | null
}

/** One recorded session, as GET /api/v2/recording/sessions reports it. */
export interface RecordingSession {
  session_id?: string
  name?: string
  start_time?: string
  end_time?: string | null
  frame_count?: number
  /** What was not there, one sentence each; empty when every source gave its values. */
  missing?: string[]
  /** Why it ended without anybody stopping it. */
  ended_because?: string | null
}

export interface RecordingSessions {
  sessions: RecordingSession[]
  total_count?: number
}

/** The answer to POST /api/v2/ai/model. */
export interface LoadModelResult {
  success: boolean
  model_name?: string | null
  model_version?: string | null
  message?: string | null
}
