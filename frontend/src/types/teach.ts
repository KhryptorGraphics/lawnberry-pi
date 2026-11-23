// Teach-and-repeat: the operator drives, the backend records RTK positions.
// Ground truth: backend/src/api/routers/teach.py and plan/2026-11-22-alignment/08-teach-and-repeat.md.
// Recording only listens; nothing here starts motion, the blade or the engine.

export type TeachKind = 'boundary' | 'exclusion' | 'path'
export type TeachState = 'idle' | 'recording' | 'paused' | 'stopped'
export type TeachPointQuality = 'fixed' | 'float'
/** [lat, lon, quality] */
export type TeachTrackPoint = [number, number, TeachPointQuality]

export type TeachRejectReason = 'no_position' | 'stale' | 'no_fix' | 'rtk_float' | 'accuracy' | 'accuracy_unknown'

export interface TeachFix {
  rtk_status: string | null
  fix_state: string | null
  accuracy_m: number | null
  age_s: number | null
  stale: boolean
  /** ok: points are recorded. float: recorded and flagged. rejected / none: not recorded. */
  quality: 'ok' | 'float' | 'rejected' | 'none'
  detail: string
}

export interface TeachStatus {
  state: TeachState
  recording_id: string | null
  kind: TeachKind | null
  name: string | null
  started_at: string | null
  updated_at: string | null
  points: number
  float_points: number
  distance_m: number
  skipped_close: number
  rejected: { total: number; reasons: Partial<Record<TeachRejectReason, number>> & Record<string, number> }
  last_rejection: { reason: string; detail: string; at: string } | null
  fix: TeachFix
  warning: string | null
  settings: { allow_float: boolean; min_spacing_m: number; max_accuracy_m: number; float_max_accuracy_m: number }
  resumed_after_restart: boolean
  simulated: boolean
  track_from: number
  track: TeachTrackPoint[]
}

export interface TeachSaved {
  type: 'zone' | 'job'
  id: string
  name: string
}

export interface TeachRecordingRow {
  id: string
  kind: TeachKind
  name: string
  state: 'recording' | 'paused' | 'stopped' | 'saved'
  points: number
  float_points: number
  distance_m: number
  started_at: string | null
  stopped_at: string | null
  saved: TeachSaved | null
}

export interface TeachProblem {
  code: string
  message: string
  where: [number, number] | null
  blocking: boolean
}

export interface TeachReview {
  recording_id: string
  kind: TeachKind
  simplify_tolerance_m: number
  raw_points: number
  outliers_removed: number
  points: number
  float_points: number
  /** Simplified; a ring is not repeated at the end. */
  geometry: Array<[number, number]>
  closing_gap_m: number | null
  closing_segment: [[number, number], [number, number]] | null
  area_m2: number | null
  perimeter_m: number | null
  length_m: number | null
  problems: TeachProblem[]
  can_save: boolean
}

export interface TeachStartRequest {
  kind: TeachKind
  name: string
  allow_float: boolean
  /** 0.01 to 1 m; the backend's default is 0.05. */
  max_accuracy_m?: number
}

export const KIND_WORDS: Record<TeachKind, { label: string; hint: string; saved: string }> = {
  boundary: {
    label: 'Boundary',
    hint: 'Drive once around the edge of the area to mow, back to where you started.',
    saved: 'a mowing boundary on the map',
  },
  exclusion: {
    label: 'Exclusion',
    hint: 'Drive once around something the mower must stay out of, inside the boundary.',
    saved: 'an exclusion zone on the map',
  },
  path: {
    label: 'Path',
    hint: 'Drive the route once. It is saved as a planning job that holds the route.',
    saved: 'a planning job',
  },
}

export const REJECT_WORDS: Record<string, string> = {
  no_position: 'no position',
  stale: 'stale position',
  no_fix: 'no RTK fix',
  rtk_float: 'RTK float (not allowed)',
  accuracy: 'accuracy worse than the limit',
  accuracy_unknown: 'accuracy not reported',
  storage: 'could not be written to disk',
}
