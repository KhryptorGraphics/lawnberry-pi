import { ref, shallowRef } from 'vue'
import apiClient from '@/services/api'
import { failureMessage } from '@/utils/apiError'

// The coverage-plan preview (backend/src/api/routers/coverage.py), read-only:
// GET /api/v2/coverage/patterns and POST /api/v2/coverage/preview. The preview is
// computed from the map SAVED on the mower; it never creates a mission or saves anything.

export interface CoverageParameter {
  name: string
  min: number
  max: number
  default: number
  unit: string
  description: string
}

export interface CoveragePattern {
  id: string
  name: string
  available: boolean
  reason?: string
  used_by_missions: boolean
  /** The real backend sends this; a pattern can be available and still not previewable. */
  previewable?: boolean
  parameters: CoverageParameter[]
}

export interface CoveragePatterns {
  patterns: CoveragePattern[]
  unsupported_parameters: Array<{ name: string; reason: string }>
  note: string
}

export interface CoveragePlan {
  zone_ids: string[]
  pattern: string
  parameters: {
    spacing_m: number
    spacing_source: string
    overlap: number | null
    swath_m: number
    angle_deg: number
    ground_speed_ms: number
    max_rows?: number
  }
  path: Array<[number, number]>
  truncated?: boolean
  path_points_total?: number
  rows: number
  length_m: number
  travel_length_m?: number
  area_m2: number
  /** The zones less the exclusions and the fence margin: what the 97 % of R27 are counted on. */
  mowable_m2: number
  cut_m2: number
  share_percent: number
  /** Zones, or parts of them, that the mower has no way to. */
  left_out: string[]
  /** What the mow leaves and why, in sentences for the operator. */
  summary: string
  estimated_time_s: number
  ground_speed_ms: number
  matches_mission_path: boolean
  notes: string[]
}

export type CoverageErrorCode =
  | 'no_boundary'
  | 'zone_not_found'
  | 'zone_too_small'
  | 'legacy_map_sections'
  | 'unreadable_map'
  | 'unknown_pattern'
  | 'parameter_out_of_range'
  | 'no_path'

export interface CoverageError {
  code: CoverageErrorCode | string
  field: string | null
  message: string
}

export interface PreviewRequest {
  zone_id: string | null
  pattern: string
  spacing_m: number | null
  overlap: number | null
  angle_deg: number | null
  ground_speed_ms: number | null
}

/**
 * Shown on the Patterns card while the backend lists no pattern recorded from a manual drive.
 * The owner's first job is driven by hand with RTK and is meant to become the pattern for later
 * jobs; delete this (and isRecordedPattern) once the backend can replay a recorded drive.
 */
export const RECORDED_PATH_UNAVAILABLE =
  'A pattern recorded from a manual drive is not available yet: the backend cannot replay a recorded drive.'

// ponytail: name heuristic, the registry has no "kind" field; match on its real id when it lands.
export const isRecordedPattern = (p: CoveragePattern) =>
  /record|replay|teach/i.test(`${p.id} ${p.name}`)

/** POST accepts the pattern only when it is available and previewable. */
export const canPreview = (p: CoveragePattern) => p.available && p.previewable !== false

/** What the operator does about each refusal, after the backend's own sentence. `no_path` needs
 * none: the planner's sentence says what to change. */
export const RECOVERY: Record<string, string> = {
  no_boundary: 'Draw and save a boundary first.',
  zone_not_found: 'Save the map, or choose Whole yard.',
  zone_too_small: 'Draw a larger zone, or use a smaller spacing.',
  legacy_map_sections:
    'The saved map is in the old format: edit the boundary in this editor and save it again.',
  unreadable_map: 'Save the map again from this editor.',
  unknown_pattern: 'Choose a pattern the preview supports.',
}

type Units = 'metric' | 'imperial'

// Same rounding as PlanningView's formatArea: whole numbers from 100 up, one decimal below.
function number(value: number): string {
  const digits = Math.abs(value) >= 100 ? 0 : 1
  return new Intl.NumberFormat(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value)
}

export const formatLength = (m: number, units: Units) =>
  units === 'imperial' ? `${number(m * 3.280839895)} ft` : `${number(m)} m`

export const formatArea = (m2: number, units: Units) =>
  units === 'imperial' ? `${number(m2 * 10.7639104167)} ft²` : `${number(m2)} m²`

/** Hours and minutes; under a minute is said, not rounded to 0. */
export function formatDuration(seconds: number): string {
  if (seconds < 60) return 'under 1 min'
  const minutes = Math.round(seconds / 60)
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return h ? `${h} h ${m} min` : `${m} min`
}

export async function fetchPatterns(): Promise<CoveragePatterns> {
  const body = (await apiClient.get<CoveragePatterns>('/api/v2/coverage/patterns')).data
  if (!body || !Array.isArray(body.patterns)) throw new Error('not a pattern list')
  return {
    patterns: body.patterns,
    unsupported_parameters: Array.isArray(body.unsupported_parameters)
      ? body.unsupported_parameters
      : [],
    note: typeof body.note === 'string' ? body.note : '',
  }
}

function previewErrors(e: unknown): CoverageError[] {
  const data = (e as { response?: { status?: number; data?: { errors?: unknown } } })?.response
  if (data?.status === 422 && Array.isArray(data.data?.errors) && data.data.errors.length) {
    return (data.data.errors as CoverageError[]).map((x) => ({
      code: String(x.code),
      field: x.field ?? null,
      message: String(x.message),
    }))
  }
  return [
    { code: 'request_failed', field: null, message: failureMessage(e, 'Preview not computed') },
  ]
}

/**
 * One preview at a time. A request made while one is in flight waits and replaces any
 * other waiting one; the answer to a request that is no longer the latest is dropped,
 * and so is any answer that lands after clear().
 */
export function useCoveragePreview() {
  const plan = shallowRef<CoveragePlan | null>(null)
  const statement = ref('')
  const errors = ref<CoverageError[]>([])
  const pending = ref(false)
  let generation = 0
  let queued: PreviewRequest | null = null

  async function send(body: PreviewRequest, gen: number): Promise<void> {
    pending.value = true
    let answer: { plan: CoveragePlan; statement: string } | null = null
    let failed: CoverageError[] = []
    try {
      answer = (await apiClient.post('/api/v2/coverage/preview', body)).data
      if (!answer || !answer.plan || !Array.isArray(answer.plan.path))
        throw new Error('not a preview')
    } catch (e) {
      failed = previewErrors(e)
    }
    if (queued) {
      const next = queued
      queued = null
      return send(next, generation)
    }
    pending.value = false
    if (gen !== generation) return
    if (answer && !failed.length) {
      plan.value = answer.plan
      statement.value = answer.statement
      errors.value = []
    } else {
      // The old path no longer matches the inputs.
      plan.value = null
      errors.value = failed
    }
  }

  function request(body: PreviewRequest): Promise<void> {
    generation += 1
    if (pending.value) {
      queued = body
      return Promise.resolve()
    }
    return send(body, generation)
  }

  function clear() {
    generation += 1
    queued = null
    plan.value = null
    statement.value = ''
    errors.value = []
  }

  return { plan, statement, errors, pending, request, clear }
}
