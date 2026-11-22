// Ground truth: backend/src/api/routers/settings.py (GET /api/v2/settings/schema and the
// 422 answer every settings PUT gives: {detail, errors: [{field, message}]}).
import { describeApiFailure, failureMessage } from '@/utils/apiError'

export type Applies = 'immediately' | 'on_restart' | 'stored_only'

export interface SchemaChoice {
  value: string
  deprecated?: boolean
  note?: string
}

export interface SchemaField {
  key: string
  type: string
  applies: string
  applies_detail: string
  choices?: Array<string | SchemaChoice>
  min?: number
  max?: number
  unit?: string
  default?: unknown
}

export interface SettingsSchema {
  groups: Record<string, { endpoint?: string; fields: SchemaField[] }>
  note?: string
}

export type SchemaState = 'loading' | 'failed' | 'ready'

export const APPLIES_TEXT: Record<Applies, string> = {
  immediately: 'Applies immediately',
  on_restart: 'Applies after a backend restart',
  stored_only: 'Stored only: nothing reads it yet',
}

/** What the schema says about one key, or null when it does not list it. */
export function schemaField(
  schema: SettingsSchema | null,
  group: string,
  key: string
): SchemaField | null {
  return schema?.groups?.[group]?.fields?.find((f) => f.key === key) ?? null
}

export interface FieldErrors {
  /** Shown once under the save button: anything not tied to a field on screen. */
  general: string | null
  /** The backend's own sentence, keyed by its `field`. */
  byField: Record<string, string>
}

export const NO_ERRORS: FieldErrors = Object.freeze({ general: null, byField: {} }) as FieldErrors

/**
 * Split a failed save into messages beside the fields the page shows and one general line.
 * A 422 with `errors` is placed field by field; anything else is one sentence.
 */
export function rejection(error: unknown, what: string, shown: readonly string[]): FieldErrors {
  const f = describeApiFailure(error)
  const errors = (error as { response?: { data?: { errors?: unknown } } })?.response?.data?.errors
  if (f.status !== 422 || !Array.isArray(errors) || !errors.length) {
    return { general: failureMessage(error, what), byField: {} }
  }
  const byField: Record<string, string> = {}
  const rest: string[] = []
  for (const e of errors) {
    const field = typeof e?.field === 'string' ? e.field : ''
    const message = typeof e?.message === 'string' ? e.message : 'refused'
    if (shown.includes(field) && !byField[field]) byField[field] = message
    else rest.push(message)
  }
  const general = rest.length
    ? `${what}: ${rest.join(' ')}`
    : `${what}: the backend refused the value${Object.keys(byField).length > 1 ? 's' : ''} marked above.`
  return { general, byField }
}
