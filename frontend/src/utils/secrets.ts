// Stored secrets as the settings routes answer them (backend/src/core/log_redaction.py):
// a secret is never returned, only {"configured": bool, "hint": "…last4" | null}. A write that
// omits the key keeps the stored value; a new string replaces it; {"clear": true} removes it.

export interface StoredSecret {
  /** Key path inside the settings group, e.g. ["tunnel", "cloudflare_token"]. */
  path: string[]
  configured: boolean
  /** Last 4 characters, without the backend's "…" prefix; null when the backend gives none. */
  last4: string | null
}

export type SecretWrite = string | { clear: true }

// The backend's own rule for which key names hold a secret (log_redaction._SECRET_NAME).
const SECRET_NAME =
  /password|passwd|passphrase|secret|token|api[_-]?key|private[_-]?key|auth[_-]?key|credential|psk/i

const isObj = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v)

export const isSecretName = (name: string) => SECRET_NAME.test(name)

/**
 * Every secret in a settings answer, at any depth. A raw string under a secret-like name (an
 * older backend) is reported as configured with no hint: its value is never carried further.
 */
export function findSecrets(data: unknown, path: string[] = []): StoredSecret[] {
  if (!isObj(data)) return []
  const out: StoredSecret[] = []
  for (const [key, value] of Object.entries(data)) {
    const here = [...path, key]
    if (isSecretName(key)) {
      if (isObj(value) && typeof value.configured === 'boolean') {
        const hint = typeof value.hint === 'string' ? value.hint.replace(/^…/, '').slice(-4) : null
        out.push({ path: here, configured: value.configured, last4: hint || null })
      } else {
        out.push({
          path: here,
          configured: value !== null && value !== undefined && value !== '',
          last4: null,
        })
      }
    } else {
      out.push(...findSecrets(value, here))
    }
  }
  return out
}

export const secretId = (path: string[]) => path.join('.')

/** `payload` plus the secrets the operator replaced or removed; every other secret is omitted. */
export function withSecretWrites(
  payload: Record<string, unknown>,
  writes: Record<string, SecretWrite>
): Record<string, unknown> {
  const out: Record<string, unknown> = structuredClone(payload)
  for (const [id, write] of Object.entries(writes)) {
    if (typeof write === 'string' && !write.trim()) continue // empty means "keep", so send nothing
    const parts = id.split('.')
    let node = out
    for (const part of parts.slice(0, -1)) {
      if (!isObj(node[part])) node[part] = {}
      node = node[part] as Record<string, unknown>
    }
    node[parts[parts.length - 1]] = write
  }
  return out
}
