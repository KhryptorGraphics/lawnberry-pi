// Contract-valid payloads, taken from the document's own examples (05-controller-api.md)
// and varied only through small, explicit patches.
import type { ControllersStatus, PowerChannels } from '@/types/controllers'
import { jsonBlocks, readContractDoc } from './contractDoc'

type Situation = 'sim-ok' | 'unconfigured' | 'peer-lost'

let cached: { doc: string } | null = null
const doc = () => (cached ??= { doc: readContractDoc() }).doc

const HEADINGS: Record<Situation, string> = {
  'sim-ok': '### 4.1',
  unconfigured: '### 4.2',
  'peer-lost': '### 4.3',
}

/** A fresh copy of one of the document's three GET /controllers examples. */
export function controllersExample(situation: Situation): ControllersStatus {
  return structuredClone(jsonBlocks(doc(), HEADINGS[situation])[0]) as ControllersStatus
}

/** The document's two power examples: [simulation, sensor manager not started]. */
export function powerExamples(): [PowerChannels, PowerChannels] {
  const [a, b] = jsonBlocks(doc(), '## 6.') as PowerChannels[]
  return [structuredClone(a), structuredClone(b)]
}

type Patch = { [key: string]: unknown }

/** Deep merge for fixtures: objects merge, everything else (arrays included) replaces. */
export function patched<T>(base: T, patch: Patch): T {
  const out: Record<string, unknown> = { ...(base as Record<string, unknown>) }
  for (const [key, value] of Object.entries(patch)) {
    const current = out[key]
    out[key] =
      value !== null && typeof value === 'object' && !Array.isArray(value) && current && typeof current === 'object'
        ? patched(current, value as Patch)
        : value
  }
  return out as T
}

/** Peer back and well, latch still held: the documented fault_latched-while-ok state. */
export function latchedPeerBack(): ControllersStatus {
  return patched(controllersExample('peer-lost'), {
    peer: { status: 'ok', last_seen_age_ms: 0, missed_heartbeats: 0, detail: null },
  })
}

/** Healthy real-hardware link (the 4.3 configuration with a running peer and no latch). */
export function realOk(): ControllersStatus {
  return patched(controllersExample('peer-lost'), {
    peer: { status: 'ok', last_seen_age_ms: 0, missed_heartbeats: 0, detail: null },
    failover: {
      state: 'peer_validated',
      reason: null,
      rearm_required: false,
      detail: 'Two-way heartbeat established with the peer.',
    },
  })
}
