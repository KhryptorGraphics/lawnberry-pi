/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// The controllers store: REST for first paint, then `telemetry.controllers`;
// stale when the topic goes quiet for more than 3 s; unreadable payloads never
// look like a live status; re-arm applies the 200 body and surfaces a refusal
// in the backend's own words. Fixtures are the document's own examples.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { useControllersStore } from '@/stores/controllers'
import { CONTROLLERS_STALE_MS } from '@/utils/controllerView'
import * as api from '@/services/api'
import { controllersExample, latchedPeerBack, patched, realOk } from './helpers/controllersFixtures'

function wsEntry() {
  const instances = (globalThis as any).__wsMockInstances as Array<{ type: string; instance: any; topicCallbacks: any }>
  for (let i = instances.length - 1; i >= 0; i -= 1) if (instances[i].type === 'telemetry') return instances[i]
  throw new Error('WebSocket mock was not initialised')
}

function createStoreWithWs() {
  const store = useControllersStore()
  const entry = wsEntry()
  entry.instance.subscribe.mockClear()
  entry.topicCallbacks.clear()
  store.initWebSocket()
  return { store, entry }
}

function emit(entry: ReturnType<typeof wsEntry>, data: unknown) {
  const callbacks = entry.topicCallbacks.get('telemetry.controllers') as Array<{ callback: (d: unknown) => void }> | undefined
  callbacks?.forEach((e) => e.callback(data))
}

const axiosError = (status: number | null, detail?: string) =>
  status === null ? new Error('Network Error') : { response: { status, data: detail ? { detail } : {}, headers: {} } }

describe('controllers store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-11-22T12:00:00Z'))
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  afterEach(() => {
    vi.useRealTimers()
    ;((globalThis as any).__wsMockInstances as Array<unknown>).length = 0
  })

  describe('payloads of the three documented situations', () => {
    it.each([
      ['sim-ok', { id: 'ok', tone: 'sim', simulated: true }],
      ['unconfigured', { id: 'not-configured', tone: 'unknown', simulated: false }],
      ['peer-lost', { id: 'latched', tone: 'fault', simulated: false }],
    ] as const)('REST: %s is read and summarised as the document describes it', async (name, expected) => {
      const { store } = createStoreWithWs()
      vi.mocked(api.getControllers).mockResolvedValue(controllersExample(name))
      expect(await store.fetchStatus()).toBe(true)
      expect(store.status?.authority).toBe('observe')
      expect(store.summary).toMatchObject(expected)
      expect(store.error).toBeNull()
    })

    it('topic: the same three payloads arrive as `data` and are applied', () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, controllersExample('unconfigured'))
      expect(store.summary.id).toBe('not-configured')
      emit(entry, controllersExample('sim-ok'))
      expect(store.summary.id).toBe('ok')
      emit(entry, controllersExample('peer-lost'))
      expect(store.summary.id).toBe('latched')
      expect(store.status?.failover.reason).toBe('peer_timeout')
    })

    it('keeps a latch and a healthy peer apart: both facts survive', () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, latchedPeerBack())
      expect(store.status?.peer.status).toBe('ok')
      expect(store.status?.failover.state).toBe('fault_latched')
      expect(store.summary.id).toBe('latched')
    })
  })

  describe('stale detection', () => {
    it('is stale before anything arrives, live on receipt, stale again after 3 s of silence', () => {
      const { store, entry } = createStoreWithWs()
      expect(store.stale).toBe(true)
      expect(store.summary.id).toBe('no-data')

      emit(entry, realOk())
      expect(store.stale).toBe(false)
      expect(store.summary).toMatchObject({ id: 'ok', stale: false })

      vi.advanceTimersByTime(CONTROLLERS_STALE_MS)
      expect(store.stale).toBe(false) // exactly 3 s is not "more than 3 s"
      vi.advanceTimersByTime(1000)
      expect(store.stale).toBe(true)
      expect(store.summary).toMatchObject({ id: 'stale', tone: 'warn', stale: true })
    })

    it('a fault is not hidden behind stale: it keeps its tone and says it is stale', () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, controllersExample('peer-lost'))
      vi.advanceTimersByTime(10_000)
      expect(store.summary).toMatchObject({ id: 'latched', tone: 'fault', stale: true })
    })

    it('every valid message refreshes it, so a steady 1 Hz feed never goes stale', () => {
      const { store, entry } = createStoreWithWs()
      for (let i = 0; i < 10; i += 1) {
        emit(entry, realOk())
        vi.advanceTimersByTime(1000)
        expect(store.stale).toBe(false)
      }
    })

    it('an unreadable message does not refresh it and is counted', () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, realOk())
      vi.advanceTimersByTime(2000)
      emit(entry, { not: 'a status' })
      emit(entry, null)
      expect(store.rejectedMessages).toBe(2)
      vi.advanceTimersByTime(1500)
      expect(store.stale).toBe(true)
      expect(store.status?.peer.status).toBe('ok') // last good one is kept, marked stale
    })

    it('the reported age is never aged forward on the client', () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, realOk())
      vi.advanceTimersByTime(800)
      expect(store.status?.peer.last_seen_age_ms).toBe(0)
      expect(store.status?.peer.status).toBe('ok')
    })
  })

  describe('REST', () => {
    it('an empty object, undefined and a bad type are bad responses, not a status', async () => {
      const { store } = createStoreWithWs()
      for (const body of [{}, undefined, '<html>', patched(controllersExample('sim-ok'), { peer: { status: 7 } })]) {
        vi.mocked(api.getControllers).mockResolvedValue(body)
        expect(await store.fetchStatus()).toBe(false)
        expect(store.status).toBeNull()
        expect(store.error?.kind).toBe('bad-response')
        expect(store.summary.id).toBe('bad-response')
      }
    })

    it('a failed request is shown as failed, and a later success clears it', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.getControllers).mockRejectedValue(axiosError(null))
      expect(await store.fetchStatus()).toBe(false)
      expect(store.error).toMatchObject({ kind: 'request-failed' })
      expect(store.error?.text).toContain('no answer from the mower')
      expect(store.summary.id).toBe('request-failed')

      vi.mocked(api.getControllers).mockResolvedValue(controllersExample('sim-ok'))
      expect(await store.fetchStatus()).toBe(true)
      expect(store.error).toBeNull()
    })

    it('a failed refresh keeps the last good status instead of blanking it', async () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, realOk())
      vi.mocked(api.getControllers).mockRejectedValue(axiosError(503, 'controller link service is down'))
      await store.fetchStatus()
      expect(store.status).not.toBeNull()
      expect(store.error?.text).toContain('controller link service is down')
    })

    it('a REST read wins over an older-looking topic message (ground truth)', async () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, patched(realOk(), { timestamp: '2026-11-22T12:00:09Z' }))
      vi.mocked(api.getControllers).mockResolvedValue(patched(controllersExample('sim-ok'), { timestamp: '2026-11-22T12:00:01Z' }))
      await store.fetchStatus()
      expect(store.status?.simulated).toBe(true)
    })

    it('a topic message older than the one applied is dropped but still proves the link alive', () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, patched(realOk(), { timestamp: '2026-11-22T12:00:09Z' }))
      vi.advanceTimersByTime(2500)
      emit(entry, patched(controllersExample('peer-lost'), { timestamp: '2026-11-22T12:00:03Z' }))
      expect(store.status?.failover.state).toBe('peer_validated')
      expect(store.stale).toBe(false)
    })
  })

  describe('re-arm', () => {
    it('applies the 200 body: the latch is gone and the peer is validated', async () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, latchedPeerBack())
      const cleared = patched(latchedPeerBack(), {
        failover: { state: 'peer_validated', reason: null, rearm_required: false },
      })
      vi.mocked(api.rearmControllers).mockResolvedValue(cleared)

      const result = await store.rearm()

      expect(result).toEqual({ ok: true })
      expect(store.status?.failover.state).toBe('peer_validated')
      expect(store.summary.id).toBe('ok')
      expect(store.rearming).toBe(false)
    })

    it('a 409 leaves the latch and returns the refusal in the backend’s own words', async () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, controllersExample('peer-lost'))
      const detail = 'Cannot re-arm: the peer controller is still lost or does not hear this one. Last heartbeat 2000 ms ago.'
      vi.mocked(api.rearmControllers).mockRejectedValue(axiosError(409, detail))

      const result = await store.rearm()

      expect(result).toMatchObject({ ok: false })
      expect(result.ok === false && result.text).toBe(`Not cleared (HTTP 409): ${detail}`)
      expect(store.status?.failover.state).toBe('fault_latched')
    })

    it('a refusal with no reason still says it was refused', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.rearmControllers).mockRejectedValue(axiosError(400))
      const result = await store.rearm()
      expect(result.ok === false && result.text).toBe('Not cleared (HTTP 400): refused with no reason given.')
    })

    it('no answer is "not confirmed", never "cleared"', async () => {
      const { store, entry } = createStoreWithWs()
      emit(entry, controllersExample('peer-lost'))
      vi.mocked(api.rearmControllers).mockRejectedValue(axiosError(null))
      const result = await store.rearm()
      expect(result.ok === false && result.text).toContain('no answer from the mower. It is not confirmed.')
      expect(store.status?.failover.state).toBe('fault_latched')
    })

    it('an unreadable 200 is not taken as success, and the state is re-read', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.rearmControllers).mockResolvedValue({})
      vi.mocked(api.getControllers).mockResolvedValue(controllersExample('peer-lost'))
      const result = await store.rearm()
      expect(result.ok).toBe(false)
      await vi.waitFor(() => expect(api.getControllers).toHaveBeenCalled())
    })
  })

  it('unsubscribes on cleanup', () => {
    const { store, entry } = createStoreWithWs()
    expect(entry.topicCallbacks.get('telemetry.controllers')).toHaveLength(1)
    store.cleanup()
    expect(entry.topicCallbacks.get('telemetry.controllers')).toBeUndefined()
  })
})
