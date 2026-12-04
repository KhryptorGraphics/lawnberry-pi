// Pins the tractor store's fail-closed WS conflict resolution: an in-flight,
// stale WS tick must never silently undo a just-issued local emergency-stop.
// Two isolated guards are involved and each gets its own test so a broken
// suppress-window can't hide behind a passing ordering-guard test (or vice
// versa) — see stores/tractor.ts's applyIncomingTick()/emergencyStop().
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { setActivePinia, createPinia } from 'pinia'
import { useTractorStore } from '@/stores/tractor'
import * as api from '@/services/api'
import { makeTractorState } from './helpers/tractorFixtures'

function getTractorWsEntry() {
  const instances = (globalThis as any).__wsMockInstances as Array<{
    type: string
    instance: any
    topicCallbacks: any
  }>
  for (let i = instances.length - 1; i >= 0; i -= 1) {
    if (instances[i].type === 'telemetry') return instances[i]
  }
  throw new Error('Tractor WebSocket mock was not initialized')
}

function createStoreWithWs() {
  const store = useTractorStore()
  const wsEntry = getTractorWsEntry()
  wsEntry.instance.subscribe.mockClear()
  wsEntry.topicCallbacks.clear()
  store.initWebSocket()
  return { store, wsEntry }
}

function emitTractorTick(wsEntry: ReturnType<typeof getTractorWsEntry>, tractor: any, source = 'hardware') {
  const callbacks = wsEntry.topicCallbacks.get('telemetry.tractor') as
    | Array<{ callback: (data: any) => void }>
    | undefined
  callbacks?.forEach((entry) => entry.callback({ tractor, source }))
}

function makeState(overrides: Record<string, any> = {}) {
  return makeTractorState(overrides)
}

describe('Tractor Store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  afterEach(() => {
    const instances = (globalThis as any).__wsMockInstances as Array<any>
    instances.length = 0
  })

  describe('fetchState', () => {
    it('loads state via REST', async () => {
      const { store } = createStoreWithWs()
      const s = makeState({ left_lever: 0.5 })
      vi.mocked(api.getTractorState).mockResolvedValue(s)

      await store.fetchState()

      expect(store.state).toEqual(s)
    })
  })

  describe('actuator actions', () => {
    it('merges every field an ok response echoes back', async () => {
      const { store } = createStoreWithWs()
      store.state = makeState() as any
      vi.mocked(api.tractorLeftLever).mockResolvedValue({
        status: 'ok',
        left_lever: -1,
        blade_engaged: false,
      } as any)

      await store.setLeftLever(-1)

      expect(store.state?.left_lever).toBe(-1)
      expect(store.state?.blade_engaged).toBe(false)
    })

    it('does not mutate state on a rejected response', async () => {
      const { store } = createStoreWithWs()
      store.state = makeState({ left_lever: 0 }) as any
      vi.mocked(api.tractorLeftLever).mockResolvedValue({
        status: 'rejected',
        reason: 'emergency stop active',
      } as any)

      await store.setLeftLever(1)

      expect(store.state?.left_lever).toBe(0)
    })

    // Command deadman (F06): the hold travels with every write off neutral / idle.
    it.each([
      ['setLeftLever', 'tractorLeftLever'],
      ['setRightLever', 'tractorRightLever'],
      ['setThrottle', 'tractorThrottle'],
    ] as const)('%s passes the hold to the API as its second argument', async (action, call) => {
      const { store } = createStoreWithWs()
      vi.mocked(api[call]).mockResolvedValue({ status: 'ok', hold_ms: 2000 })

      await store[action](0.5, 2000)

      expect(api[call]).toHaveBeenCalledWith(0.5, 2000)
    })

    it('sends neutral without a hold', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.tractorLeftLever).mockResolvedValue({ status: 'ok' })

      await store.setLeftLever(0)

      expect(api.tractorLeftLever).toHaveBeenCalledWith(0, undefined)
    })
  })

  describe('fail-closed WS conflict resolution', () => {
    it('drops an out-of-order WS tick older than the last applied tick (ordering guard, isolated — no local command involved)', () => {
      const { store, wsEntry } = createStoreWithWs()
      const newer = makeState({
        left_lever: 0.9,
        last_updated: new Date(2026, 0, 1, 12, 0, 5).toISOString(),
      })
      const older = makeState({
        left_lever: 0.1,
        last_updated: new Date(2026, 0, 1, 12, 0, 1).toISOString(),
      })

      emitTractorTick(wsEntry, newer)
      expect(store.state?.left_lever).toBe(0.9)

      emitTractorTick(wsEntry, older)

      expect(store.state?.left_lever).toBe(0.9) // stale tick dropped, newer state kept
    })

    it('applies a tick whose last_updated EQUALS the last applied one (the backend does not bump it for authorize, revoke or crank time)', () => {
      const { store, wsEntry } = createStoreWithWs()
      const stamp = new Date(2026, 0, 1, 12, 0, 5).toISOString()
      emitTractorTick(wsEntry, makeState({ cranking: true, crank_elapsed_s: 0.5, last_updated: stamp }))
      expect(store.state?.crank_elapsed_s).toBe(0.5)

      emitTractorTick(wsEntry, makeState({ cranking: true, crank_elapsed_s: 1.5, last_updated: stamp }))

      expect(store.state?.crank_elapsed_s).toBe(1.5)
    })

    it('still drops a strictly older tick', () => {
      const { store, wsEntry } = createStoreWithWs()
      emitTractorTick(wsEntry, makeState({ left_lever: 0.9, last_updated: new Date(2026, 0, 1, 12, 0, 5).toISOString() }))
      emitTractorTick(wsEntry, makeState({ left_lever: 0.1, last_updated: new Date(2026, 0, 1, 12, 0, 4).toISOString() }))
      expect(store.state?.left_lever).toBe(0.9)
    })

    it('notes when a tick arrived even if it was dropped, so a stale link is told from an old tick', () => {
      const { store, wsEntry } = createStoreWithWs()
      expect(store.lastSeenAt).toBeNull()
      emitTractorTick(wsEntry, makeState({ last_updated: new Date(2026, 0, 1, 12, 0, 5).toISOString() }))
      const first = store.lastSeenAt
      expect(first).not.toBeNull()

      emitTractorTick(wsEntry, makeState({ last_updated: new Date(2026, 0, 1, 12, 0, 1).toISOString() })) // dropped
      expect(store.lastSeenAt).toBeGreaterThanOrEqual(first as number)
    })

    it('keeps a local emergency-stop applied against an in-flight tick that lands before the reconciling fetch resolves (suppress-window guard, isolated from timestamp ordering)', async () => {
      const { store, wsEntry } = createStoreWithWs()
      const baseline = makeState({
        emergency_stop_active: false,
        authorized: true,
        last_updated: new Date(2026, 0, 1, 12, 0, 0).toISOString(),
      })
      vi.mocked(api.getTractorState).mockResolvedValueOnce(baseline)
      await store.fetchState()

      vi.mocked(api.emergencyStop).mockResolvedValue({
        status: 'emergency_stop',
        engine: 'running',
      } as any)
      // Delay the reconciling fetch so a WS tick can land in the gap between the
      // instant local write and the fetch that would otherwise re-anchor the
      // ordering guard.
      let resolveReconcile!: (value: any) => void
      vi.mocked(api.getTractorState).mockReturnValueOnce(
        new Promise((resolve) => {
          resolveReconcile = resolve
        })
      )

      const emergencyPromise = store.emergencyStop()
      expect(store.state?.emergency_stop_active).toBe(true) // instant local write

      // This tick's timestamp (12:00:01) is NEWER than the pre-action baseline
      // (12:00:00) the plain ordering guard is still anchored to — so the ordering
      // guard alone would accept it. Its content is stale (pre-e-stop) regardless.
      // Only the suppress window, not the timestamp comparison, may reject it.
      emitTractorTick(
        wsEntry,
        makeState({
          emergency_stop_active: false,
          authorized: true,
          last_updated: new Date(2026, 0, 1, 12, 0, 1).toISOString(),
        })
      )
      expect(store.state?.emergency_stop_active).toBe(true)

      resolveReconcile(
        makeState({
          emergency_stop_active: true,
          authorized: false,
          last_updated: new Date(2026, 0, 1, 12, 0, 2).toISOString(),
        })
      )
      await emergencyPromise

      expect(store.state?.emergency_stop_active).toBe(true)
    })

    it('drops an incoming tick with a missing or unparseable last_updated', () => {
      const { store, wsEntry } = createStoreWithWs()
      store.state = makeState({ left_lever: 0.4 }) as any

      emitTractorTick(wsEntry, { ...makeState({ left_lever: 0.7 }), last_updated: 'not-a-date' })

      expect(store.state?.left_lever).toBe(0.4)
    })
  })

  describe('starter replies', () => {
    it('merges an ok reply (cranking state, crank id, end reason, engine) into local state', () => {
      const { store } = createStoreWithWs()
      store.state = makeState({ authorized: true }) as any

      store.applyStarterReply({
        status: 'ok',
        cranking: false,
        crank_id: 3,
        crank_elapsed_s: 0,
        crank_end_reason: 'released',
        engine: 'running',
      })

      expect(store.state?.cranking).toBe(false)
      expect(store.state?.crank_id).toBe(3)
      expect(store.state?.crank_end_reason).toBe('released')
      expect(store.state?.engine).toBe('running')
    })

    it('does not touch state on a refusal', () => {
      const { store } = createStoreWithWs()
      store.state = makeState({ engine: 'off' }) as any
      store.applyStarterReply({ status: 'rejected', reason: 'starter resting (3.0 s left)', engine: 'running' })
      expect(store.state?.engine).toBe('off')
    })
  })

  describe('cleanup', () => {
    it('unsubscribes from WebSocket on cleanup', () => {
      const { store, wsEntry } = createStoreWithWs()
      const callbacks = wsEntry.topicCallbacks.get('telemetry.tractor') as any[] | undefined
      expect(callbacks?.length ?? 0).toBeGreaterThan(0)
      const unsubscribeSpy = callbacks![0]?.unsubscribe

      store.cleanup()

      expect(unsubscribeSpy).toHaveBeenCalled()
    })
  })

  describe('emergency stop state ownership', () => {
    it('never shows a latch the backend did not confirm when the stop POST fails', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.getTractorState).mockResolvedValue(makeState({ authorized: true }))
      await store.fetchState()
      vi.mocked(api.emergencyStop).mockRejectedValue(new Error('timeout'))

      await expect(store.emergencyStop()).rejects.toThrow('timeout')

      expect(store.estopRequest).toBe('failed')
      expect(store.estopLatched).toBe(false)
      expect(store.state?.emergency_stop_active).toBe(false)
    })

    it('two overlapping failed presses still leave no unconfirmed latch', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.getTractorState).mockResolvedValue(makeState({ authorized: true }))
      await store.fetchState()
      const rejecters: Array<(e: Error) => void> = []
      vi.mocked(api.emergencyStop).mockImplementation(
        () => new Promise((_, reject) => rejecters.push(reject)) as any
      )

      const first = store.emergencyStop().catch(() => undefined)
      const second = store.emergencyStop().catch(() => undefined) // pressed again while pending
      rejecters[0](new Error('timeout'))
      rejecters[1](new Error('timeout'))
      await Promise.all([first, second])

      expect(store.estopRequest).toBe('failed')
      expect(store.estopLatched).toBe(false)
      expect(store.state?.authorized).toBe(true)
    })

    it('trusts the backend when the stop landed but its answer was lost', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.getTractorState).mockResolvedValueOnce(makeState({ authorized: true }))
      await store.fetchState()
      vi.mocked(api.emergencyStop).mockRejectedValue(new Error('timeout'))
      vi.mocked(api.getTractorState).mockResolvedValue(
        makeState({ emergency_stop_active: true, last_updated: new Date(2026, 0, 1, 12, 0, 9).toISOString() })
      )

      await store.emergencyStop().catch(() => undefined)

      expect(store.estopLatched).toBe(true)
      expect(store.estopRequest).toBe('idle')
    })

    it('reports the latch from the POST answer when no state could be loaded', async () => {
      const { store } = createStoreWithWs()
      vi.mocked(api.getTractorState).mockRejectedValue(new Error('down'))
      vi.mocked(api.emergencyStop).mockResolvedValue({ status: 'emergency_stop' } as any)

      expect(store.estopLatched).toBeNull() // unknown is not "clear"
      await store.emergencyStop()

      expect(store.estopRequest).toBe('idle')
      expect(store.estopLatched).toBe(true)
    })
  })
})
