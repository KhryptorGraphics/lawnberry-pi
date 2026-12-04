// Mission state as the backend reports it: a start is refused while the engine
// is not running (with the backend's words), "running" is announced only after a
// status read says so, and a mission an E-stop parked is paused, not lost.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import apiService from '@/services/api'
import {
  ENGINE_NOT_RUNNING_REASON,
  ESTOP_LATCHED_REASON,
  FAILED_WITHOUT_REASON,
  useMissionStore,
  type Mission,
} from '@/stores/mission'
import { useTractorStore } from '@/stores/tractor'
import { makeTractorState } from './helpers/tractorFixtures'

const api = apiService as unknown as {
  get: ReturnType<typeof vi.fn>
  post: ReturnType<typeof vi.fn>
}

const mission = (id = 'm1', name = 'Front lawn'): Mission => ({
  id,
  name,
  created_at: '2026-11-22T00:00:00Z',
  waypoints: [
    { id: 'a', lat: 1, lon: 1, blade_on: false, speed: 50 },
    { id: 'b', lat: 1, lon: 2, blade_on: false, speed: 50 },
  ],
})

function status(id: string, s: string, pct = 0, idx: number | null = 0) {
  return { mission_id: id, status: s, completion_percentage: pct, current_waypoint_index: idx }
}

function setup(tractor: Parameters<typeof makeTractorState>[0] = {}) {
  setActivePinia(createPinia())
  const tractorStore = useTractorStore()
  tractorStore.state = makeTractorState({
    authorized: true,
    engine: 'running',
    engine_running: true,
    ...tractor,
  })
  const store = useMissionStore()
  store.currentMission = mission()
  store.missions = [mission()]
  return { store, tractorStore }
}

describe('mission store', () => {
  it('gives every waypoint its own id, also within one millisecond and across redraws', () => {
    setActivePinia(createPinia())
    vi.useFakeTimers() // a frozen clock: the old timestamp id repeated here
    try {
      const store = useMissionStore()
      for (let i = 0; i < 5; i++) store.addWaypoint(1, i)
      const first = store.waypoints.map((wp) => wp.id)
      store.clearWaypoints?.()
      for (let i = 0; i < 5; i++) store.addWaypoint(1, i)
      const ids = [...first, ...store.waypoints.map((wp) => wp.id)]
      expect(new Set(ids).size).toBe(10)
    } finally {
      vi.useRealTimers()
    }
  })

  beforeEach(() => {
    vi.useFakeTimers()
    api.get.mockReset()
    api.post.mockReset()
    api.post.mockResolvedValue({ data: {} })
  })
  afterEach(() => {
    useMissionStore().stopStatusPolling()
    vi.useRealTimers()
  })

  describe('starting', () => {
    it("refuses while the engine is not running, with the backend's reason, and sends nothing", async () => {
      const { store } = setup({ engine: 'off', engine_running: false })

      const result = await store.startCurrentMission()

      expect(result).toEqual({ ok: false, reason: ENGINE_NOT_RUNNING_REASON })
      expect(ENGINE_NOT_RUNNING_REASON).toContain('the engine is not running')
      expect(ENGINE_NOT_RUNNING_REASON).toContain('press-and-hold starter')
      expect(store.lastError).toBe(ENGINE_NOT_RUNNING_REASON)
      expect(api.post).not.toHaveBeenCalled()
      expect(store.startRefusal).toBe(ENGINE_NOT_RUNNING_REASON)
    })

    it('refuses while the E-stop is latched', async () => {
      const { store } = setup({ emergency_stop_active: true })
      const result = await store.startCurrentMission()
      expect(result.reason).toBe(ESTOP_LATCHED_REASON)
      expect(api.post).not.toHaveBeenCalled()
    })

    it('does not gate on the engine when the tractor is disabled in config (the backend does not either)', () => {
      const { store } = setup({ enabled: false, engine: 'off', engine_running: false })
      expect(store.startRefusal).toBeNull()
    })

    it('does not call it running until a status read says so', async () => {
      const { store } = setup()
      api.get.mockResolvedValue({ data: status('m1', 'running', 0) })

      const result = await store.startCurrentMission()

      expect(api.post).toHaveBeenCalledWith('/api/v2/missions/m1/start', {})
      expect(api.get).toHaveBeenCalledWith('/api/v2/missions/m1/status')
      expect(result.ok).toBe(true)
      expect(store.missionStatus).toBe('running')
    })

    it('reports a mission that fails right after the 200 as failed, saying the backend gives no reason', async () => {
      const { store } = setup()
      // POST /start answers 200 before execute_mission raises inside the task.
      api.get.mockResolvedValue({ data: status('m1', 'failed') })

      const result = await store.startCurrentMission()

      expect(result.ok).toBe(false)
      expect(result.reason).toBe(FAILED_WITHOUT_REASON)
      expect(store.missionStatus).toBe('failed')
      expect(store.lastError).toContain('does not say why')
    })

    it("shows the backend's sentence when it refuses with 409 (not authorised), never the enum", async () => {
      // Body recorded from the SIM backend, 2026-11-22: engine marked running, authorisation revoked.
      const { store } = setup({ authorized: false })
      expect(store.startRefusal).toBeNull() // only the backend can refuse this one
      api.post.mockRejectedValue({
        response: {
          status: 409,
          data: {
            detail: 'Cannot start: the tractor is not authorised (authorise it on the Tractor page first).',
            reason: 'not_authorized',
          },
          headers: {},
        },
      })

      const result = await store.startCurrentMission()

      expect(result.ok).toBe(false)
      expect(store.lastError).toBe(
        'Mission not started: Cannot start: the tractor is not authorised (authorise it on the Tractor page first).'
      )
      expect(store.lastError).not.toContain('not_authorized')
      expect(store.missionStatus).not.toBe('running')
    })

    it("says why a mission failed after its 200, in the status's own words", async () => {
      const { store } = setup()
      api.get.mockResolvedValue({
        data: { ...status('m1', 'failed'), failure_reason: 'error', reason_detail: 'Mission failed: no heading.' },
      })
      const result = await store.startCurrentMission()
      expect(result).toEqual({ ok: false, reason: 'Mission failed: no heading.' })
    })

    it('keeps saying "starting" when the backend never reports running', async () => {
      const { store } = setup()
      api.get.mockResolvedValue({ data: status('m1', 'idle') })
      const pending = store.startCurrentMission()
      await vi.advanceTimersByTimeAsync(5000)
      const result = await pending

      expect(result.ok).toBe(false)
      expect(store.missionStatus).toBe('idle')
    })

    it('surfaces the backend detail when the start request itself is refused', async () => {
      const { store } = setup()
      api.post.mockRejectedValue({
        response: {
          status: 404,
          data: { detail: 'Emergency stop active - clear it before starting a mission.' },
        },
      })
      const result = await store.startCurrentMission()
      expect(result.ok).toBe(false)
      expect(store.lastError).toBe(
        'Mission not started: Emergency stop active - clear it before starting a mission.'
      )
    })
  })

  describe('paused by E-stop', () => {
    it('reads as paused-by-E-stop while the latch is set', async () => {
      const { store, tractorStore } = setup({ emergency_stop_active: true })
      store.missionStatus = 'paused'
      expect(store.pausedByEstop).toBe(true)
      tractorStore.state = makeTractorState({ emergency_stop_active: false, authorized: false })
      expect(store.pausedByEstop).toBe(false) // cleared and never seen running: just "paused"
    })

    it('remembers it saw the latch while the mission ran, after the latch is cleared', async () => {
      const { store, tractorStore } = setup()
      store.missionStatus = 'running'
      tractorStore.state = makeTractorState({ emergency_stop_active: true })
      await Promise.resolve()
      await vi.advanceTimersByTimeAsync(0)

      store.missionStatus = 'paused' // what the next status read says
      tractorStore.state = makeTractorState({ emergency_stop_active: false, authorized: false })

      expect(store.pausedByEstop).toBe(true)
    })

    it('adopts a running or paused mission after a page reload so it can be resumed', async () => {
      setActivePinia(createPinia())
      const store = useMissionStore()
      api.get.mockImplementation(async (url: string) => {
        if (url === '/api/v2/missions/list')
          return { data: [mission('m1'), mission('m2', 'Back lawn')] }
        if (url === '/api/v2/missions/m1/status') return { data: status('m1', 'idle') }
        return { data: status('m2', 'paused', 40, 3) }
      })

      await store.loadMissions()

      expect(store.currentMission?.id).toBe('m2')
      expect(store.missionStatus).toBe('paused')
      expect(store.progress).toBe(40)
    })

    it('says so when the missions cannot be loaded, rather than showing none', async () => {
      setActivePinia(createPinia())
      const store = useMissionStore()
      api.get.mockRejectedValue(new Error('Network Error'))
      await store.loadMissions()
      expect(store.loadError).toContain('no answer from the mower')
      expect(store.missions).toEqual([])
    })
  })

  describe('resuming', () => {
    it('is refused while the E-stop is latched, without a request', async () => {
      const { store } = setup({ emergency_stop_active: true })
      store.missionStatus = 'paused'
      expect(await store.resumeCurrentMission()).toBe(false)
      expect(store.lastError).toBe(ESTOP_LATCHED_REASON)
      expect(api.post).not.toHaveBeenCalled()
    })

    it('posts resume and returns to running', async () => {
      const { store } = setup()
      store.missionStatus = 'paused'
      expect(await store.resumeCurrentMission()).toBe(true)
      expect(api.post).toHaveBeenCalledWith('/api/v2/missions/m1/resume', {})
      expect(store.missionStatus).toBe('running')
    })

    it('shows the backend reason when the resume is refused', async () => {
      const { store } = setup()
      store.missionStatus = 'paused'
      api.post.mockRejectedValue({
        response: { status: 404, data: { detail: 'Mission is not paused or does not exist.' } },
      })
      expect(await store.resumeCurrentMission()).toBe(false)
      expect(store.lastError).toBe('Mission not resumed: Mission is not paused or does not exist.')
    })
  })
})
