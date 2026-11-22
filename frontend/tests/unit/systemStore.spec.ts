import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { nextTick } from 'vue'
import { setActivePinia, createPinia } from 'pinia'
import { useSystemStore } from '@/stores/system'
import * as api from '@/services/api'

function getSystemWsEntry() {
  const instances = (globalThis as any).__wsMockInstances as Array<{
    type: string
    instance: any
  }>
  return instances[instances.length - 1]
}

describe('System Store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  afterEach(() => {
    const instances = (globalThis as any).__wsMockInstances as Array<any>
    instances.length = 0
  })

  it('initializes with unknown status and disconnected connection', () => {
    const store = useSystemStore()

    expect(store.status).toBe('unknown')
    expect(store.connectionStatus).toBe('disconnected')
    expect(store.isOnline).toBe(false)
    expect(store.isSystemHealthy).toBe(false)
  })

  describe('initialize', () => {
    it('connects the websocket and reflects the connected state', async () => {
      const store = useSystemStore()
      const wsEntry = getSystemWsEntry()
      wsEntry.instance.connected.value = true

      await store.initialize()

      expect(wsEntry.instance.connect).toHaveBeenCalled()
      expect(store.connectionStatus).toBe('connected')
      expect(store.isOnline).toBe(true)
      expect(store.isLoading).toBe(false)
      expect(store.error).toBeNull()
    })

    it('marks the connection errored when connect() rejects', async () => {
      const store = useSystemStore()
      const wsEntry = getSystemWsEntry()
      wsEntry.instance.connect.mockRejectedValueOnce(new Error('socket unavailable'))

      await store.initialize()

      expect(store.connectionStatus).toBe('error')
      expect(store.error).toBe('socket unavailable')
      expect(store.isLoading).toBe(false)
    })
  })

  describe('live link state', () => {
    it('follows the socket: connected, then down again when it drops', async () => {
      const store = useSystemStore()
      const wsEntry = getSystemWsEntry()
      wsEntry.instance.connected.value = true
      await store.initialize()
      expect(store.connectionStatus).toBe('connected')

      wsEntry.instance.connected.value = false
      await nextTick()
      expect(store.connectionStatus).toBe('disconnected')

      wsEntry.instance.connected.value = true
      await nextTick()
      expect(store.connectionStatus).toBe('connected')
    })

    it('records receipt time and safety state from telemetry.system', async () => {
      const store = useSystemStore()
      const wsEntry = getSystemWsEntry()
      await store.initialize()
      expect(store.lastTelemetryAt).toBeNull()
      expect(store.safetyState).toBe('unknown')

      wsEntry.instance.__emit('telemetry.system', { safety_state: 'emergency_stop', source: 'hardware' })

      expect(store.lastTelemetryAt).toBeTypeOf('number')
      expect(store.safetyState).toBe('emergency_stop')
    })

    it('says "real" only when the backend states simulated: false', async () => {
      const store = useSystemStore()
      const wsEntry = getSystemWsEntry()
      expect(store.dataMode).toBe('unknown')

      // source "hardware" alone proves nothing: the hub sends it under SIM_MODE=1 too.
      await store.initialize()
      wsEntry.instance.__emit('telemetry.system', { safety_state: 'nominal', source: 'hardware' })
      expect(store.dataMode).toBe('unknown')

      vi.mocked(api.telemetryApi.getCurrent).mockResolvedValue({ source: 'hardware', simulated: false })
      await store.fetchDataMode()
      expect(store.dataMode).toBe('real')

      vi.mocked(api.telemetryApi.getCurrent).mockResolvedValue({ source: 'hardware', simulated: true })
      await store.fetchDataMode()
      expect(store.dataMode).toBe('sim')
    })

    it('stays unknown when the mode cannot be fetched', async () => {
      const store = useSystemStore()
      vi.mocked(api.telemetryApi.getCurrent).mockRejectedValue(new Error('down'))
      await store.fetchDataMode()
      expect(store.dataMode).toBe('unknown')
    })
  })

  describe('fetchPlatform', () => {
    it('initializes with platform unknown', () => {
      const store = useSystemStore()
      expect(store.platform).toBe('unknown')
    })

    it('resolves to tractor when the backend reports enabled: true', async () => {
      const store = useSystemStore()
      vi.mocked(api.getTractorState).mockResolvedValue({ enabled: true } as any)

      await store.fetchPlatform()

      expect(store.platform).toBe('tractor')
    })

    it('resolves to mower when the backend reports enabled: false', async () => {
      const store = useSystemStore()
      vi.mocked(api.getTractorState).mockResolvedValue({ enabled: false } as any)

      await store.fetchPlatform()

      expect(store.platform).toBe('mower')
    })

    it('fails open to unknown (never mower) when the fetch rejects', async () => {
      const store = useSystemStore()
      store.platform = 'tractor' // simulate a previously-resolved value
      vi.mocked(api.getTractorState).mockRejectedValue(new Error('network down'))

      await store.fetchPlatform()

      expect(store.platform).toBe('unknown')
    })
  })

  describe('shutdown', () => {
    it('disconnects the websocket and resets state', async () => {
      const store = useSystemStore()
      const wsEntry = getSystemWsEntry()
      wsEntry.instance.connected.value = true
      await store.initialize()

      await store.shutdown()

      expect(wsEntry.instance.disconnect).toHaveBeenCalled()
      expect(store.connectionStatus).toBe('disconnected')
      expect(store.status).toBe('unknown')
    })
  })
})
