import { onScopeDispose, ref } from 'vue'
import { getSafetyStatus } from '@/services/api'
import { useWebSocket } from '@/services/websocket'

interface SafetyEvent {
  action?: string
  interlock?: { interlock_type?: string }
}

/**
 * The safety chain's interlocks that latch the E-stop on their own (tilt,
 * obstacle), plus the IMU tilt reading.
 *
 * - interlock state: GET /api/v2/status once, then `system.safety` events
 *   (the backend sends one on every activate and clear; it is not periodic),
 *   then a slow re-read in case an event was missed.
 * - reading: roll and pitch from the `telemetry.sensors` topic.
 * - the tilt LIMIT is not exposed by any backend endpoint, so it is not shown.
 */
const REREAD_MS = 15_000

export function useSafetyChain() {
  const tilt = ref<boolean | null>(null)
  const obstacle = ref<boolean | null>(null)
  const roll = ref<number | null>(null)
  const pitch = ref<number | null>(null)
  const error = ref<string | null>(null)

  async function refresh() {
    try {
      const status = await getSafetyStatus()
      tilt.value = !!status.safety_status.tilt_detected
      obstacle.value = !!status.safety_status.obstacle_detected
      error.value = null
    } catch {
      error.value = 'Could not read the safety chain state.'
    }
  }

  const ws = useWebSocket('telemetry')
  const off = [
    ws.subscribe('telemetry.sensors', (data: unknown) => {
      const imu = (data as { imu?: { roll?: unknown; pitch?: unknown } } | null)?.imu
      roll.value = typeof imu?.roll === 'number' ? imu.roll : null
      pitch.value = typeof imu?.pitch === 'number' ? imu.pitch : null
    }),
    ws.subscribe('system.safety', (data: unknown) => {
      const ev = data as SafetyEvent | null
      const active = ev?.action === 'activate'
      if (ev?.interlock?.interlock_type === 'tilt_detected') tilt.value = active
      if (ev?.interlock?.interlock_type === 'obstacle_detected') obstacle.value = active
    }),
  ]
  void ws.connect()
  void refresh()
  const timer = setInterval(() => void refresh(), REREAD_MS)

  function dispose() {
    clearInterval(timer)
    off.forEach((fn) => fn())
  }
  onScopeDispose(dispose)

  return { tilt, obstacle, roll, pitch, error, refresh, dispose }
}
