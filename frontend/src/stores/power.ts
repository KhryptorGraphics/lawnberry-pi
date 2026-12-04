import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import { getPowerChannels } from '@/services/api'
import { powerChannelsProblem, type PowerChannel, type PowerChannels } from '@/types/controllers'
import { describeApiFailure, failureText } from '@/utils/apiError'

const POLL_MS = 2000

export interface PowerError {
  kind: 'request-failed' | 'bad-response'
  text: string
}

/**
 * INA3221 channels from GET /api/v2/power/channels. There is no WebSocket topic
 * for the channel layout, so this polls while at least one view is watching.
 * A failed read keeps the last good report on screen, marked by how old it is.
 */
export const usePowerStore = defineStore('power', () => {
  const data = ref<PowerChannels | null>(null)
  const error = ref<PowerError | null>(null)
  const loading = ref(false)
  const lastReceivedAt = ref<number | null>(null)
  const now = ref(Date.now())

  async function refresh(): Promise<boolean> {
    loading.value = true
    try {
      const body = await getPowerChannels()
      const problem = powerChannelsProblem(body)
      if (problem) {
        error.value = {
          kind: 'bad-response',
          text: `The mower answered, but the power readings could not be read: ${problem}.`,
        }
        return false
      }
      data.value = body as PowerChannels
      lastReceivedAt.value = Date.now()
      now.value = lastReceivedAt.value
      error.value = null
      return true
    } catch (e) {
      error.value = {
        kind: 'request-failed',
        text: failureText(describeApiFailure(e), 'Could not read the power channels'),
      }
      return false
    } finally {
      loading.value = false
    }
  }

  // Reference-counted: the Dashboard and the Controllers page can both watch.
  let watchers = 0
  let poll: ReturnType<typeof setInterval> | null = null
  let clock: ReturnType<typeof setInterval> | null = null

  /** Start polling. Returns the function that stops this caller's watch. */
  function watch(): () => void {
    watchers += 1
    if (watchers === 1) {
      void refresh()
      poll = setInterval(() => void refresh(), POLL_MS)
      clock = setInterval(() => {
        now.value = Date.now()
      }, 1000)
    }
    let stopped = false
    return () => {
      if (stopped) return
      stopped = true
      watchers = Math.max(0, watchers - 1)
      if (watchers === 0) {
        if (poll) clearInterval(poll)
        if (clock) clearInterval(clock)
        poll = clock = null
      }
    }
  }

  const receivedAgeS = computed(() =>
    lastReceivedAt.value === null ? null : Math.max(0, (now.value - lastReceivedAt.value) / 1000)
  )
  const battery = computed<PowerChannel | null>(
    () => data.value?.channels.find((c) => c.role === 'battery') ?? null
  )

  return { data, error, loading, lastReceivedAt, receivedAgeS, battery, refresh, watch }
})
