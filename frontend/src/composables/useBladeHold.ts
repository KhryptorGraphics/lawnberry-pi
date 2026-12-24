import { watch } from 'vue'
import { RESEND_MS } from '@/composables/useCommandSender'
import { useTractorStore } from '@/stores/tractor'
import type { TractorActuatorResponse } from '@/types/control'

/**
 * Tells the mower that the page which engaged the blade is still there.
 *
 * The mower switches a hand-engaged blade off when nothing comes from its operator for one hold
 * (config/tractor.yaml command_deadman.max_hold_ms). This sends "still here" for the engagement this
 * page made, driven by the mower's own reports and not by a timer: no report, no message. A hidden
 * or closed page sends nothing. It can only prolong that one engagement; when the mower says it is
 * over, or after a reload, only a new engagement by hand brings the blade back.
 */
export function useBladeHold() {
  const tractor = useTractorStore()
  let engagement: number | null = null
  let sentAt = 0
  let inFlight = false

  /** The answer to this page's own blade-on. */
  function engaged(answer: TractorActuatorResponse) {
    const id = answer.status === 'ok' ? answer.engagement : null
    engagement = typeof id === 'number' ? id : null
    sentAt = Date.now()
  }

  watch(
    () => tractor.lastSeenAt,
    async () => {
      if (engagement === null || inFlight || !tractor.state?.blade_engaged) return
      if (document.visibilityState !== 'visible' || Date.now() - sentAt < RESEND_MS) return
      const id = engagement
      inFlight = true
      sentAt = Date.now()
      try {
        const answer = await tractor.holdBlade(id)
        if (answer.status === 'rejected' && engagement === id) engagement = null
      } catch {
        // Not delivered: the next report tries again, unless the mower has let go by then.
      } finally {
        inFlight = false
      }
    }
  )

  return { engaged }
}
