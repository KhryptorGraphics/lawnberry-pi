// Press-and-hold starter: the relay is on only while the control is held, and
// EVERY way a hold can end calls stop immediately, once. The backend's
// keepalive deadman is the backup, not the plan.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ref } from 'vue'
import { useHoldToCrank, type CrankApi, type ReleaseCause } from '@/composables/useHoldToCrank'
import type { StarterReply } from '@/types/control'
import { starterOk } from './helpers/tractorFixtures'

const stopped = (): StarterReply =>
  starterOk({ cranking: false, crank_end_reason: 'released', engine: 'running' })

const live: Array<{ dispose: () => void }> = []

function setup(overrides: Partial<CrankApi> = {}) {
  const api = {
    start: vi.fn().mockResolvedValue(starterOk()),
    keepalive: vi.fn().mockResolvedValue(starterOk({ crank_elapsed_s: 0.25 })),
    stop: vi.fn().mockResolvedValue(stopped()),
    ...overrides,
  }
  const lock = ref<string | null>(null)
  const hold = useHoldToCrank({ api: api as CrankApi, lockWhen: lock })
  live.push(hold)
  return { api, hold, lock }
}

/** Press and let the start reply land, so the crank is running. */
async function crankUp(s: ReturnType<typeof setup>) {
  s.hold.press()
  await vi.advanceTimersByTimeAsync(0)
  expect(s.hold.phase.value).toBe('cranking')
}

describe('useHoldToCrank', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    // A failed assertion must not leave window listeners behind for the next test.
    live.splice(0).forEach((h) => h.dispose())
    vi.useRealTimers()
  })

  describe('starting', () => {
    it('calls start once on press and ignores a repeated press (key repeat, second finger)', async () => {
      const s = setup()
      s.hold.press()
      s.hold.press()
      s.hold.press()
      await vi.advanceTimersByTimeAsync(0)
      expect(s.api.start).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('shows the backend reason and starts nothing when the start is refused', async () => {
      const s = setup({
        start: vi
          .fn()
          .mockResolvedValue({
            status: 'rejected',
            reason: 'drive levers must be neutral to start',
          }),
      })
      s.hold.press()
      await vi.advanceTimersByTimeAsync(0)

      expect(s.hold.rejection.value).toBe('drive levers must be neutral to start')
      expect(s.hold.phase.value).toBe('idle')
      expect(s.hold.held.value).toBe(false)
      await vi.advanceTimersByTimeAsync(2000)
      expect(s.api.keepalive).not.toHaveBeenCalled()
      expect(s.api.stop).not.toHaveBeenCalled() // nothing was cranking
      s.hold.dispose()
    })

    it('counts the rest period down locally from the backend refusal text', async () => {
      const s = setup({
        start: vi
          .fn()
          .mockResolvedValue({ status: 'rejected', reason: 'starter resting (7.3 s left)' }),
      })
      s.hold.press()
      await vi.advanceTimersByTimeAsync(0)
      expect(s.hold.restLeftS.value).toBeCloseTo(7.3, 1)

      await vi.advanceTimersByTimeAsync(3000)
      expect(s.hold.restLeftS.value).toBeCloseTo(4.3, 1)

      await vi.advanceTimersByTimeAsync(5000)
      expect(s.hold.restLeftS.value).toBeNull()
      s.hold.dispose()
    })

    it('refuses a press while locked, with the lock reason, and never calls start', () => {
      const s = setup()
      s.lock.value = 'E-stop latched'
      s.hold.press()
      expect(s.api.start).not.toHaveBeenCalled()
      expect(s.hold.rejection.value).toBe('E-stop latched')
      s.hold.dispose()
    })

    it('takes the crank limits from the reply', async () => {
      const s = setup()
      await crankUp(s)
      expect(s.hold.maxCrankS.value).toBe(5)
      expect(s.hold.keepaliveTimeoutS.value).toBe(0.6)
      s.hold.dispose()
    })
  })

  describe('keepalive', () => {
    it('sends it every 250 ms with the crank id for as long as the hold lasts', async () => {
      const s = setup({ start: vi.fn().mockResolvedValue(starterOk({ crank_id: 7 })) })
      await crankUp(s)

      await vi.advanceTimersByTimeAsync(1000)

      expect(s.api.keepalive).toHaveBeenCalledTimes(4)
      expect(s.api.keepalive).toHaveBeenCalledWith(7, 600)
      s.hold.dispose()
    })

    it('sizes the interval from the deadman the backend reports', async () => {
      const s = setup({
        start: vi.fn().mockResolvedValue(starterOk({ keepalive_timeout_s: 0.3 })),
      })
      await crankUp(s)
      await vi.advanceTimersByTimeAsync(1000)
      // 0.3 s deadman -> 125 ms interval: 8 in a second, well above one per deadman
      expect(s.api.keepalive.mock.calls.length).toBeGreaterThanOrEqual(7)
      s.hold.dispose()
    })

    it('does not pile requests up while one is still unanswered', async () => {
      const s = setup({ keepalive: vi.fn().mockReturnValue(new Promise(() => undefined)) })
      await crankUp(s)
      await vi.advanceTimersByTimeAsync(1000)
      expect(s.api.keepalive).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('tracks elapsed time from the backend clock, re-anchored by each reply', async () => {
      const t0 = Date.now()
      const s = setup({
        keepalive: vi
          .fn()
          .mockImplementation(async () => starterOk({ crank_elapsed_s: (Date.now() - t0) / 1000 })),
      })
      await crankUp(s)
      await vi.advanceTimersByTimeAsync(1000)
      expect(s.hold.elapsedS.value).toBeGreaterThan(0.9)
      expect(s.hold.elapsedS.value).toBeLessThan(1.2)
      s.hold.dispose()
    })

    it('does NOT send stop when the backend ends the crank itself (maximum time)', async () => {
      const s = setup({
        keepalive: vi
          .fn()
          .mockResolvedValue(
            starterOk({ cranking: false, crank_end_reason: 'max_time', engine: 'off' })
          ),
      })
      await crankUp(s)
      await vi.advanceTimersByTimeAsync(300)

      expect(s.hold.held.value).toBe(false)
      expect(s.hold.phase.value).toBe('idle')
      expect(s.hold.endReason.value).toBe('max_time')
      expect(s.api.stop).not.toHaveBeenCalled() // the relay is already off
      await vi.advanceTimersByTimeAsync(1000)
      expect(s.api.keepalive).toHaveBeenCalledTimes(1) // and the keepalive stopped
      s.hold.dispose()
    })
  })

  describe('every release path calls stop exactly once', () => {
    const causes: ReleaseCause[] = ['release', 'cancel', 'leave', 'blur', 'hidden', 'unmount']
    for (const cause of causes) {
      it(`${cause}`, async () => {
        const s = setup()
        await crankUp(s)

        s.hold.release(cause)
        s.hold.release(cause) // a second signal for the same hold must not stop again

        expect(s.api.stop).toHaveBeenCalledTimes(1)
        expect(s.hold.held.value).toBe(false)
        const keepalivesAtRelease = s.api.keepalive.mock.calls.length
        await vi.advanceTimersByTimeAsync(2000)
        expect(s.api.keepalive.mock.calls.length).toBe(keepalivesAtRelease) // no keepalive after release
        s.hold.dispose()
      })
    }

    it('a lock (E-stop, revoke, stale link) releases the hold once', async () => {
      const s = setup()
      await crankUp(s)
      s.lock.value = 'E-stop latched'
      s.lock.value = 'Not authorised'
      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('window blur stops it', async () => {
      const s = setup()
      await crankUp(s)
      window.dispatchEvent(new Event('blur'))
      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('the page being hidden stops it with the keepalive fetch, not an ordinary request', async () => {
      const s = setup()
      await crankUp(s)
      Object.defineProperty(document, 'visibilityState', { value: 'hidden', configurable: true })
      document.dispatchEvent(new Event('visibilitychange'))
      Object.defineProperty(document, 'visibilityState', { value: 'visible', configurable: true })

      expect(s.api.stop).toHaveBeenCalledTimes(1)
      expect(s.api.stop).toHaveBeenCalledWith({ beacon: true })
      s.hold.dispose()
    })

    it('pagehide stops it', async () => {
      const s = setup()
      await crankUp(s)
      window.dispatchEvent(new Event('pagehide'))
      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('dispose (the component going away) stops a live hold', async () => {
      const s = setup()
      await crankUp(s)
      s.hold.dispose()
      expect(s.api.stop).toHaveBeenCalledTimes(1)
    })

    it('does not stop anything when nothing is held', () => {
      const s = setup()
      s.hold.release('release')
      window.dispatchEvent(new Event('blur'))
      s.hold.dispose()
      expect(s.api.stop).not.toHaveBeenCalled()
    })
  })

  describe('a tap', () => {
    it('stops at once, and stops again if the start reply then says cranking', async () => {
      let resolveStart!: (r: StarterReply) => void
      const s = setup({ start: vi.fn().mockReturnValue(new Promise((r) => (resolveStart = r))) })

      s.hold.press()
      s.hold.release('release') // finger up before the start reply came back
      expect(s.api.stop).toHaveBeenCalledTimes(1) // immediately

      resolveStart(starterOk()) // the relay just came on, nobody is holding
      await vi.advanceTimersByTimeAsync(0)

      expect(s.api.stop).toHaveBeenCalledTimes(2)
      expect(s.hold.phase.value).toBe('idle')
      await vi.advanceTimersByTimeAsync(2000)
      expect(s.api.keepalive).not.toHaveBeenCalled() // never started the hold
      s.hold.dispose()
    })

    it('does not stop a second time when the late start reply is a refusal', async () => {
      let resolveStart!: (r: StarterReply) => void
      const s = setup({ start: vi.fn().mockReturnValue(new Promise((r) => (resolveStart = r))) })

      s.hold.press()
      s.hold.release('release')
      resolveStart({ status: 'rejected', reason: 'starter resting (4.0 s left)' })
      await vi.advanceTimersByTimeAsync(0)

      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('a tap after the crank is running stops it once', async () => {
      const s = setup()
      s.hold.press()
      await vi.advanceTimersByTimeAsync(0)
      s.hold.release('release')
      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })
  })

  describe('failure', () => {
    it('an unanswered keepalive releases the hold and calls stop', async () => {
      const s = setup({
        keepalive: vi.fn().mockRejectedValue(new Error('timeout of 600ms exceeded')),
      })
      await crankUp(s)

      await vi.advanceTimersByTimeAsync(300)

      expect(s.api.stop).toHaveBeenCalledTimes(1)
      expect(s.hold.held.value).toBe(false)
      expect(s.hold.failure.value).toContain('Lost contact with the mower')
      await vi.advanceTimersByTimeAsync(1000)
      expect(s.api.keepalive).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('a keepalive the backend refuses (503, 401) also stops, with its reason', async () => {
      const s = setup({
        keepalive: vi
          .fn()
          .mockRejectedValue({
            response: { status: 503, data: { detail: 'Tractor platform is disabled' } },
          }),
      })
      await crankUp(s)
      await vi.advanceTimersByTimeAsync(300)

      expect(s.api.stop).toHaveBeenCalledTimes(1)
      expect(s.hold.failure.value).toContain('Tractor platform is disabled')
      s.hold.dispose()
    })

    it('a start that gets no answer releases and calls stop (the relay may have come on)', async () => {
      const s = setup({ start: vi.fn().mockRejectedValue(new Error('Network Error')) })
      s.hold.press()
      await vi.advanceTimersByTimeAsync(0)

      expect(s.hold.held.value).toBe(false)
      expect(s.hold.failure.value).toContain('No answer from the mower')
      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('a start refused with 503 shows the backend detail and still stops', async () => {
      const s = setup({
        start: vi
          .fn()
          .mockRejectedValue({
            response: { status: 503, data: { detail: 'Tractor platform is disabled' } },
          }),
      })
      s.hold.press()
      await vi.advanceTimersByTimeAsync(0)
      expect(s.hold.failure.value).toContain('Tractor platform is disabled')
      expect(s.api.stop).toHaveBeenCalledTimes(1)
      s.hold.dispose()
    })

    it('retries a stop that got no answer, then says so', async () => {
      const s = setup({ stop: vi.fn().mockRejectedValue(new Error('Network Error')) })
      await crankUp(s)
      s.hold.release('release')
      await vi.advanceTimersByTimeAsync(1000)

      expect(s.api.stop).toHaveBeenCalledTimes(3) // 1 + 2 retries
      expect(s.hold.failure.value).toContain('Release not confirmed')
      s.hold.dispose()
    })
  })
})
