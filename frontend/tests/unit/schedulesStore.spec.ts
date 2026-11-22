// The reminders store and the "due" banner: they read GET /schedules/due, pause in a
// hidden tab, keep one request in flight, announce a reminder once, and start nothing.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises, RouterLinkStub } from '@vue/test-utils'
import { setActivePinia, createPinia } from 'pinia'

const { api } = vi.hoisted(() => ({ api: { get: vi.fn(), post: vi.fn() } }))
vi.mock('@/services/api', () => ({ default: api, useApiService: () => api }))

import { useSchedulesStore, type DueItem } from '@/stores/schedules'
import DueBanner from '@/components/shell/DueBanner.vue'

const item = (over: Partial<DueItem> = {}): DueItem => ({
  id: 'd1',
  schedule_id: 's1',
  schedule_name: 'Front weekly',
  job: { planning_job_id: 'j1', zones: [], pattern: null },
  due_at_utc: '2026-11-23T07:30:00+00:00',
  due_at_local: '2026-11-23T07:30:00+00:00',
  timezone: 'Europe/London',
  expires_at_utc: '2026-11-23T08:30:00+00:00',
  status: 'due',
  status_at_utc: '2026-11-23T07:30:05+00:00',
  note: null,
  started: null,
  ...over,
})
const answer = (due: DueItem[], poll = 15) => ({
  data: { due, history: due, poll_interval_s: poll },
})

let hidden = false
Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden })
const setHidden = (value: boolean) => {
  hidden = value
  document.dispatchEvent(new Event('visibilitychange'))
}
const dueCalls = () => api.get.mock.calls.filter((c) => c[0] === '/api/v2/schedules/due').length

describe('schedules store', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.clearAllMocks()
    hidden = false
    setActivePinia(createPinia())
    api.get.mockResolvedValue(answer([]))
  })
  afterEach(() => {
    useSchedulesStore().stop()
    vi.useRealTimers()
  })

  it('reads the reminders on start, then every poll_interval_s the backend gives', async () => {
    api.get.mockResolvedValue(answer([item()], 10))
    const store = useSchedulesStore()
    store.start()
    await flushPromises()
    expect(dueCalls()).toBe(1)
    expect(store.due.map((i) => i.id)).toEqual(['d1'])
    await vi.advanceTimersByTimeAsync(9_900)
    expect(dueCalls()).toBe(1)
    await vi.advanceTimersByTimeAsync(200)
    expect(dueCalls()).toBe(2)
  })

  it('does not poll while the tab is hidden, and reads at once when it is shown again', async () => {
    const store = useSchedulesStore()
    store.start()
    await flushPromises()
    setHidden(true)
    await vi.advanceTimersByTimeAsync(60_000)
    expect(dueCalls()).toBe(1)
    setHidden(false)
    await flushPromises()
    expect(dueCalls()).toBe(2)
  })

  it('keeps one request in flight at a time', async () => {
    let release!: (v: unknown) => void
    api.get.mockReturnValue(new Promise((resolve) => (release = resolve)))
    const store = useSchedulesStore()
    void store.poll()
    void store.poll()
    void store.poll()
    expect(dueCalls()).toBe(1)
    release(answer([]))
    await flushPromises()
    void store.poll()
    expect(dueCalls()).toBe(2)
  })

  it('announces a reminder once, not on every poll, and then only the new one', async () => {
    const store = useSchedulesStore()
    api.get.mockResolvedValue(answer([item()]))
    await store.poll()
    expect(store.announcement).toBe('Front weekly is due (07:30 Europe/London)')
    store.announcement = ''
    await store.poll()
    expect(store.announcement).toBe('')
    api.get.mockResolvedValue(
      answer([
        item({
          id: 'd2',
          schedule_name: 'Back',
          due_at_local: '2026-11-23T18:05:00-05:00',
          timezone: 'America/New_York',
        }),
        item(),
      ])
    )
    await store.poll()
    expect(store.announcement).toBe('Back is due (18:05 America/New_York)')
    // An acknowledged reminder is not "due now": never announced.
    api.get.mockResolvedValue(answer([item({ id: 'd3', status: 'acknowledged' })]))
    store.announcement = ''
    await store.poll()
    expect(store.announcement).toBe('')
  })

  it('stops polling when stopped', async () => {
    const store = useSchedulesStore()
    store.start()
    await flushPromises()
    store.stop()
    await vi.advanceTimersByTimeAsync(120_000)
    expect(dueCalls()).toBe(1)
  })

  it('a failed read is said, and the last reminders stay on screen', async () => {
    const store = useSchedulesStore()
    api.get.mockResolvedValueOnce(answer([item()]))
    await store.poll()
    api.get.mockRejectedValueOnce(new Error('Network Error'))
    await store.poll()
    expect(store.error).toBe(
      'Reminders could not be read: no answer from the mower. It is not confirmed.'
    )
    expect(store.due).toHaveLength(1)
  })

  it('records the operator answers: acknowledge, skip, started (which only records)', async () => {
    const store = useSchedulesStore()
    api.get.mockResolvedValue(answer([item()]))
    await store.poll()
    api.post.mockResolvedValueOnce({ data: item({ status: 'acknowledged' }) })
    expect(await store.acknowledge('d1')).toBeNull()
    expect(api.post).toHaveBeenLastCalledWith('/api/v2/schedules/due/d1/acknowledge', undefined)
    expect(store.due[0].status).toBe('acknowledged')
    api.post.mockResolvedValueOnce({ data: item({ status: 'started' }) })
    expect(await store.markStarted('d1', 'j1', 'm1')).toBeNull()
    expect(api.post).toHaveBeenLastCalledWith('/api/v2/schedules/due/d1/started', {
      planning_job_id: 'j1',
      mission_id: 'm1',
    })
    expect(store.due).toEqual([])
    // No start, resume or motion route is ever called from here.
    expect(
      api.post.mock.calls.every((c) => String(c[0]).startsWith('/api/v2/schedules/due/'))
    ).toBe(true)
  })

  it("a refused answer comes back in the backend's words", async () => {
    const store = useSchedulesStore()
    api.post.mockRejectedValueOnce({
      response: {
        status: 409,
        data: { detail: 'The reminder is expired, so it cannot be marked skipped.' },
      },
    })
    expect(await store.skip('d1')).toBe(
      'Not skipped: The reminder is expired, so it cannot be marked skipped.'
    )
  })
})

describe('DueBanner', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setActivePinia(createPinia())
  })
  const mountBanner = () => mount(DueBanner, { global: { stubs: { RouterLink: RouterLinkStub } } })

  it('has its live region mounted with nothing due, and shows no strip', () => {
    const w = mountBanner()
    const live = w.get('[data-testid="due-announcement"]')
    expect(live.attributes('role')).toBe('status')
    expect(live.attributes('aria-live')).toBe('polite')
    expect(w.find('[data-testid="due-banner"]').exists()).toBe(false)
  })

  it('names the schedule and its local time, links to it in Planning, and keeps the buttons out of the live region', async () => {
    const store = useSchedulesStore()
    store.due = [item(), item({ id: 'd9', status: 'acknowledged', schedule_name: 'Seen already' })]
    const w = mountBanner()
    await flushPromises()
    const strip = w.get('[data-testid="due-banner"]')
    expect(strip.text()).toContain('Front weekly is due (07:30 Europe/London)')
    expect(strip.text()).toContain('Schedules remind; they never start the mower.')
    expect(strip.text()).not.toContain('Seen already') // acknowledged: Planning still lists it
    expect(w.getComponent(RouterLinkStub).props('to')).toEqual({
      path: '/planning',
      query: { due: 'd1' },
    })
    expect(w.get('[data-testid="due-announcement"]').findAll('button')).toHaveLength(0)
  })

  it('Acknowledge and Skip answer through the store; a refusal is shown beside the reminder', async () => {
    const store = useSchedulesStore()
    store.due = [item()]
    api.post.mockResolvedValueOnce({ data: item({ status: 'acknowledged' }) })
    const w = mountBanner()
    await w.get('[data-testid="due-ack-d1"]').trigger('click')
    await flushPromises()
    expect(api.post).toHaveBeenCalledWith('/api/v2/schedules/due/d1/acknowledge', undefined)
    expect(w.find('[data-testid="due-banner"]').exists()).toBe(false)

    store.due = [item({ id: 'd2' })]
    await flushPromises()
    api.post.mockRejectedValueOnce({
      response: {
        status: 409,
        data: { detail: 'The reminder is expired, so it cannot be marked skipped.' },
      },
    })
    api.get.mockResolvedValue(answer([item({ id: 'd2' })]))
    await w.get('[data-testid="due-skip-d2"]').trigger('click')
    await flushPromises()
    expect(w.get('[role="alert"]').text()).toBe(
      'Not skipped: The reminder is expired, so it cannot be marked skipped.'
    )
  })
})
