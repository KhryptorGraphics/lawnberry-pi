// Teach-and-repeat: the store (track accumulation, commands, refused save) and the page
// (fix quality, warnings, review, confirmations). The page has no control that moves the mower.
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import * as apiModule from '@/services/api'
import { useTeachStore } from '@/stores/teach'
import { useConfirmStore } from '@/stores/confirm'
import TeachView from '@/views/TeachView.vue'
import type { TeachReview, TeachStatus } from '@/types/teach'

const FIX_OK = { rtk_status: 'RTK_FIXED', fix_state: 'fresh', accuracy_m: 0.014, age_s: 0.2, stale: false, quality: 'ok', detail: 'RTK fixed, 0.014 m: points are recorded.' } as const

function statusOf(over: Partial<TeachStatus> = {}): TeachStatus {
  return {
    state: 'idle',
    recording_id: null,
    kind: null,
    name: null,
    started_at: null,
    updated_at: null,
    points: 0,
    float_points: 0,
    distance_m: 0,
    skipped_close: 0,
    rejected: { total: 0, reasons: {} },
    last_rejection: null,
    fix: { ...FIX_OK },
    warning: null,
    settings: { allow_float: false, min_spacing_m: 0.25, max_accuracy_m: 0.05, float_max_accuracy_m: 0.2 },
    resumed_after_restart: false,
    simulated: false,
    track_from: 0,
    track: [],
    ...over,
  }
}
const REVIEW: TeachReview = {
  recording_id: 'rec-1',
  kind: 'boundary',
  simplify_tolerance_m: 0.1,
  raw_points: 40,
  outliers_removed: 1,
  points: 6,
  float_points: 0,
  geometry: [[37.0, -122.0], [37.0, -121.9997], [37.0002, -121.9997], [37.0002, -122.0]],
  closing_gap_m: 0.42,
  closing_segment: [[37.0002, -122.0], [37.0, -122.0]],
  area_m2: 590.4,
  perimeter_m: 97.3,
  length_m: null,
  problems: [],
  can_save: true,
}

type Handler = (url: string, body?: any, config?: any) => unknown
function mockApi(handlers: { get?: Handler; post?: Handler; delete?: Handler }) {
  const wrap = (h?: Handler) => vi.fn(async (url: string, a?: any, b?: any) => ({ data: await (h ?? (() => ({})))(url, a, b) }))
  const api = { get: wrap(handlers.get), post: wrap(handlers.post), delete: wrap(handlers.delete), put: vi.fn() }
  vi.spyOn(apiModule, 'useApiService').mockReturnValue(api as any)
  return api
}
const refuse = (status: number, detail: unknown) => Object.assign(new Error('refused'), { response: { status, data: { detail } } })

beforeEach(() => {
  setActivePinia(createPinia())
  vi.restoreAllMocks()
})
afterEach(() => vi.useRealTimers())

describe('teach store', () => {
  it('asks only for the points it does not hold, and appends them', async () => {
    const answers = [
      statusOf({ state: 'recording', recording_id: 'rec-1', kind: 'path', name: 'Drive', points: 2, track_from: 0, track: [[37, -122, 'fixed'], [37.00001, -122, 'fixed']] }),
      statusOf({ state: 'recording', recording_id: 'rec-1', kind: 'path', name: 'Drive', points: 3, track_from: 2, track: [[37.00002, -122, 'float']] }),
    ]
    const api = mockApi({ get: () => answers.shift() })
    const store = useTeachStore()
    await store.refresh()
    await store.refresh()
    expect(api.get.mock.calls.map((c) => c[1]?.params?.since)).toEqual([0, 2])
    expect(store.track).toEqual([[37, -122, 'fixed'], [37.00001, -122, 'fixed'], [37.00002, -122, 'float']])
  })

  it('a different recording replaces the track instead of joining it', async () => {
    const answers = [
      statusOf({ state: 'recording', recording_id: 'rec-1', points: 1, track: [[37, -122, 'fixed']] }),
      statusOf({ state: 'recording', recording_id: 'rec-2', points: 1, track_from: 1, track: [] }),
      statusOf({ state: 'recording', recording_id: 'rec-2', points: 1, track_from: 0, track: [[38, -121, 'fixed']] }),
    ]
    mockApi({ get: () => answers.shift() })
    const store = useTeachStore()
    await store.refresh()
    await store.refresh()
    expect(store.track).toEqual([[38, -121, 'fixed']])
  })

  it('a status that cannot be read keeps the last one and says so', async () => {
    let fail = false
    mockApi({ get: () => { if (fail) throw refuse(503, 'recorder not started'); return statusOf({ points: 4 }) } })
    const store = useTeachStore()
    await store.refresh()
    fail = true
    await store.refresh()
    expect(store.status?.points).toBe(4)
    expect(store.statusError).toBe('Recorder status: recorder not started')
  })

  it('a refused command shows the backend sentence and is not taken as done', async () => {
    mockApi({ get: () => statusOf(), post: () => { throw refuse(409, 'A recording is already active: stop or discard it first.') } })
    const store = useTeachStore()
    expect(await store.command('start', { kind: 'boundary', name: 'Lawn', allow_float: false })).toBe(false)
    expect(store.actionError).toBe('Start recording: A recording is already active: stop or discard it first.')
    expect(store.state).toBe('idle')
  })

  it('a refused save carries the problems that block it', async () => {
    const problems = [{ code: 'self_intersection', message: 'The boundary crosses itself.', where: [37.0001, -122.0001], blocking: true }]
    mockApi({ post: () => { throw refuse(422, { message: 'the boundary crosses itself', problems }) } })
    const store = useTeachStore()
    expect(await store.save('rec-1', 0.1, true, null)).toBe(false)
    expect(store.actionError).toBe('Not saved: the boundary crosses itself')
    expect(store.saveProblems).toEqual(problems)
    expect(store.saved).toBeNull()
  })

  it('sends only recorder routes: nothing that could move the mower', async () => {
    const api = mockApi({ get: () => statusOf(), post: (url) => (url.endsWith('/review') ? REVIEW : url.endsWith('/save') ? { saved: { type: 'zone', id: 'z1', name: 'Lawn' }, review: REVIEW } : statusOf()) })
    const store = useTeachStore()
    await store.command('start', { kind: 'boundary', name: 'Lawn', allow_float: false })
    await store.command('pause')
    await store.command('resume')
    await store.command('stop')
    await store.loadReview('rec-1', 0.1, true)
    await store.save('rec-1', 0.1, true, 'Lawn')
    await store.command('discard')
    await store.remove('rec-1')
    const urls = [...api.post.mock.calls, ...api.get.mock.calls, ...api.delete.mock.calls].map((c) => String(c[0]))
    expect(urls.every((u) => u.startsWith('/api/v2/teach/'))).toBe(true)
    expect(urls.join(' ')).not.toMatch(/tractor|mission|navigation|planning|control/)
  })
})

describe('TeachView', () => {
  const stubs = { TeachMap: { template: '<div data-testid="teach-map-stub" />', methods: { focus() {} } }, RouterLink: { template: '<a><slot /></a>' } }
  async function mountView(get: Handler, post?: Handler) {
    const api = mockApi({ get: (url, c) => (url.endsWith('/recordings') ? { recordings: [] } : url.includes('/maps') ? {} : get(url, c)), post })
    const wrapper = mount(TeachView, { global: { stubs }, attachTo: document.body })
    await flushPromises()
    return { wrapper, api }
  }
  const byId = (w: any, id: string) => w.get(`[data-testid="${id}"]`)

  it('idle: shows the fix quality before anything is recorded, and needs a name to start', async () => {
    const { wrapper, api } = await mountView(() => statusOf())
    expect(byId(wrapper, 'teach-fix-detail').text()).toBe(FIX_OK.detail)
    expect(byId(wrapper, 'teach-fix-accuracy').text()).toContain('±0.014 m')
    await byId(wrapper, 'teach-start-btn').trigger('click')
    expect(api.post).not.toHaveBeenCalled()
    expect(wrapper.get('#teach-name-help').text()).toContain('Give the recording a name')
    await byId(wrapper, 'teach-name').setValue('Back lawn')
    await byId(wrapper, 'teach-kind-exclusion').setValue(true)
    await byId(wrapper, 'teach-start-btn').trigger('click')
    expect(api.post).toHaveBeenCalledWith('/api/v2/teach/start', { kind: 'exclusion', name: 'Back lawn', allow_float: false, max_accuracy_m: 0.05 })
    wrapper.unmount()
  })

  it('no usable fix is the shared not-available block with the backend reason and what to do', async () => {
    const detail = 'RTK float (0.31 m): points are not being recorded. Wait for RTK fixed.'
    const { wrapper } = await mountView(() => statusOf({ fix: { ...FIX_OK, rtk_status: 'RTK_FLOAT', quality: 'rejected', accuracy_m: 0.31, detail } }))
    const na = byId(wrapper, 'teach-fix-na')
    expect(na.text()).toContain('Not available')
    expect(na.text()).toContain(detail)
    expect(na.text()).toContain('Wait for RTK fixed')
    wrapper.unmount()
  })

  it('recording: counts, the reasons positions were not recorded, and an alert when quality drops', async () => {
    const warning = 'RTK float: points are not being recorded. Wait for RTK fixed or stop.'
    const { wrapper } = await mountView(() =>
      statusOf({
        state: 'recording', recording_id: 'rec-1', kind: 'boundary', name: 'Back lawn', points: 12, distance_m: 3.04, skipped_close: 40,
        rejected: { total: 7, reasons: { rtk_float: 5, stale: 2, accuracy: 0 } },
        last_rejection: { reason: 'rtk_float', detail: 'RTK float is not allowed for this recording.', at: '2026-11-22T10:00:00Z' },
        fix: { ...FIX_OK, quality: 'rejected', detail: warning }, warning,
      })
    )
    expect(byId(wrapper, 'teach-points').text()).toBe('12')
    expect(byId(wrapper, 'teach-distance').text()).toBe('3.0 m')
    expect(byId(wrapper, 'teach-rejected').text()).toBe('7')
    expect(byId(wrapper, 'teach-reasons').text()).toContain('5 × RTK float (not allowed)')
    expect(byId(wrapper, 'teach-reasons').text()).toContain('2 × stale position')
    expect(byId(wrapper, 'teach-reasons').text()).not.toContain('accuracy')
    const alert = byId(wrapper, 'teach-quality-warning')
    expect(alert.attributes('role')).toBe('alert')
    expect(alert.text()).toContain('Points are not being recorded.')
    expect(alert.text()).toContain(warning)
    expect(wrapper.find('[data-testid="teach-pause"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="teach-start-btn"]').exists()).toBe(false)
    wrapper.unmount()
  })

  it('a recording found paused after a backend restart says so', async () => {
    const { wrapper } = await mountView(() => statusOf({ state: 'paused', recording_id: 'rec-1', kind: 'path', name: 'Drive', points: 30, resumed_after_restart: true }))
    expect(byId(wrapper, 'teach-restarted').text()).toContain('restarted during this recording')
    expect(wrapper.find('[data-testid="teach-resume"]').exists()).toBe(true)
    wrapper.unmount()
  })

  it('stop asks first; review shows area, perimeter and the closing line; save asks and starts nothing', async () => {
    let state: TeachStatus = statusOf({ state: 'recording', recording_id: 'rec-1', kind: 'boundary', name: 'Back lawn', points: 40 })
    const { wrapper, api } = await mountView(
      () => state,
      (url) => {
        if (url.endsWith('/stop')) return (state = { ...state, state: 'stopped' })
        if (url.endsWith('/review')) return REVIEW
        if (url.endsWith('/save')) return { saved: { type: 'zone', id: 'boundary_1', name: 'Back lawn' }, review: REVIEW }
        return state
      }
    )
    const confirm = useConfirmStore()
    await byId(wrapper, 'teach-stop').trigger('click')
    expect(confirm.pending?.title).toBe('Stop recording?')
    expect(api.post).not.toHaveBeenCalled()
    confirm.confirm()
    await flushPromises()
    expect(byId(wrapper, 'teach-review-area').text()).toBe('590 m²')
    expect(byId(wrapper, 'teach-review-perimeter').text()).toBe('97.3 m')
    expect(byId(wrapper, 'teach-review-points').text()).toContain('6 kept of 40, 1 outlier removed')
    expect(byId(wrapper, 'teach-review-gap').text()).toBe('0.42 m')
    expect(byId(wrapper, 'teach-no-problems').text()).toBe('None found.')
    await byId(wrapper, 'teach-save').trigger('click')
    expect(confirm.pending?.message).toContain('Saving starts nothing')
    confirm.confirm()
    await flushPromises()
    expect(api.post).toHaveBeenCalledWith('/api/v2/teach/recordings/rec-1/save', { simplify_tolerance_m: 0.1, close: true, name: 'Back lawn' })
    expect(byId(wrapper, 'teach-saved').text()).toContain('Nothing was started.')
    wrapper.unmount()
  })

  it('a blocking problem locks Save, says why and where; Discard asks before deleting', async () => {
    const bad: TeachReview = { ...REVIEW, can_save: false, problems: [
      { code: 'float_points', message: '4 points are RTK float.', where: null, blocking: false },
      { code: 'self_intersection', message: 'The boundary crosses itself.', where: [37.0001, -122.0001], blocking: true },
    ] }
    const { wrapper, api } = await mountView(
      () => statusOf({ state: 'stopped', recording_id: 'rec-1', kind: 'boundary', name: 'Eight', points: 40 }),
      (url) => (url.endsWith('/review') ? bad : statusOf())
    )
    expect(byId(wrapper, 'teach-save').attributes('disabled')).toBeDefined()
    const items = byId(wrapper, 'teach-problems').findAll('li')
    expect(items[0].text()).toContain('Must be fixed: The boundary crosses itself.')
    expect(items[0].text()).toContain('Show on the map')
    expect(items[1].text()).toContain('Check: 4 points are RTK float.')
    expect(byId(wrapper, 'teach-cannot-save').exists()).toBe(true)
    const confirm = useConfirmStore()
    await byId(wrapper, 'teach-discard').trigger('click')
    expect(confirm.pending?.danger).toBe(true)
    expect(api.post.mock.calls.some((c) => String(c[0]).endsWith('/discard'))).toBe(false)
    confirm.cancel()
    await flushPromises()
    expect(api.post.mock.calls.some((c) => String(c[0]).endsWith('/discard'))).toBe(false)
    wrapper.unmount()
  })

  it('a failed status read is visible with a retry, and simulated positions are marked', async () => {
    let fail = true
    const { wrapper } = await mountView(() => { if (fail) throw refuse(500, 'boom'); return statusOf({ simulated: true }) })
    expect(byId(wrapper, 'teach-status-error').text()).toContain('Recorder status: boom')
    fail = false
    await byId(wrapper, 'teach-status-error').get('button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-testid="teach-status-error"]').exists()).toBe(false)
    expect(byId(wrapper, 'teach-sim').text()).toContain('Simulated')
    wrapper.unmount()
  })
})
