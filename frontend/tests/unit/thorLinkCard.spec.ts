// The Thor card on /ai (GET /api/v2/thor/link and /thor/uploads, backend/src/api/routers/thor.py):
// the link's state in words with the backend's own reasons, never a default that looks like an
// answer; the geofence compared with the saved map; the training-upload queue.
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import ThorLinkCard from '@/components/ai/ThorLinkCard.vue'
import apiClient from '@/services/api'

const LINK = '/api/v2/thor/link'
const UPLOADS = '/api/v2/thor/uploads'
// thor.py, link off in config/thor_link.yaml (the shipped default), no saved boundary yet.
const OFF = {
  running: false,
  enabled: false,
  error: null,
  fresh: false,
  plan_age_s: null,
  geofence: { equal: null, reason: 'no saved boundary' },
  detections: { reason: 'camera geometry not measured (hfov_deg null in config/thor_link.yaml)' },
}
// thor.py with the link running: ThorLinkRuntime.status() merged in, trimmed.
const RUNNING = {
  running: true,
  enabled: true,
  error: null,
  fresh: true,
  plan_age_s: 0.42,
  geofence: { equal: true, reason: null },
  session_id: 7,
  safe_hold: false,
  hold_reason: null,
  hold_fault: false,
  hold_error: null,
  follower: { state: 'following', reason: null, plan_id: 3, index: 1 },
  detections: { reason: null, sent: 12 },
}
const UPLOADS_OFF = { enabled: false, running: false, server: 'http://thor.local:8000', tasks: [] }
const task = (status: string, over: Record<string, unknown> = {}) => ({
  task_id: `t-${status}`,
  session_id: `session-${status}`,
  status,
  progress_percent: status === 'completed' ? 100 : 40,
  last_error: '',
  created_at: '2026-12-07T09:00:00+00:00',
  ...over,
})

let wrapper: VueWrapper | null = null
const get = apiClient.get as unknown as { mockImplementation: (fn: (url: string) => unknown) => void }

function answer(map: Record<string, unknown>) {
  get.mockImplementation(async (url: string) => {
    const v = map[url]
    if (v && typeof v === 'object' && 'response' in v) throw v
    return { data: v }
  })
}
async function mountCard() {
  wrapper = mount(ThorLinkCard)
  await flushPromises()
  return wrapper
}
const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()

describe('Thor link card', () => {
  beforeEach(() => answer({}))
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
  })

  it('off in config: says so with the file, and still shows the geofence and detection reasons', async () => {
    answer({ [LINK]: OFF, [UPLOADS]: UPLOADS_OFF })
    await mountCard()
    expect(text('thor-badge')).toContain('Off')
    expect(text('thor-off')).toContain('config/thor_link.yaml sets enabled: false')
    expect(wrapper!.find('[data-testid="thor-fresh"]').exists()).toBe(false)
    expect(text('thor-geofence')).toContain('Not compared')
    expect(text('thor-geofence')).toContain('no saved boundary')
    expect(text('thor-detections')).toBe(
      'Not sent: camera geometry not measured (hfov_deg null in config/thor_link.yaml)'
    )
    expect(text('thor-uploads-off')).toContain('THOR_UPLOAD_ENABLED=1')
  })

  it('running and fresh: the plan age, no hold, the same geofence, and the upload queue by status', async () => {
    answer({
      [LINK]: RUNNING,
      [UPLOADS]: {
        enabled: true,
        running: true,
        server: 'http://thor.local:8000',
        tasks: [task('uploading', { last_error: 'retry 1: timeout' }), task('completed'), task('completed')],
      },
    })
    await mountCard()
    expect(text('thor-badge')).toContain('Fresh')
    expect(text('thor-fresh')).toBe('Fresh')
    expect(text('thor-plan-age')).toBe('0.4 s old')
    expect(text('thor-hold')).toBe('No')
    expect(text('thor-follower')).toBe('following')
    expect(text('thor-geofence')).toContain('Same')
    expect(text('thor-detections')).toBe('Sent with each uplink')
    expect(text('thor-uploader')).toBe('Running')
    expect(text('thor-queue')).toBe('1 uploading, 2 completed')
    expect(text('thor-newest')).toBe('session-uploading: uploading, 40 %. retry 1: timeout')
  })

  it("says the property's name for the GPU machine, never the first property's", async () => {
    answer({
      [LINK]: { ...RUNNING, safe_hold: true, hold_reason: 'paused', gpu_host_name: 'V100 server' },
      [UPLOADS]: { enabled: true, running: true, server: 'http://192.0.2.7:15454', tasks: [] },
    })
    await mountCard()
    const card = text('thor-card')
    expect(card).toContain('V100 server link')
    expect(card).toContain('The V100 server plans; the Pi decides.')
    expect(text('thor-hold')).toBe('Holding: the V100 server asked for a pause.')
    expect(card).not.toContain('Thor')
  })

  it('a safe hold is said in words, with an unconfirmed neutral; a differing geofence is a fault', async () => {
    answer({
      [LINK]: {
        ...RUNNING,
        fresh: false,
        plan_age_s: null,
        safe_hold: true,
        hold_reason: 'link_timeout',
        hold_fault: true,
        hold_error: 'left lever write not confirmed',
        follower: { state: 'idle', reason: 'no usable plan' },
        geofence: { equal: false, reason: "the link's boundary is not the saved boundary" },
      },
      [UPLOADS]: UPLOADS_OFF,
    })
    await mountCard()
    expect(text('thor-badge')).toContain('Safe hold')
    expect(text('thor-plan-age')).toBe('No plan')
    expect(text('thor-hold')).toBe(
      'Holding: no downlink inside the timeout. Neutral not confirmed: left lever write not confirmed.'
    )
    expect(text('thor-hold')).not.toContain('link_timeout')
    expect(text('thor-follower')).toBe('idle: no usable plan')
    const fence = wrapper!.get('[data-testid="thor-geofence"]')
    expect(fence.text()).toContain('Differs')
    expect(fence.get('[data-tone]').attributes('data-tone')).toBe('fault')
  })

  it('enabled but not running, and a config error: the backend reason, never "fresh"', async () => {
    answer({
      [LINK]: { ...OFF, enabled: true, error: 'tractor.enabled is false: the Thor link drives the tractor platform only' },
      [UPLOADS]: UPLOADS_OFF,
    })
    await mountCard()
    expect(text('thor-badge')).toContain('Not running')
    expect(text('thor-not-running')).toContain('tractor.enabled is false')
    wrapper!.unmount()

    answer({ [LINK]: { running: false, enabled: null, error: "thor_port: Input should be less than or equal to 65535" }, [UPLOADS]: UPLOADS_OFF })
    await mountCard()
    expect(text('thor-badge')).toContain('Config error')
    expect(text('thor-config-error')).toContain('thor_port')
    expect(wrapper!.find('[data-testid="thor-geofence"]').exists()).toBe(false)
  })

  it('a failed read is an error with Retry; nothing is drawn as a link state', async () => {
    answer({
      [LINK]: { response: { status: 503, data: { detail: 'backend starting' }, headers: {} } },
      [UPLOADS]: { response: { status: 503, data: {}, headers: {} } },
    })
    await mountCard()
    expect(text('thor-badge')).toContain('Unavailable')
    expect(text('thor-link-error')).toContain('backend starting')
    expect(wrapper!.find('[data-testid="thor-facts"]').exists()).toBe(false)
    expect(text('thor-uploads-error')).toContain('Could not read the upload queue')

    answer({ [LINK]: OFF, [UPLOADS]: UPLOADS_OFF })
    await wrapper!.get('[data-testid="thor-retry"]').trigger('click')
    await flushPromises()
    expect(wrapper!.find('[data-testid="thor-link-error"]').exists()).toBe(false)
    expect(text('thor-badge')).toContain('Off')
  })

  it('an answer that is not a link status is said, not drawn', async () => {
    answer({ [LINK]: [], [UPLOADS]: [] })
    await mountCard()
    expect(text('thor-link-error')).toContain('The mower answered, but not with a Thor link status.')
    expect(text('thor-uploads-error')).toContain('not with an upload queue')
  })
})
