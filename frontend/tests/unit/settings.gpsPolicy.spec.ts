// The GPS Policy tab (GET/PUT /api/v2/settings/gps-policy): the mission fix gate's limits with
// units, ranges from the backend's `limits` (never hard-coded), whether the gate uses them (only
// when on AND saved), client and backend errors beside their field, the saved values re-read
// after a save, and the receiver reading marked when it is simulated.
import { mount, flushPromises } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import GpsPolicyPanel from '@/components/settings/GpsPolicyPanel.vue'
import { useSystemStore } from '@/stores/system'
import * as apiModule from '@/services/api'

// The backend's sentence (settings.py _GPS_EFFECT), shortened: the panel shows it verbatim.
const EFFECT =
  'A saved, enabled policy is the mission fix gate: ... a larger saved value is read as 2 m.'
// Odd limits on purpose: the panel must show these, not 0.05..50 from memory.
const policy = (over: Record<string, unknown> = {}) => ({
  max_accuracy_m: 5.0,
  max_fix_age_s: 10.0,
  enabled: true,
  limits: {
    max_accuracy_m: { min: 0.2, max: 30, default: 4, unit: 'm' },
    max_fix_age_s: { min: 2, max: 90, default: 8, unit: 's' },
  },
  applies: 'immediately',
  effect: EFFECT,
  monitor: { check_interval_s: 1.0 },
  updated_at: null,
  ...over,
})
const RTK = {
  ntrip: { enabled: false },
  gps: {
    mode: 'lc29h_uart',
    reading: { accuracy: 0.02, satellites: 14, hdop: 0.9 },
    last_hdop: 0.9,
    rtk_status: 'RTK_FIXED',
    satellites: 14,
    nmea: null,
  },
  hardware: {},
}
const FIELDS = [
  {
    key: 'max_accuracy_m',
    type: 'number',
    applies: 'immediately',
    applies_detail: 're-read every tick',
  },
  {
    key: 'max_fix_age_s',
    type: 'number',
    applies: 'immediately',
    applies_detail: 'from RobotState.last_updated',
  },
  { key: 'enabled', type: 'boolean', applies: 'immediately', applies_detail: 're-read every tick' },
]

function api(answers: Record<string, unknown>) {
  const get = vi.fn(async (url: string) => {
    const a = typeof answers[url] === 'function' ? (answers[url] as () => unknown)() : answers[url]
    if (a instanceof Error) throw a
    return { data: a }
  })
  const put = vi.fn(async () => ({ data: {} }))
  vi.spyOn(apiModule, 'useApiService').mockReturnValue({
    get,
    put,
    post: vi.fn(),
    delete: vi.fn(),
  } as any)
  return { get, put }
}

const mountPanel = async (schemaState: 'ready' | 'loading' | 'failed' = 'ready') => {
  const w = mount(GpsPolicyPanel, {
    props: { fields: schemaState === 'ready' ? FIELDS : [], schemaState },
    global: { stubs: { RouterLink: { template: '<a><slot /></a>' } } },
  })
  await flushPromises()
  return w
}
const POLICY_URL = '/api/v2/settings/gps-policy'
const RTK_URL = '/api/v2/sensors/gps/rtk/diagnostics'

describe('GPS Policy tab', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    setActivePinia(createPinia())
  })

  it('shows the saved values with units, the ranges from `limits` and the backend effect verbatim', async () => {
    api({ [POLICY_URL]: policy(), [RTK_URL]: RTK })
    const w = await mountPanel()
    expect(w.get('[data-testid="gps-saved-accuracy"]').text()).toBe('5 m')
    expect(w.get('[data-testid="gps-saved-age"]').text()).toBe('10 s')
    // On but never saved: the gate is still on config/limits.yaml, so the badge does not say so.
    expect(w.get('[data-testid="gps-saved-enabled"]').text()).toBe(
      'On, but never saved: the gate uses config/limits.yaml'
    )
    expect(w.get('[data-testid="gps-policy-state"]').text()).toContain('Not saved: config limits')
    expect(w.get('[data-testid="gps-saved-at"]').text()).toContain('backend defaults')
    expect(w.get('[data-testid="gps-range-max_accuracy_m"]').text()).toContain(
      'Allowed 0.2 to 30 m; default 4 m'
    )
    expect(w.get('[data-testid="gps-range-max_fix_age_s"]').text()).toContain(
      'Allowed 2 to 90 s; default 8 s'
    )
    expect(w.get('[data-testid="gps-policy-effect"]').text()).toBe(EFFECT)
    const limitsOf = w.get('[data-testid="gps-policy-limits-of"]').text()
    expect(w.get('[data-testid="gps-policy-fallback"]').text()).toContain(
      'never been saved, the fix gate still runs on config/limits.yaml'
    )
    expect(limitsOf).toContain('does not latch the E-stop')
    expect(limitsOf).toContain('every 1 s')
    expect(limitsOf).not.toContain('does not stop a mission')
    expect(w.get('#gps-max-accuracy-m-applies').text()).toBe('Applies immediately')
    expect(w.get('#gps-enabled').attributes('role')).toBe('switch')
  })

  it('a failed load is an error with Retry, never a form of defaults', async () => {
    const answers: Record<string, unknown> = {
      [POLICY_URL]: Object.assign(new Error('x'), {
        response: { status: 503, data: { detail: 'store busy' } },
      }),
      [RTK_URL]: RTK,
    }
    api(answers)
    const w = await mountPanel()
    expect(w.get('[data-testid="gps-policy-error"]').text()).toContain('store busy')
    expect(w.find('form').exists()).toBe(false)
    answers[POLICY_URL] = policy()
    await w.get('[data-testid="gps-policy-retry"]').trigger('click')
    await flushPromises()
    expect(w.find('[data-testid="gps-policy-error"]').exists()).toBe(false)
    expect(w.get('[data-testid="gps-saved-accuracy"]').text()).toBe('5 m')
  })

  it('client validation follows `limits` and sends nothing when a value is out of range', async () => {
    const { put } = api({ [POLICY_URL]: policy(), [RTK_URL]: RTK })
    const w = await mountPanel()
    await w.get('[data-testid="gps-input-max_accuracy_m"]').setValue('31')
    await w.get('[data-testid="gps-input-max_fix_age_s"]').setValue('soon')
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(put).not.toHaveBeenCalled()
    const acc = w.get('#gps-max-accuracy-m')
    expect(acc.attributes('aria-invalid')).toBe('true')
    expect(acc.attributes('aria-describedby')).toContain('gps-max-accuracy-m-error')
    expect(w.get('[data-testid="gps-error-max_accuracy_m"]').text()).toBe(
      'Enter a number from 0.2 to 30 m.'
    )
    expect(w.get('[data-testid="gps-error-max_fix_age_s"]').text()).toBe(
      'Enter a number from 2 to 90 s.'
    )
  })

  it('a backend 422 appears beside the field it names', async () => {
    const { put } = api({ [POLICY_URL]: policy(), [RTK_URL]: RTK })
    put.mockRejectedValueOnce({
      response: {
        status: 422,
        data: {
          detail: 'max_fix_age_s must be a number from 1.0 to 120.0 s.',
          errors: [
            {
              field: 'max_fix_age_s',
              message: 'max_fix_age_s must be a number from 1.0 to 120.0 s.',
            },
          ],
        },
      },
    })
    const w = await mountPanel()
    await w.get('[data-testid="gps-input-max_fix_age_s"]').setValue('12')
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(w.get('[data-testid="gps-error-max_fix_age_s"]').text()).toBe(
      'max_fix_age_s must be a number from 1.0 to 120.0 s.'
    )
    expect(w.get('#gps-max-fix-age-s').attributes('aria-invalid')).toBe('true')
    expect(w.find('[data-testid="gps-error-max_accuracy_m"]').exists()).toBe(false)
    expect(w.get('[data-testid="gps-policy-save-error"]').text()).toContain('marked above')
  })

  it('save sends the three keys as numbers, then shows what the backend re-read', async () => {
    let saved = policy()
    const { put, get } = api({ [POLICY_URL]: () => saved, [RTK_URL]: RTK })
    put.mockImplementationOnce(async (_url: string, body: any) => {
      // The backend rounds nothing, but it is the authority: show its answer, not the draft.
      saved = policy({ ...body, max_accuracy_m: 2.5, updated_at: '2026-11-22T10:00:00+00:00' })
      return { data: saved }
    })
    const w = await mountPanel()
    await w.get('[data-testid="gps-input-max_accuracy_m"]').setValue('2.4')
    await w.get('#gps-enabled').setValue(false)
    await w.get('form').trigger('submit')
    await flushPromises()
    expect(put).toHaveBeenCalledWith(POLICY_URL, {
      enabled: false,
      max_accuracy_m: 2.4,
      max_fix_age_s: 10,
    })
    expect(get.mock.calls.filter((c) => c[0] === POLICY_URL)).toHaveLength(2)
    expect(w.get('[data-testid="gps-saved-accuracy"]').text()).toBe('2.5 m')
    expect(w.get('[data-testid="gps-saved-enabled"]').text()).toContain('Off')
    expect(w.get('[data-testid="gps-policy-saved"]').text()).toContain('2.5 m')
    expect(w.get('[data-testid="gps-saved-at"]').text()).not.toContain('defaults')
  })

  it('says the policy is in force only when it is on and was saved', async () => {
    const answers: Record<string, unknown> = {
      [POLICY_URL]: policy({ updated_at: '2026-12-07T09:00:00+00:00' }),
      [RTK_URL]: RTK,
    }
    api(answers)
    const on = await mountPanel()
    expect(on.get('[data-testid="gps-policy-state"]').text()).toContain('In force')
    expect(on.get('[data-testid="gps-policy-state"]').attributes('data-tone')).toBe('signal')
    expect(on.get('[data-testid="gps-saved-enabled"]').text()).toBe(
      'On: the mission fix gate uses these values'
    )

    answers[POLICY_URL] = policy({ enabled: false, updated_at: '2026-12-07T09:00:00+00:00' })
    const off = await mountPanel()
    expect(off.get('[data-testid="gps-policy-state"]').text()).toContain('Off: config limits')
    expect(off.get('[data-testid="gps-policy-state"]').attributes('data-tone')).toBe('warn')
    expect(off.get('[data-testid="gps-saved-enabled"]').text()).toBe(
      'Off: the gate uses config/limits.yaml'
    )
  })

  it('marks the receiver reading as simulated when the data is simulated, and says when it is not known', async () => {
    api({ [POLICY_URL]: policy(), [RTK_URL]: RTK })
    const unknown = await mountPanel()
    expect(unknown.find('[data-testid="gps-rtk-sim"]').exists()).toBe(false)
    expect(unknown.get('[data-testid="gps-rtk-mode-unknown"]').text()).toContain('Not known')
    expect(unknown.get('[data-testid="gps-rtk-status"]').text()).toBe('RTK_FIXED')
    expect(unknown.get('[data-testid="gps-rtk-accuracy"]').text()).toBe('0.02 m')

    useSystemStore().dataMode = 'sim'
    const sim = await mountPanel()
    expect(sim.get('[data-testid="gps-rtk-sim"]').text()).toContain('Simulated')
    expect(sim.find('[data-testid="gps-rtk-mode-unknown"]').exists()).toBe(false)
  })

  it('without the schema the applies label says it is not known', async () => {
    api({ [POLICY_URL]: policy(), [RTK_URL]: RTK })
    const w = await mountPanel('failed')
    expect(w.get('#gps-max-accuracy-m-applies').text()).toContain('not known')
  })
})
