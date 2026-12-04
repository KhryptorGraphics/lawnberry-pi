// Fix freshness and heading with its source or reason (plan 06 section 13).
import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'
import PositionTrust from '@/components/ui/PositionTrust.vue'

const base = { latitude: 37.1, longitude: -122.1, accuracy: 0.02, rtk_status: 'RTK_FIXED' }
const show = (position: Record<string, unknown> | null) => mount(PositionTrust, { props: { position } })
const t = (w: ReturnType<typeof show>, id: string) => w.get(`[data-testid="${id}"]`).text()

describe('PositionTrust', () => {
  it('a fresh fix and a heading show the age, the source and the uncertainty', () => {
    const w = show({ ...base, fix_state: 'fresh', age_s: 0.24, stale: false, heading: 91.6, heading_source: 'gps_course', heading_uncertainty_deg: 3.2, heading_reason: null })
    expect(t(w, 'position-fix')).toBe('Fix fresh, 0.2 s old')
    expect(t(w, 'position-heading')).toBe('Heading 92° from GPS course, ±3°')
  })

  it('no heading: the backend reason is shown as sent, with what to do', () => {
    const reason = 'No heading: no GPS track yet. Drive the mower forward a few metres in a straight line by hand; GPS then gives its direction of travel.'
    const w = show({ ...base, fix_state: 'fresh', age_s: 0.1, stale: false, heading: null, heading_source: 'none', heading_reason: reason })
    expect(t(w, 'position-heading')).toContain('Not available')
    expect(t(w, 'position-heading')).toContain(reason)
    expect(w.get('[role="status"]').text()).toContain('Heading not available')
  })

  it('no heading and no reason: says so and still tells the owner what to do', () => {
    const w = show({ fix_state: 'fresh', age_s: 0, heading: null, heading_source: 'none', heading_reason: null })
    expect(t(w, 'position-heading')).toContain('gives no reason')
    expect(t(w, 'position-heading')).toContain('Drive the mower forward a few metres')
  })

  it('a stale fix is a missing position, with its age', () => {
    const w = show({ fix_state: 'stale', age_s: 7.31, stale: true, heading: null, heading_source: 'none', heading_reason: 'x' })
    expect(t(w, 'position-fix')).toContain('Not available')
    expect(t(w, 'position-fix')).toContain('7.3 s old')
    expect(t(w, 'position-fix')).toContain('counts as no position')
  })

  it('unavailable and simulated are each drawn as themselves', () => {
    expect(t(show({ fix_state: 'unavailable', age_s: null, stale: false }), 'position-fix')).toContain('gives no fix')
    const sim = show({ fix_state: 'simulated', age_s: 0, stale: false })
    expect(sim.get('[data-testid="position-fix"]').attributes('data-kind')).toBe('simulated')
  })

  it('a value of 0 is a heading, and a heading whose source is none is not', () => {
    expect(t(show({ heading: 0, heading_source: 'imu_fused' }), 'position-heading')).toContain('0° from GPS course held by the IMU')
    expect(t(show({ heading: 0, heading_source: 'none', heading_reason: 'stopped' }), 'position-heading')).toContain('stopped')
  })

  it('an older backend with none of the fields draws nothing', () => {
    expect(show(base).find('[data-testid="position-trust"]').exists()).toBe(false)
    expect(show(null).find('[data-testid="position-trust"]').exists()).toBe(false)
  })
})
