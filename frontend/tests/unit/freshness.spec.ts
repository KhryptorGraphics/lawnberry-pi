import { describe, it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import StatusBar from '@/components/shell/StatusBar.vue'
import { STALE_AFTER_MS, formatAge, telemetryFreshness } from '@/utils/freshness'

const T0 = 1_000_000

describe('telemetryFreshness', () => {
  it('is "none" before any message has arrived', () => {
    expect(telemetryFreshness(null, T0, true)).toEqual({ state: 'none', ageMs: null, label: 'no data' })
  })

  it('is live up to and including the 2 s threshold', () => {
    expect(telemetryFreshness(T0, T0 + 400, true).state).toBe('live')
    expect(telemetryFreshness(T0, T0 + STALE_AFTER_MS, true).state).toBe('live')
  })

  it('turns stale just past the threshold and reports the age', () => {
    const f = telemetryFreshness(T0, T0 + STALE_AFTER_MS + 1, true)
    expect(f.state).toBe('stale')
    expect(f.ageMs).toBe(STALE_AFTER_MS + 1)
    expect(f.label).toBe('2.0 s')
  })

  it('is stale at once when the link is down, however recent the last message', () => {
    expect(telemetryFreshness(T0, T0 + 100, false).state).toBe('stale')
  })

  it('never reports a negative age when the clocks disagree', () => {
    expect(telemetryFreshness(T0, T0 - 5000, true).ageMs).toBe(0)
  })

  it('formats ages for a glance', () => {
    expect(formatAge(400)).toBe('0.4 s')
    expect(formatAge(12_300)).toBe('12 s')
    expect(formatAge(185_000)).toBe('3 min')
    expect(formatAge(7_200_000)).toBe('2 h')
  })
})

describe('StatusBar', () => {
  const base = {
    connection: 'connected' as const,
    dataMode: 'real' as const,
    estopLatched: false,
    freshness: telemetryFreshness(T0, T0 + 300, true),
  }
  const text = (props: Record<string, unknown>, id: string) =>
    mount(StatusBar, { props: { ...base, ...props } }).find(`[data-testid="${id}"]`)

  it('shows live telemetry with its age', () => {
    const pill = text({}, 'status-freshness')
    expect(pill.text()).toContain('0.3 s')
    expect(pill.classes()).not.toContain('pill--stale')
  })

  it('marks stale telemetry as stale, with its age', () => {
    const pill = text({ freshness: telemetryFreshness(T0, T0 + 12_000, true) }, 'status-freshness')
    expect(pill.text()).toContain('Stale')
    expect(pill.text()).toMatch(/12 s\s+old/)
    expect(pill.classes()).toContain('pill--stale')
  })

  it('never renders an unknown data mode as real hardware', () => {
    const unknown = text({ dataMode: 'unknown' }, 'status-mode')
    expect(unknown.text()).toContain('Unknown')
    expect(unknown.text()).not.toContain('Real')
    expect(text({ dataMode: 'sim' }, 'status-mode').classes()).toContain('pill--sim')
    expect(text({ dataMode: 'real' }, 'status-mode').text()).toContain('Real hardware')
  })

  it('shows the E-stop latch, and "Unknown" when it is not known', () => {
    expect(text({ estopLatched: true }, 'status-estop').text()).toContain('Latched')
    expect(text({ estopLatched: false }, 'status-estop').text()).toContain('Clear')
    expect(text({ estopLatched: null }, 'status-estop').text()).toContain('Unknown')
  })

  it('reports the link going down', () => {
    expect(text({ connection: 'disconnected' }, 'status-link').text()).toContain('Down')
  })
})
