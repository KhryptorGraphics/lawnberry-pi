// The interlock list is derived on the client from TractorState, with the same
// rules and deadband as backend/src/services/tractor_service.py. Every unmet
// row shows, not just the first the backend would have refused with.
import { describe, expect, it } from 'vitest'
import { deriveInterlocks, unmet, CLEAR_BLOCKER_WORDS } from '@/utils/tractorInterlocks'
import { makeTractorState } from './helpers/tractorFixtures'

const ids = (rows: ReturnType<typeof deriveInterlocks>, blocks: Parameters<typeof unmet>[1]) =>
  unmet(rows, blocks).map((r) => r.id)

describe('deriveInterlocks', () => {
  it('reports every row as unknown, never as met, before the state is loaded', () => {
    const rows = deriveInterlocks(null)
    expect(rows.every((r) => r.ok === null)).toBe(true)
    expect(unmet(rows, 'start')).toEqual([])
  })

  it('lists ALL the unmet start interlocks, not only the first', () => {
    const rows = deriveInterlocks(
      makeTractorState({ authorized: false, left_lever: 0.4, right_lever: -0.2, blade_engaged: true })
    )
    expect(ids(rows, 'start')).toEqual(['authorised', 'levers-neutral', 'blade-off'])
    const levers = rows.find((r) => r.id === 'levers-neutral')!
    expect(levers.why).toContain('Left lever is forward (0.40)')
    expect(levers.why).toContain('Right lever is back (-0.20)')
  })

  it('treats exactly the backend deadband as neutral', () => {
    const at = deriveInterlocks(makeTractorState({ authorized: true, left_lever: 0.05 }))
    const over = deriveInterlocks(makeTractorState({ authorized: true, left_lever: 0.06 }))
    expect(ids(at, 'start')).toEqual([])
    expect(ids(over, 'start')).toEqual(['levers-neutral'])
  })

  it('blocks everything when disabled in config or latched', () => {
    const rows = deriveInterlocks(makeTractorState({ enabled: false, emergency_stop_active: true, authorized: true }))
    expect(ids(rows, 'drive')).toEqual(['platform', 'estop'])
    expect(ids(rows, 'start')).toEqual(['platform', 'estop'])
  })

  it('blocks the blade on engine not running and on reverse, and says why in plain words', () => {
    const rows = deriveInterlocks(
      makeTractorState({ authorized: true, engine_running: false, reversing: true, left_lever: -0.5, right_lever: -0.5 })
    )
    expect(ids(rows, 'blade')).toEqual(['engine-running', 'not-reversing'])
    expect(rows.find((r) => r.id === 'engine-running')!.why).toContain('no engine-run sensor')
  })

  it('takes tilt and obstacle from the safety chain and only they block the E-stop clear', () => {
    const rows = deriveInterlocks(makeTractorState({ authorized: true }), { tilt: true, obstacle: false })
    expect(ids(rows, 'clear')).toEqual(['tilt'])
    expect(rows.find((r) => r.id === 'obstacle')!.ok).toBe(true)
  })

  it('leaves tilt and obstacle unknown until the safety chain has been read', () => {
    const rows = deriveInterlocks(makeTractorState())
    expect(rows.find((r) => r.id === 'tilt')!.ok).toBeNull()
  })

  it('has plain words for every name a 409 clear refusal can carry', () => {
    expect(Object.keys(CLEAR_BLOCKER_WORDS).sort()).toEqual(
      ['interlock_state_unavailable', 'obstacle_detected', 'tilt_detected'].sort()
    )
  })
})

// Plan 06 section 12: the backend's own sentences for an unassigned relay pin and a missing
// I2C bus reach the operator as sent, and block what the backend says they block.
describe('interlocksFromBackend: wiring reasons', () => {
  it('relay_pins and servo_bus keep the backend detail and their blocks', async () => {
    const { interlocksFromBackend, unmet } = await import('@/utils/tractorInterlocks')
    const rows = interlocksFromBackend([
      { id: 'relay_pins', label: 'Relay pins assigned', state: 'unmet', blocks: ['starter', 'blade_on'], detail: 'starter relay pin not assigned — see docs/tractor-platform.md open decisions' },
      { id: 'servo_bus', label: 'Servo bus present', state: 'unmet', blocks: ['levers', 'throttle'], detail: 'I2C bus 1 is not enabled on this computer: the servo board cannot be reached, so lever and throttle commands are refused' },
      { id: 'relay_pins_sim', label: 'Relay pins assigned', state: 'inactive', blocks: [], detail: 'starter, blade relay pins not assigned (simulation)' },
    ] as any)
    expect(rows[0]).toMatchObject({ ok: false, why: expect.stringContaining('starter relay pin not assigned') })
    expect(rows[1]).toMatchObject({ ok: false, why: expect.stringContaining('I2C bus 1 is not enabled') })
    expect(rows[2]).toMatchObject({ ok: null, inactive: true })
    expect(unmet(rows, 'start').map((r) => r.id)).toContain('relay_pins')
    expect(unmet(rows, 'drive').map((r) => r.id)).toContain('servo_bus')
  })
})
