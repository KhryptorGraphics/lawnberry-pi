import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import ReturnHomeCard from '@/components/mission/ReturnHomeCard.vue'
import * as api from '@/services/api'
import { useConfirmStore } from '@/stores/confirm'
import { useTractorStore } from '@/stores/tractor'
import type { AutonomyResult, NavigationStatus, ReturnHomeRun, TractorState } from '@/types/control'
import { makeTractorState } from './helpers/tractorFixtures'

const status = vi.mocked(api.getNavigationStatus)
const returnToHome = vi.mocked(api.returnToHome)
const stopAutonomous = vi.mocked(api.stopAutonomous)

const nav = (state: ReturnHomeRun['state'], detail: string | null = null): NavigationStatus => ({
  mode: state === 'returning' ? 'return_home' : 'idle',
  active: state === 'returning',
  mission_id: null,
  mission_status: null,
  completion_percentage: 0,
  return_home: { state, detail, leg: 1, legs: 3, ended_at: null },
})

let wrapper: VueWrapper
const find = (id: string) => wrapper.find(`[data-testid="${id}"]`)
const disabled = (id: string) => (find(id).element as HTMLButtonElement).disabled

async function show(state: NavigationStatus, tractor: Partial<TractorState> = {}) {
  status.mockResolvedValue(state)
  useTractorStore().state = makeTractorState({ authorized: true, engine: 'running', engine_running: true, ...tractor })
  wrapper = mount(ReturnHomeCard)
  await flushPromises()
}

async function press(id: string) {
  await find(id).trigger('click')
  await flushPromises()
}

describe('ReturnHomeCard', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    setActivePinia(createPinia())
  })
  afterEach(() => {
    wrapper?.unmount()
    vi.useRealTimers()
  })

  it('asks first, then starts, follows the way and says that Home is reached', async () => {
    await show(nav('none'))
    returnToHome.mockResolvedValue({ status: 'returning' })
    await press('return-home-start')
    expect(returnToHome).not.toHaveBeenCalled()
    status.mockResolvedValue(nav('returning', 'Driving to Home, blade off: leg 1 of 3.'))
    useConfirmStore().confirm()
    await flushPromises()
    expect(returnToHome).toHaveBeenCalledOnce()
    expect(find('return-home-state').text()).toContain('leg 1 of 3')
    expect(disabled('return-home-start')).toBe(true)

    status.mockResolvedValue(nav('arrived', 'Home is reached. The mower has stopped, blade off.'))
    await vi.advanceTimersByTimeAsync(2000)
    expect(find('return-home-state').text()).toContain('Home is reached')
    expect(disabled('return-home-stop')).toBe(true)
  })

  it('does nothing when the operator declines', async () => {
    await show(nav('none'))
    await press('return-home-start')
    useConfirmStore().cancel()
    await flushPromises()
    expect(returnToHome).not.toHaveBeenCalled()
    expect(disabled('return-home-start')).toBe(false)
  })

  it.each([
    ['a refusal', () => Promise.resolve({ status: 'rejected', detail: 'Cannot return to base: no Home is saved on the map.' }), 'no Home is saved'],
    ['a 409', () => Promise.reject({ response: { status: 409, data: { detail: 'mission m1 is driving - stop it first.' } } }), 'mission m1 is driving'],
  ])("shows the mower's own words for %s", async (_what, answer, words) => {
    await show(nav('none'))
    returnToHome.mockImplementation(answer as () => Promise<AutonomyResult>)
    await press('return-home-start')
    useConfirmStore().confirm()
    await flushPromises()
    expect(find('return-home-error').text()).toContain(words)
    await vi.advanceTimersByTimeAsync(5000)
    expect(find('return-home-error').text()).toContain(words) // the next status read does not wipe it
  })

  it('stops a running return', async () => {
    await show(nav('returning', 'Driving to Home, blade off: leg 1 of 3.'))
    stopAutonomous.mockResolvedValue({ status: 'stopped' })
    status.mockResolvedValue(nav('stopped', 'stopped by the operator'))
    await press('return-home-stop')
    expect(stopAutonomous).toHaveBeenCalledOnce()
    expect(find('return-home-state').text()).toContain('stopped by the operator')
  })

  it('withdraws the last state and keeps Stop usable when the mower does not answer', async () => {
    await show(nav('returning', 'Driving to Home, blade off: leg 1 of 3.'))
    status.mockRejectedValue(new Error('Network Error'))
    await vi.advanceTimersByTimeAsync(2000)
    expect(find('return-home-state').exists()).toBe(false)
    expect(find('return-home-error').text()).toContain('no answer from the mower')
    expect(disabled('return-home-stop')).toBe(false)
  })

  const hold = (run: 'mission' | 'return_home') => ({
    run,
    cause: 'obstacle' as const,
    detail: 'Obstacle 0.30 m ahead, so the mower waits.',
    distance_m: 0.3,
    sensors: [],
    since: '2026-12-24T10:31:00Z',
  })

  it('says why the return stands and since when, and drops it when the mower goes on', async () => {
    const leg = 'Driving to Home, blade off: leg 1 of 3.'
    await show({ ...nav('returning', leg), obstacle_hold: hold('return_home') })
    const note = find('return-home-hold').text()
    expect(note).toContain('Standing still, not finished')
    expect(note).toContain('Obstacle 0.30 m ahead')
    expect(note).toContain(`Since ${new Date('2026-12-24T10:31:00Z').toLocaleTimeString()}`)
    expect(find('return-home-state').text()).toContain('Returning')
    // It stands: the line above must not claim that it drives.
    expect(find('return-home-state').text()).not.toContain('Driving')
    expect(find('return-home-state').text()).toContain('Returning. Leg 1 of 3, blade off.')

    status.mockResolvedValue({ ...nav('returning', leg), obstacle_hold: null })
    await vi.advanceTimersByTimeAsync(2000)
    expect(find('return-home-hold').exists()).toBe(false)
    expect(find('return-home-state').text()).toContain(leg)
  })

  it("does not put a mission's hold on the return", async () => {
    await show({ ...nav('arrived', 'Home is reached.'), obstacle_hold: hold('mission') })
    expect(find('return-home-hold').exists()).toBe(false)
  })

  it('cannot be started while the E-stop is latched', async () => {
    await show(nav('none'), { emergency_stop_active: true })
    expect(disabled('return-home-start')).toBe(true)
    expect(find('return-home-why').text()).toContain('Emergency stop active')
  })
})
