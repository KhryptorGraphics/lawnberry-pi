/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// The Manual Control page when the backend sends its state additions
// (06-backend-state-additions.md): its own interlock list (three states, not two), the engine
// mark without the claim, the tilt block and the starter limits. Without the fields the page
// falls back to what it derived before; TractorControlView.spec.ts covers that path.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import TractorControlView from '@/views/TractorControlView.vue'
import apiClient from '@/services/api'
import * as api from '@/services/api'
import type { TractorState } from '@/types/control'
import { interlocksFromBackend } from '@/utils/tractorInterlocks'
import { makeTractorState, withAdditions } from './helpers/tractorFixtures'

let wrapper: VueWrapper | null = null

async function mountView(state: TractorState) {
  vi.mocked(api.getTractorState).mockResolvedValue(state)
  vi.mocked(api.getSafetyStatus).mockResolvedValue({
    battery_percentage: 0,
    navigation_state: 'idle',
    safety_status: { emergency_stop_active: false, tilt_detected: false, obstacle_detected: false, blade_safety_ok: true, safety_interlocks: [] },
    motor_status: 'idle',
    last_updated: new Date().toISOString(),
  })
  apiClient.get.mockResolvedValue({ data: {} })
  wrapper = mount(TractorControlView, { attachTo: document.body })
  await flushPromises()
  return wrapper
}
const byId = (id: string) => wrapper!.get(`[data-testid="${id}"]`)
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()
const text = (id: string) => byId(id).text()

describe('Manual Control with the backend state additions', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    localStorage.clear()
  })
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
    ;((globalThis as any).__wsMockInstances as Array<unknown>).length = 0
  })

  describe('interlocks: the backend’s own list replaces the derived one', () => {
    it('shows the backend’s ids, labels and words, in three states', async () => {
      await mountView(withAdditions())
      expect(byId('interlock-engine_running').attributes('data-state')).toBe('unmet')
      expect(text('interlock-engine_running')).toContain('engine must be running to engage blade')
      expect(text('interlock-engine_running')).toContain('Blocks: engaging the blade')
      expect(byId('interlock-tilt').attributes('data-state')).toBe('inactive')
      expect(text('interlock-tilt')).toContain('Inactive')
      expect(text('interlock-tilt')).toContain('stops nothing')
      expect(has('interlock-estop_clear')).toBe(true) // met rows are folded but present
      expect(has('interlock-estop')).toBe(false) // the derived list's id is not used
      expect(text('interlocks-source')).toContain("the mower's own list")
    })

    it('inactive is a warning, never a pass: the badge says so', async () => {
      await mountView(withAdditions({ interlocks: withAdditions().interlocks!.filter((i) => i.state !== 'unmet') }))
      expect(text('interlock-count')).toBe('1 INACTIVE')
      expect(byId('interlock-count').classes()).toContain('badge-warn')
    })

    it('an unmet one wins the badge', async () => {
      await mountView(withAdditions())
      expect(text('interlock-count')).toBe('1 NOT MET')
    })

    it('without the field it falls back to the derived list and says so', async () => {
      await mountView(makeTractorState({ authorized: true }))
      expect(has('interlock-estop')).toBe(true)
      expect(text('interlocks-source')).toContain('worked out here')
    })

    it('maps the backend’s command names to what each blocks, and inactive gates nothing', () => {
      const rows = interlocksFromBackend(withAdditions().interlocks!)
      const byRow = Object.fromEntries(rows.map((r) => [r.id, r]))
      expect(byRow.estop_clear.blocks).toEqual(['drive', 'blade', 'start'])
      expect(byRow.authorized.blocks).toEqual(['blade', 'start'])
      expect(byRow.tilt).toMatchObject({ ok: null, inactive: true, blocks: [] })
      expect(byRow.engine_running).toMatchObject({ ok: false })
    })
  })

  describe('engine', () => {
    it('off, cranking and assumed running, never "running" as a fact', async () => {
      await mountView(withAdditions({ engine: 'running', engine_running: true, engine_state: 'assumed_running' }))
      expect(text('fact-engine')).toBe('assumed running, no engine sensor')
      expect(text('engine-kill-missing')).toContain('Nothing can stop the engine from software')
      wrapper!.unmount()
      await mountView(withAdditions({ engine: 'off', engine_state: 'off' }))
      expect(text('fact-engine')).toBe('off')
    })
  })

  describe('tilt', () => {
    it('the backend says protection is not active: a persistent warning in its words, and no invented 0.0', async () => {
      await mountView(withAdditions())
      expect(byId('tilt-warning').attributes('data-state')).toBe('backend')
      expect(text('tilt-warning')).toContain('Tilt protection is not active on this hardware')
      expect(text('tilt-warning')).toContain('Tilt sensor not reading')
      expect(text('tilt-roll')).toBe('no reading')
      expect(text('tilt-pitch')).toBe('no reading')
      expect(text('tilt-limit')).toBe('30°')
      expect(text('tilt-source')).toBe('unavailable')
      expect(text('tilt-protection')).toBe('NOT ACTIVE')
    })

    it('a real reading with protection active: no warning, the roll and pitch are the backend’s', async () => {
      await mountView(
        withAdditions({
          tilt: { source: 'real', roll_deg: 4, pitch_deg: -2.5, limit_deg: 30, age_s: 0.01, tilt_protection_active: true, detail: null },
          tilt_protection_active: true,
        })
      )
      expect(has('tilt-warning')).toBe(false)
      expect(text('tilt-roll')).toBe('4.0°')
      expect(text('tilt-pitch')).toBe('-2.5°')
      expect(text('tilt-protection')).toBe('active')
    })

    it('the warning has no animation and cannot be dismissed', async () => {
      await mountView(withAdditions())
      const warning = byId('tilt-warning')
      expect(warning.find('button').exists()).toBe(false)
      expect(warning.attributes('style') ?? '').not.toContain('animation')
    })
  })

  describe('starter', () => {
    it('shows the maximum crank, the rest and what a tap is, from the state', async () => {
      await mountView(withAdditions())
      expect(text('starter-limits')).toBe(
        'Starter: max crank 5.0 s, 10.0 s rest between cranks, a release under 0.5 s is a tap and does not mark the engine running.'
      )
    })

    it('and the rest that is running now', async () => {
      await mountView(withAdditions({ rest_remaining_s: 7 }))
      expect(text('starter-limits')).toContain('Resting now: 7.0 s left.')
    })

    it('says nothing when the backend does not send the limits', async () => {
      await mountView(makeTractorState())
      expect(has('starter-limits')).toBe(false)
    })
  })
})
