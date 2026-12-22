// Owner ruling R17: the "Attest area clear" control and the `attested` gate row on Manual Control.
// The sentence is the backend's (GET /api/v2/tractor/attest); the control shows it with N, takes
// the typed distance and posts both back. A refusal is shown in the backend's words.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import AttestationControl from '@/components/tractor/AttestationControl.vue'
import TractorControlView from '@/views/TractorControlView.vue'
import apiClient from '@/services/api'
import * as api from '@/services/api'
import type { AttestationInfo, TractorInterlockItem } from '@/types/control'
import { interlocksFromBackend, unmet } from '@/utils/tractorInterlocks'
import { makeTractorState, withAdditions } from './helpers/tractorFixtures'

const SENTENCE =
  'I confirm nobody is on the seat, and nobody is within 5 m of the mower or in line with the deck discharge. I can see the mower and reach the E-STOP control.'
const NOT_SET =
  'attestation distance not set: config/limits.yaml attestation_clear_distance_m is null until the owner gives the clear distance N, so no attestation can be given and blade-on and every autonomous start are refused'

function served(overrides: Partial<AttestationInfo> = {}): AttestationInfo {
  return {
    sentence: SENTENCE,
    wording_version: 1,
    required_distance_m: 5,
    valid_for_s: 60,
    cannot_attest: null,
    armed: true,
    attested: false,
    attestation_expires_in_s: null,
    attestation_distance_m: null,
    attestation_in_use_by: null,
    detail: 'operator attestation required',
    ...overrides,
  }
}

const attestedRow = (detail: string): TractorInterlockItem => ({
  id: 'attested',
  label: 'Operator attestation',
  state: 'unmet',
  met: false,
  blocks: ['blade_on'],
  detail,
})

let wrapper: VueWrapper | null = null
const get = (id: string) => wrapper!.get(`[data-testid="${id}"]`)
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()

function mountControl(state = makeTractorState({ authorized: true })) {
  wrapper = mount(AttestationControl, { props: { state }, attachTo: document.body })
  return wrapper
}

describe('Attest area clear', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
  })

  it('shows the backend’s sentence with N and posts it with the distance the operator typed', async () => {
    vi.mocked(api.getAttestation).mockResolvedValue(served())
    vi.mocked(api.postAttestation).mockResolvedValue({
      status: 'attested',
      attestation_id: 1,
      distance_m: 5,
      wording_version: 1,
      expires_in_s: 60,
      detail: 'attested',
    })
    mountControl()
    await get('attest-open').trigger('click')
    await flushPromises()
    expect(get('attest-sentence').text()).toBe(SENTENCE)
    expect(get('attest-dialog').text()).toContain('(5 m)')
    expect(get('attest-dialog').attributes('role')).toBe('dialog')
    expect(get('attest-confirm').attributes('disabled')).toBeDefined()
    await get('attest-distance').setValue('4')
    expect(get('attest-confirm').attributes('disabled')).toBeDefined()
    await get('attest-distance').setValue('5')
    expect(get('attest-confirm').attributes('disabled')).toBeUndefined()
    await get('attest-confirm').trigger('click')
    await flushPromises()
    expect(api.postAttestation).toHaveBeenCalledWith(SENTENCE, 5)
    expect(wrapper!.emitted('attested')).toHaveLength(1)
    expect(has('attest-dialog')).toBe(false)
  })

  it('with the distance not set it says so and opens nothing to confirm', async () => {
    vi.mocked(api.getAttestation).mockResolvedValue(
      served({ sentence: null, required_distance_m: null, cannot_attest: NOT_SET })
    )
    mountControl()
    await get('attest-open').trigger('click')
    await flushPromises()
    expect(get('attest-refusal').text()).toContain('attestation distance not set')
    expect(has('attest-dialog')).toBe(false)
    expect(api.postAttestation).not.toHaveBeenCalled()
  })

  it('shows the mower’s refusal inside the dialog and keeps it open', async () => {
    vi.mocked(api.getAttestation).mockResolvedValue(served())
    vi.mocked(api.postAttestation).mockRejectedValue({
      isAxiosError: true,
      response: { status: 409, data: { detail: 'the sentence is not the current wording (version 1): fetch it again and confirm that' } },
    })
    mountControl()
    await get('attest-open').trigger('click')
    await flushPromises()
    await get('attest-distance').setValue('5')
    await get('attest-confirm').trigger('click')
    await flushPromises()
    expect(get('attest-dialog-refusal').text()).toContain('not the current wording')
    expect(has('attest-dialog')).toBe(true)
    expect(wrapper!.emitted('attested')).toBeUndefined()
  })

  it('says what is in force: the time left, or the run that holds it', () => {
    mountControl(makeTractorState({ attested: true, attestation_distance_m: 5, attestation_expires_in_s: 42.3 }))
    expect(get('attestation-state').text()).toBe('ATTESTED')
    expect(get('attestation-status').text()).toContain('for 5 m: 43 s left')
    wrapper!.unmount()
    mountControl(makeTractorState({ attested: true, attestation_distance_m: 5, attestation_in_use_by: 'mission' }))
    expect(get('attestation-state').text()).toBe('IN USE')
    expect(get('attestation-status').text()).toContain('in use by a mission')
  })

  it('cannot be opened while the E-stop is latched', () => {
    mountControl(makeTractorState({ emergency_stop_active: true }))
    expect(get('attest-open').attributes('disabled')).toBeDefined()
    expect(get('attest-lock').text()).toContain('E-stop latched')
  })
})

describe('the attested gate row', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    localStorage.clear()
  })
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
    ;(globalThis as unknown as { __wsMockInstances: unknown[] }).__wsMockInstances.length = 0
  })

  it('blocks the blade, in the backend’s words', () => {
    const rows = interlocksFromBackend([attestedRow(NOT_SET)])
    expect(rows[0]).toMatchObject({ id: 'attested', ok: false, blocks: ['blade'] })
    expect(unmet(rows, 'blade').map((r) => r.why)).toEqual([NOT_SET])
  })

  it('Manual Control lists it with "attestation distance not set" as what keeps the blade off', async () => {
    const state = withAdditions()
    state.interlocks = [...state.interlocks!, attestedRow(NOT_SET)]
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
    expect(get('interlock-attested').attributes('data-state')).toBe('unmet')
    expect(get('interlock-attested').text()).toContain('attestation distance not set')
    expect(get('blade-blockers').text()).toContain('attestation distance not set')
    expect(has('attestation')).toBe(true)
  })
})
