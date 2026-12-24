/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// The Controllers page wired to the real stores, with only services/api and
// services/websocket mocked (vitest.setup.ts). One test group per situation of the
// document, then the re-arm flow, the failure states, staleness and the announcements.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import ControllersView from '@/views/ControllersView.vue'
import { useConfirmStore } from '@/stores/confirm'
import * as api from '@/services/api'
import { controllersExample, latchedPeerBack, patched, powerExamples, realOk } from './helpers/controllersFixtures'

let wrapper: VueWrapper | null = null

function wsEmit(topic: string, data: unknown) {
  const instances = (globalThis as any).__wsMockInstances as Array<{ topicCallbacks: Map<string, any[]> }>
  instances.forEach((e) => e.topicCallbacks.get(topic)?.forEach((c) => c.callback(data)))
}

const axiosError = (status: number | null, detail?: string) =>
  status === null ? new Error('Network Error') : { response: { status, data: detail ? { detail } : {}, headers: {} } }

async function mountPage(controllers: unknown, power: unknown = powerExamples()[0]) {
  vi.mocked(api.getControllers).mockResolvedValue(controllers)
  vi.mocked(api.getPowerChannels).mockResolvedValue(power)
  wrapper = mount(ControllersView, { attachTo: document.body })
  await flushPromises()
  return wrapper
}
const byId = (id: string) => wrapper!.get(`[data-testid="${id}"]`)
const has = (id: string) => wrapper!.find(`[data-testid="${id}"]`).exists()
const text = (id: string) => byId(id).text()

describe('ControllersView', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    vi.mocked(api.getSafetyStatus).mockRejectedValue(new Error('offline'))
  })
  afterEach(() => {
    wrapper?.unmount()
    wrapper = null
    ;((globalThis as any).__wsMockInstances as Array<unknown>).length = 0
    vi.useRealTimers()
  })

  describe('SIM, everything healthy', () => {
    it('marks the data simulated and shows a validated, ok link', async () => {
      await mountPage(controllersExample('sim-ok'))
      expect(has('controllers-simulated')).toBe(true)
      expect(text('peer-status')).toContain('OK')
      expect(text('failover-state')).toContain('Peer validated')
      expect(has('rearm-button')).toBe(false)
      expect(has('not-configured')).toBe(false)
    })

    it('draws both controllers, Pi 5 first, and says which one this backend is', async () => {
      await mountPage(controllersExample('sim-ok'))
      const headings = wrapper!.findAll('h2').map((h) => h.text())
      expect(headings.indexOf('Pi 5')).toBeLessThan(headings.indexOf('Libre Alta'))
      expect(text('facts-local')).toContain('Primary, Raspberry Pi 5')
      expect(wrapper!.text()).toContain('This backend')
    })

    it('while nothing would stop, says so with the backend’s reason, and never says the mower was stopped', async () => {
      const reason = 'The mower platform is not enabled (config/tractor.yaml), so nothing is driven.'
      const example = controllersExample('sim-ok')
      await mountPage(patched(example, { failover: { needed_to_act: [reason, ...example.failover.needed_to_act] } }))
      expect(text('authority-note')).toContain('A lost peer stops nothing right now.')
      expect(text('authority-note')).toContain(reason)
      expect(text('authority-note')).toContain('Authority is "observe"')
      expect(wrapper!.text()).toContain('not all of it wired')
      expect(wrapper!.text()).toContain('The backup never takes over driving')
      expect(text('not-detected')).toContain('a controller that hangs while it still sends heartbeats')
      expect(wrapper!.text()).not.toMatch(/the mower was stopped/i)
    })

    it('says that a lost peer stops the mower when the backend is set to do so', async () => {
      const acting = patched(realOk(), { authority: 'stop' })
      await mountPage(acting)
      expect(text('authority-note')).toContain('A lost peer stops the mower.')
      expect(wrapper!.text()).toContain('Failover state (stops the mower)')
      expect(wrapper!.text()).not.toContain('stops nothing')
    })

    it('shows the thresholds from the payload, and the reported age as reported', async () => {
      await mountPage(controllersExample('sim-ok'))
      expect(text('thresholds')).toBe('sent every 200 ms, late at 400 ms, lost at 600 ms')
      expect(text('last-heard')).toContain('0 ms')
      expect(wrapper!.get('[role="meter"]').attributes('aria-valuetext')).toBe('0 ms, peer OK')
    })

    it('relays are commanded versus contact, with the backend’s reason, never a bare on', async () => {
      await mountPage(controllersExample('sim-ok'))
      expect(text('relay-local-pto')).toContain('Not configured')
      expect(text('relay-local-pto')).toContain('No read-back')
      expect(text('relay-local-pto')).toContain('The tractor platform is disabled')
      expect(text('relay-local-engine_stop')).toContain('Not wired')
      expect(text('relay-peer-pto')).toContain('Command unknown')
    })
  })

  describe('nothing configured (the default on real hardware)', () => {
    it('says so and lists exactly what the payload says is missing', async () => {
      const unconfigured = controllersExample('unconfigured')
      await mountPage(unconfigured)
      expect(text('not-configured')).toContain('Controller link not configured')
      const items = wrapper!.findAll('[data-testid="missing-list"] li').map((li) => li.text().replace(/\s+/g, ' '))
      expect(items).toEqual(unconfigured.heartbeat.missing)
      expect(has('controllers-simulated')).toBe(false)
    })

    it('every named state is its own words: not configured, not running, not wired, unavailable', async () => {
      await mountPage(controllersExample('unconfigured'))
      expect(text('peer-status')).toContain('Not configured')
      expect(text('failover-state')).toContain('Not running')
      expect(text('mux-detail')).toContain('The select line cannot be read')
      expect(text('halow-peer')).toContain('No link report for this controller')
      expect(text('last-heard')).toContain('none received')
      expect(wrapper!.text()).not.toContain('0 ms before the report')
    })

    it('does not tell the owner to restart the backend casually', async () => {
      await mountPage(controllersExample('unconfigured'))
      expect(text('not-configured')).toContain('only with physical access to the mower')
    })

    it('says that the mower platform does not enable without the heartbeat', async () => {
      await mountPage(controllersExample('unconfigured'))
      expect(text('not-configured')).toContain('does not enable until they are set')
    })
  })

  describe('HaLow link', () => {
    it('shows this controller’s link from the backend and says why the peer’s is absent', async () => {
      const status = controllersExample('unconfigured')
      await mountPage(status)
      expect(has('halow-unavailable')).toBe(false)
      expect(text('halow-detail')).toContain('not observable from this controller')
      expect(text('halow-local')).toContain('Up')
      expect(text('halow-local')).toContain(String(status.halow.links.local.interface))
      expect(text('halow-local')).toContain('observe only')
      expect(text('halow-local')).toContain('not determined yet')
      expect(text('halow-peer')).toContain('No link report for this controller')
      expect(wrapper!.get('[aria-labelledby="halow-title"]').text()).toContain('This controller up, peer not reported')
    })

    it('a degraded local link is the panel’s verdict, not hidden by the unreported peer', async () => {
      await mountPage(controllersExample('peer-lost'))
      expect(text('halow-local')).toContain('Degraded')
      expect(wrapper!.get('[aria-labelledby="halow-title"]').text()).toContain('Degraded')
    })

    it('no radio on this host is unknown, never down, and nothing is shown as probed', async () => {
      await mountPage(controllersExample('sim-ok'))
      expect(text('halow-local')).toContain('Unknown')
      expect(text('halow-local')).not.toContain('Down')
      expect(text('halow-local')).toContain('no HaLow interface found')
    })

    it('a backend without the link service is unavailable, with the backend’s reason', async () => {
      const status = controllersExample('unconfigured')
      status.halow.state = 'unavailable'
      status.halow.detail = 'The HaLow link service is not running in this backend, so no link is reported.'
      status.halow.links.local = structuredClone(status.halow.links.peer)
      await mountPage(status)
      expect(text('halow-unavailable')).toContain('not running in this backend')
      expect(text('halow-local')).toContain('No link report for this controller')
    })

    it('a backend that predates the recovery fields still renders, and says they are not reported', async () => {
      const status = controllersExample('unconfigured')
      delete status.halow.links.local.recovery_mode
      delete status.halow.links.local.recovery_permitted
      await mountPage(status)
      expect(text('halow-local')).toContain('Up')
      expect(text('halow-recovery-mode')).toContain('not reported')
    })
  })

  describe('peer lost', () => {
    it('is a latched fault with its reason, and offers the re-arm', async () => {
      await mountPage(controllersExample('peer-lost'))
      expect(text('peer-status')).toContain('Lost')
      expect(text('failover-state')).toContain('Fault latched')
      expect(text('latch-reason')).toContain('went silent for longer than the lost threshold')
      expect(text('last-heard')).toContain('2000 ms')
      expect(has('rearm-button')).toBe(true)
    })

    it('a peer that restarted is named as such', async () => {
      await mountPage(patched(latchedPeerBack(), { failover: { reason: 'peer_session_changed' } }))
      expect(text('latch-reason')).toContain('The peer restarted')
    })

    it('a healthy peer with the latch still held shows both facts', async () => {
      await mountPage(latchedPeerBack())
      expect(text('peer-status')).toContain('OK')
      expect(text('failover-state')).toContain('Fault latched')
      expect(text('latched-peer-back')).toContain('The peer is back and the fault is still latched')
    })
  })

  describe('re-arm', () => {
    const rearmButton = () => byId('rearm-button')
    const pending = () => useConfirmStore().pending

    it('asks first, with named buttons, and sends nothing when declined', async () => {
      await mountPage(latchedPeerBack())
      await rearmButton().trigger('click')
      expect(pending()).toMatchObject({ title: 'Clear the latched peer fault?', confirmLabel: 'Clear fault', cancelLabel: 'Keep latched' })
      expect(pending()?.message).toContain('changes nothing on the mower')
      useConfirmStore().cancel()
      await flushPromises()
      expect(api.rearmControllers).not.toHaveBeenCalled()
    })

    it('confirmed: applies the 200 body and says nothing on the mower changed', async () => {
      await mountPage(latchedPeerBack())
      vi.mocked(api.rearmControllers).mockResolvedValue(
        patched(latchedPeerBack(), { failover: { state: 'peer_validated', reason: null, rearm_required: false } })
      )
      await rearmButton().trigger('click')
      useConfirmStore().confirm()
      await flushPromises()
      expect(api.rearmControllers).toHaveBeenCalledTimes(1)
      expect(text('failover-state')).toContain('Peer validated')
      expect(has('rearm-button')).toBe(false)
      expect(text('rearm-message')).toContain('Nothing on the mower changed')
    })

    it('a topic message built before the re-arm and arriving after it does not bring the fault back', async () => {
      await mountPage(latchedPeerBack())
      vi.mocked(api.rearmControllers).mockResolvedValue(
        patched(realOk(), { timestamp: '2026-11-22T12:00:09.300412Z' })
      )
      await rearmButton().trigger('click')
      useConfirmStore().confirm()
      await flushPromises()
      wsEmit('telemetry.controllers', patched(latchedPeerBack(), { timestamp: '2026-11-22T12:00:09.100731Z' }))
      await flushPromises()
      expect(text('failover-state')).toContain('Peer validated')
      expect(text('rearm-message')).toContain('Nothing on the mower changed')
    })

    it('a 409 shows the backend’s reason and the latch stays', async () => {
      await mountPage(controllersExample('peer-lost'))
      const detail = 'Cannot re-arm: the peer controller is still lost or does not hear this one. Last heartbeat 2000 ms ago.'
      vi.mocked(api.rearmControllers).mockRejectedValue(axiosError(409, detail))
      await rearmButton().trigger('click')
      useConfirmStore().confirm()
      await flushPromises()
      expect(text('rearm-message')).toBe(`Not cleared (HTTP 409): ${detail}`)
      expect(byId('rearm-message').attributes('role')).toBe('alert')
      expect(text('failover-state')).toContain('Fault latched')
      expect(has('rearm-button')).toBe(true)
    })

    it('no answer is not confirmed', async () => {
      await mountPage(controllersExample('peer-lost'))
      vi.mocked(api.rearmControllers).mockRejectedValue(axiosError(null))
      await rearmButton().trigger('click')
      useConfirmStore().confirm()
      await flushPromises()
      expect(text('rearm-message')).toContain('not confirmed')
      expect(text('failover-state')).toContain('Fault latched')
    })

    it('explains what re-arm is and is not', async () => {
      await mountPage(latchedPeerBack())
      const note = text('rearm-button') + wrapper!.get('#rearm-note').text()
      expect(note).toContain('Re-arm: clear fault')
      expect(note).toContain('clears the fault shown here. Nothing on the mower changes.')
      expect(note).toContain('Each controller holds its own latch')
      expect(note).not.toMatch(/restart/i)
    })

    it('says that the mower can be authorised again when a lost peer stops it', async () => {
      await mountPage(patched(latchedPeerBack(), { authority: 'stop', failover: { action_taken: 'stopped' } }))
      expect(wrapper!.get('#rearm-note').text()).toContain('lets the mower be authorised again')
      expect(text('authority-note')).toContain('the mower was stopped, every output confirmed')
      await rearmButton().trigger('click')
      expect(pending()?.message).toContain('the mower can be authorised again. Nothing moves by itself.')
    })
  })

  describe('request failures always have a visible state with Retry', () => {
    it('a failed status request', async () => {
      vi.mocked(api.getControllers).mockRejectedValue(axiosError(503, 'link service down'))
      vi.mocked(api.getPowerChannels).mockResolvedValue(powerExamples()[0])
      wrapper = mount(ControllersView, { attachTo: document.body })
      await flushPromises()
      expect(byId('controllers-error').attributes('role')).toBe('alert')
      expect(text('controllers-error')).toContain('link service down')
      expect(text('controllers-error')).toContain('Nothing is shown as ok')
      expect(has('peer-status')).toBe(false)

      vi.mocked(api.getControllers).mockResolvedValue(controllersExample('sim-ok'))
      await byId('controllers-retry').trigger('click')
      await flushPromises()
      expect(has('controllers-error')).toBe(false)
      expect(has('peer-status')).toBe(true)
    })

    it('an empty object is an unreadable answer, not a status', async () => {
      await mountPage({})
      expect(text('controllers-error')).toContain('could not be read')
      expect(has('peer-status')).toBe(false)
    })

    it('a failed power request says so, with Retry, and the rest of the page still works', async () => {
      vi.mocked(api.getControllers).mockResolvedValue(controllersExample('sim-ok'))
      vi.mocked(api.getPowerChannels).mockRejectedValue(axiosError(null))
      wrapper = mount(ControllersView, { attachTo: document.body })
      await flushPromises()
      expect(text('power-error')).toContain('no answer from the mower')
      expect(has('power-retry')).toBe(true)
      expect(has('peer-status')).toBe(true)
    })
  })

  describe('stale', () => {
    it('when the topic goes quiet for more than 3 s the page says so and keeps the fault', async () => {
      vi.useFakeTimers()
      vi.setSystemTime(new Date('2026-11-22T12:00:00Z'))
      await mountPage(controllersExample('peer-lost'))
      expect(has('controllers-stale')).toBe(false)
      await vi.advanceTimersByTimeAsync(4000)
      expect(text('controllers-stale')).toContain('has stopped updating')
      expect(text('failover-state')).toContain('Fault latched')
      wsEmit('telemetry.controllers', controllersExample('peer-lost'))
      await vi.advanceTimersByTimeAsync(600)
      expect(has('controllers-stale')).toBe(false)
    })
  })

  describe('announcements: once, on change', () => {
    it('a peer going lost is announced as an alert; the first load is not announced', async () => {
      await mountPage(realOk())
      expect(text('announce-alert')).toBe('')
      expect(text('announce-polite')).toBe('')
      wsEmit('telemetry.controllers', patched(realOk(), { peer: { status: 'lost' }, failover: { state: 'peer_validated' } }))
      await flushPromises()
      expect(text('announce-alert')).toBe('Peer controller lost.')
      wsEmit('telemetry.controllers', latchedPeerBack())
      await flushPromises()
      expect(text('announce-alert')).toBe('Controller fault latched.')
    })

    it('recovery is announced politely', async () => {
      await mountPage(controllersExample('peer-lost'))
      wsEmit('telemetry.controllers', realOk())
      await flushPromises()
      expect(text('announce-polite')).toBe('Peer controller is ok.')
      expect(text('announce-alert')).toBe('')
    })
  })

  describe('power on the page', () => {
    it('channel 3 is the battery; 1 and 2 say nothing is wired', async () => {
      await mountPage(controllersExample('sim-ok'))
      expect(text('power-ch-3')).toContain('12.60 V')
      expect(text('power-ch-3')).toContain('Simulated')
      expect(text('power-ch-1-why')).toContain('Nothing is wired to this channel.')
      expect(text('power-ch-2')).toContain('Not wired')
    })

    it('an unavailable battery shows its reason, not zeros', async () => {
      await mountPage(controllersExample('sim-ok'), powerExamples()[1])
      expect(text('power-ch-3-why')).toContain('Not available')
      expect(text('power-ch-3-why')).toContain('The sensor manager has not been started.')
      expect(text('power-ch-3')).toContain('Unavailable')
      expect(text('power-ch-3')).not.toMatch(/0\.00 V/)
    })
  })

  it('carries the tilt warning, because there is no tilt reading', async () => {
    await mountPage(controllersExample('sim-ok'))
    expect(text('tilt-warning')).toContain('Tilt protection is not active')
    expect(text('tilt-warning')).toContain('Keep it off slopes')
  })
})
