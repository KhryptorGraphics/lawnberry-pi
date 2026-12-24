// The HaLow panel on the Controllers page: the access point fields and the "Check now" button.
// Statuses are the contract document's own example (05-controller-api.md section 4.1) with the
// Pi 5's link as measured on 2026-12-07 patched in.
import { describe, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import HalowLinkPanel from '@/components/controllers/HalowLinkPanel.vue'
import * as api from '@/services/api'
import type { ControllersStatus } from '@/types/controllers'
import { controllersExample } from './helpers/controllersFixtures'

function piStatus(): ControllersStatus {
  const status = controllersExample('sim-ok')
  Object.assign(status.halow.links.local, {
    state: 'up',
    interface: 'halow0',
    associated: true,
    ssid: 'orangepi4pro-halow0',
    bssid: 'a8:dd:9f:4d:c6:b1',
    expected_ssid: 'orangepi4pro-halow0',
    on_expected_ap: true,
    peer_reachable: true,
    peer_addr: '192.168.1.61',
    route_dev: 'wlan0',
    rtt_ms: 4.5,
  })
  status.halow.state = 'up'
  return status
}

const mountPanel = (status: ControllersStatus) => mount(HalowLinkPanel, { props: { status } })

describe('HalowLinkPanel', () => {
  it('shows the access point, the expected one and the route as information', () => {
    const wrapper = mountPanel(piStatus())
    const local = wrapper.get('[data-testid="halow-local"]')
    expect(local.get('[data-testid="halow-ssid"]').text()).toBe('orangepi4pro-halow0')
    expect(local.get('[data-testid="halow-bssid"]').text()).toBe('a8:dd:9f:4d:c6:b1')
    expect(local.get('[data-testid="halow-expected"]').text()).toBe('orangepi4pro-halow0')
    expect(local.get('[data-testid="halow-probe"]').text()).toBe('192.168.1.61')
    // The Wi-Fi in the route is normal on this topology and is labelled as such.
    expect(local.get('[data-testid="halow-route"]').text()).toContain('wlan0 (information only')
  })

  it('says what is not configured instead of showing a made-up address', () => {
    const status = controllersExample('sim-ok')
    Object.assign(status.halow.links.local, { peer_addr: null, expected_ssid: null })
    const local = mountPanel(status).get('[data-testid="halow-local"]')
    expect(local.get('[data-testid="halow-probe"]').text()).toBe('not configured')
    expect(local.get('[data-testid="halow-expected"]').text()).toContain('not configured')
  })

  it('reads an unset peer as "Not configured", never as a fault', () => {
    // The backend has no HALOW_PEER_ADDR: nothing was probed, so there is no verdict to give.
    const status = controllersExample('sim-ok')
    Object.assign(status.halow.links.local, { state: 'unknown', peer_addr: null, expected_ssid: null })
    status.halow.state = 'unknown'
    status.halow.detail =
      "This controller's HaLow link is unknown (peer not configured (set HALOW_PEER_ADDR to " +
      "the access point's address)). The peer controller's link is not observable from this " +
      'controller.'
    const wrapper = mountPanel(status)
    const notice = wrapper.get('[data-testid="halow-not-configured"]')
    expect(notice.text()).toContain('HaLow link check')
    expect(notice.text()).toContain('HALOW_PEER_ADDR')
    // Both the panel's badge and this controller's row say the same thing.
    expect(wrapper.get('[data-testid="halow-local"]').text()).toContain('Not configured')
    expect(wrapper.text()).toContain('Not configured')
    expect(wrapper.text()).not.toContain('Down')
  })

  it('still reports a measured link, not the configuration notice, when a peer is set', () => {
    const status = piStatus()
    status.halow.detail = "This controller's HaLow link is up. The peer controller's link is not reported."
    const wrapper = mountPanel(status)
    expect(wrapper.find('[data-testid="halow-not-configured"]').exists()).toBe(false)
    expect(wrapper.get('[data-testid="halow-detail"]').text()).toContain('HaLow link is up')
  })

  it('says that the access point passes nothing on, and that the controller is not to blame', () => {
    const status = piStatus()
    const cutOff = { beyond_addr: '192.168.1.1', beyond_reachable: false, beyond_failures: 5 }
    Object.assign(status.halow.links.local, { ...cutOff, state: 'degraded' })
    const wrapper = mountPanel(status)
    const local = wrapper.get('[data-testid="halow-local"]')
    expect(local.get('[data-testid="halow-cut-off"]').text()).toContain('nothing behind it does')
    expect(local.get('[data-testid="halow-beyond"]').text()).toBe(
      'no, 192.168.1.1 has been silent for 5 checks in a row'
    )
    expect(local.text()).toContain('Degraded')
  })

  it('makes no alarm of one silent round, of an unchecked one or of an older backend', () => {
    const beyondOf = (fields: object) => {
      const status = piStatus()
      Object.assign(status.halow.links.local, fields)
      const wrapper = mountPanel(status)
      expect(wrapper.find('[data-testid="halow-cut-off"]').exists()).toBe(false)
      return wrapper.get('[data-testid="halow-local"] [data-testid="halow-beyond"]').text()
    }
    const router = { beyond_addr: '192.168.1.1' }
    expect(beyondOf({ ...router, beyond_reachable: false, beyond_failures: 1 })).toContain('1 check in a row')
    expect(beyondOf({ ...router, beyond_reachable: true, beyond_failures: 0 })).toBe('yes, from 192.168.1.1')
    expect(beyondOf({ beyond_addr: null, beyond_reachable: null, beyond_failures: 0 })).toBe('not checked')
    expect(beyondOf({ beyond_reachable: undefined })).toBe('not reported')
  })

  it('offers Check now on this controller only: the peer link is not observable here', () => {
    const wrapper = mountPanel(piStatus())
    expect(wrapper.get('[data-testid="halow-local"]').find('[data-testid="halow-check"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="halow-peer"]').find('[data-testid="halow-check"]').exists()).toBe(false)
  })

  it('runs one check, reports its result and asks the page to re-read the status', async () => {
    // Executor form on purpose: the Node that CI's build-ui job runs has no Promise.withResolvers.
    let answer!: (body: unknown) => void
    vi.mocked(api.checkHalowLink).mockReturnValue(new Promise((resolve) => (answer = resolve)))
    const wrapper = mountPanel(piStatus())
    const button = wrapper.get('[data-testid="halow-check"]')
    await button.trigger('click')
    // A check takes seconds over the radio: the button says so and cannot be pressed twice.
    expect(button.attributes('disabled')).toBeDefined()
    expect(button.text()).toBe('Checking...')
    answer({ state: 'degraded', last_error: 'probe over halow0 unanswered' })
    await flushPromises()
    expect(api.checkHalowLink).toHaveBeenCalledTimes(1)
    const message = wrapper.get('[data-testid="halow-check-message"]')
    expect(message.text()).toBe('Checked just now: degraded (probe over halow0 unanswered).')
    expect(message.attributes('role')).toBe('status')
    expect(wrapper.emitted('checked')).toHaveLength(1)
    expect(button.attributes('disabled')).toBeUndefined()
  })

  it("shows a refusal in the backend's words and does not claim a check ran", async () => {
    vi.mocked(api.checkHalowLink).mockRejectedValue({
      isAxiosError: true,
      response: { status: 503, data: { detail: 'HaLow link service is not running' } },
    })
    const wrapper = mountPanel(piStatus())
    await wrapper.get('[data-testid="halow-check"]').trigger('click')
    await flushPromises()
    const message = wrapper.get('[data-testid="halow-check-message"]')
    expect(message.text()).toContain('HaLow link service is not running')
    expect(message.attributes('role')).toBe('alert')
    expect(wrapper.emitted('checked')).toBeUndefined()
  })
})
