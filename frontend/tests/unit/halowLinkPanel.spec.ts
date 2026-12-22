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
