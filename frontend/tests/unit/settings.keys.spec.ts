// The Settings page reads and writes the backend's own keys only
// (backend/src/api/routers/settings.py). The backend stores unknown keys as sent, so a
// stale key saved by an older page comes back on GET; it must never be sent again.
import { mount, flushPromises } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import SettingsView from '@/views/SettingsView.vue'
import * as apiModule from '@/services/api'

const STALE = {
  '/api/v2/settings/system': {
    profile_version: '1.0.0',
    hardware: { platform: 'pi5' },
    ui: { unit_system: 'imperial', theme: 'retro-amber', map_provider: 'google' },
    device_name: 'Old name',
    timezone: 'America/Denver',
    timezone_source: 'manual',
    debug_mode: true,
  },
  '/api/v2/settings/security': {
    level: 'password_totp',
    auth_level: 'password',
    session_timeout_minutes: 15,
    require_https: true,
    auto_lock_manual_control: true,
  },
  '/api/v2/settings/remote-access': {
    enabled: true,
    provider: 'cloudflare',
    method: 'none',
    cloudflare_token: 'tok',
    ngrok_token: 'ngr',
    custom_domain: 'example.com',
    auto_tls: true,
  },
  '/api/v2/settings/maps': {
    provider: 'google',
    style: 'terrain',
    bypass_external: false,
    api_key: 'KEY-1',
    google_api_key: 'OLD',
    google_billing_warnings: true,
  },
}

function apiWith(answers: Record<string, unknown>) {
  const put = vi.fn(async () => ({ data: {} }))
  const get = vi.fn(async (url: string) => {
    const a = answers[url]
    if (a instanceof Error) throw a
    return { data: a ?? {} }
  })
  vi.spyOn(apiModule, 'useApiService').mockReturnValue({
    get,
    put,
    post: vi.fn(),
    delete: vi.fn(),
  } as any)
  return { get, put }
}

const stubs = { RouterLink: { template: '<a><slot /></a>' } }

async function mountSettings() {
  const wrapper = mount(SettingsView, { global: { stubs } })
  await flushPromises()
  return wrapper
}

describe('SettingsView uses the backend keys', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    setActivePinia(createPinia())
  })

  it('shows what the backend saved and sends back only the backend keys', async () => {
    const { put } = apiWith(STALE)
    const wrapper = await mountSettings()
    const vm: any = wrapper.vm

    expect(vm.systemSettings.ui.unit_system).toBe('imperial')
    expect(vm.securitySettings.level).toBe('password_totp')
    expect(vm.remoteSettings).toEqual({ provider: 'cloudflare', enabled: true })
    expect(vm.mapsSettings.style).toBe('terrain')

    await vm.saveSystemSettings()
    await vm.saveSecuritySettings()
    await vm.saveRemoteSettings()
    await vm.saveMapsSettings()
    const sent = Object.fromEntries(put.mock.calls.map((c: any[]) => [c[0], c[1]]))
    expect(sent).toEqual({
      '/api/v2/settings/system': { ui: { unit_system: 'imperial' } },
      '/api/v2/settings/security': { level: 'password_totp' },
      '/api/v2/settings/remote-access': { provider: 'cloudflare', enabled: true },
      // The provider is never sent: a saved "google" stays as saved, and api_key is never round-tripped.
      '/api/v2/settings/maps': { style: 'terrain' },
    })
  })

  it('re-reads each group after a save and shows what the backend now holds', async () => {
    const answers: Record<string, unknown> = { ...STALE }
    const { get, put } = apiWith(answers)
    const wrapper = await mountSettings()
    const vm: any = wrapper.vm
    vm.activeTab = 'security'
    vm.securitySettings.level = 'google_auth'
    put.mockImplementationOnce(async () => {
      answers['/api/v2/settings/security'] = { level: 'cloudflare_tunnel_auth' }
      return { data: {} }
    })
    await vm.saveSecuritySettings()
    await flushPromises()
    expect(get.mock.calls.filter((c: any[]) => c[0] === '/api/v2/settings/security')).toHaveLength(
      2
    )
    expect(vm.securitySettings.level).toBe('cloudflare_tunnel_auth')
    expect(wrapper.get('[data-testid="save-ok-security"]').text()).toContain(
      'what the backend now holds'
    )
  })

  it('has removed every field the backend does not have', async () => {
    apiWith(STALE)
    const wrapper = await mountSettings()
    const vm: any = wrapper.vm
    const gone = {
      system: ['#device-name', '#timezone', '#debug-mode-toggle'],
      security: ['#session-timeout', '#require-https-toggle', '#auto-lock-control-toggle'],
      remote: ['#cloudflare-token', '#ngrok-token', '#custom-domain', '#auto-tls-toggle'],
      maps: ['#maps-provider', '#google-api-key', '#google-billing-warnings'],
    }
    for (const [tab, selectors] of Object.entries(gone)) {
      vm.activeTab = tab
      await flushPromises()
      for (const sel of selectors) expect(wrapper.find(sel).exists(), `${tab} ${sel}`).toBe(false)
    }
    vm.activeTab = 'maps'
    await flushPromises()
    expect(wrapper.text()).not.toMatch(/billing/i)
    expect(wrapper.find('input[type="password"]').exists()).toBe(false)
  })

  it('offers only the values the backend accepts, and the open map styles', async () => {
    apiWith({})
    const wrapper = await mountSettings()
    const vm: any = wrapper.vm
    const values = async (tab: string, id: string) => {
      vm.activeTab = tab
      await flushPromises()
      return wrapper.findAll(`#${id} option`).map((o) => [o.attributes('value'), o.text()])
    }
    expect((await values('security', 'auth-level')).map(([v]) => v).sort()).toEqual([
      'cloudflare_tunnel_auth',
      'google_auth',
      'password_only',
      'password_totp',
    ])
    expect((await values('remote', 'remote-method')).map(([v]) => v).sort()).toEqual([
      'cloudflare',
      'custom',
      'disabled',
      'ngrok',
    ])
    expect(await values('maps', 'map-style')).toEqual([
      ['satellite', 'Aerial (USGS / NAIP, public domain)'],
      ['hybrid', 'Aerial with labels (USGS)'],
      ['standard', 'Street map (OpenStreetMap)'],
      ['terrain', 'Terrain (OpenTopoMap)'],
    ])
  })

  it('opens maps on aerial imagery by default and says a saved Google provider is not used', async () => {
    apiWith({})
    const wrapper = await mountSettings()
    const vm: any = wrapper.vm
    vm.activeTab = 'maps'
    await flushPromises()
    expect(vm.mapsSettings.style).toBe('satellite')
    expect(wrapper.find('[data-testid="maps-google-unused"]').exists()).toBe(false)
    expect(wrapper.get('#map-style-help').text()).toContain('downloaded on the')

    apiWith({ '/api/v2/settings/maps': { provider: 'google', style: 'satellite' } })
    const google = await mountSettings()
    ;(google.vm as any).activeTab = 'maps'
    await flushPromises()
    expect(google.get('[data-testid="maps-google-unused"]').text()).toContain('not used')
  })

  it('puts a backend 422 beside the field it names, with aria-invalid and aria-describedby', async () => {
    const { put } = apiWith({})
    const wrapper = await mountSettings()
    const vm: any = wrapper.vm
    vm.activeTab = 'remote'
    await flushPromises()
    put.mockRejectedValueOnce({
      response: {
        status: 422,
        data: {
          detail: 'Unsupported remote access provider: tor',
          errors: [
            { field: 'provider', message: 'Unsupported remote access provider: tor' },
            { field: 'enabled', message: 'enabled must be true or false.' },
          ],
        },
      },
    })
    await vm.saveRemoteSettings()
    await flushPromises()
    const select = wrapper.get('#remote-method')
    expect(select.attributes('aria-invalid')).toBe('true')
    expect(select.attributes('aria-describedby')).toContain('remote-method-error')
    expect(wrapper.get('#remote-method-error').text()).toBe(
      'Unsupported remote access provider: tor'
    )
    expect(wrapper.get('#remote-access-toggle-error').text()).toBe('enabled must be true or false.')
    expect(wrapper.get('[data-testid="save-error-remote"]').text()).toContain(
      'refused the values marked above'
    )
  })

  it('a failed load keeps the persistent notice and says the fields are defaults', async () => {
    apiWith({
      '/api/v2/settings/security': Object.assign(new Error('x'), {
        response: { status: 503, data: { detail: 'store busy' } },
      }),
    })
    const wrapper = await mountSettings()
    const notice = wrapper.get('[data-testid="settings-load-error"]')
    expect(notice.attributes('role')).toBe('alert')
    expect(notice.text()).toContain('store busy')
    expect(notice.text()).toContain('show defaults')
  })

  it('the Diagnostics entry is a link to the page, outside the tablist', async () => {
    apiWith({})
    const wrapper = await mountSettings()
    const tabs = wrapper.findAll('[role="tab"]').map((t) => t.text())
    expect(tabs).toEqual(['System', 'Security', 'Remote Access', 'Maps', 'GPS Policy', 'Camera'])
    const link = wrapper.get('[data-testid="settings-diagnostics-link"]')
    expect(link.text()).toBe('Diagnostics')
    expect(link.element.closest('[role="tablist"]')).toBeNull()
  })
})
