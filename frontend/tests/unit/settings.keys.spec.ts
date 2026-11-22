// The Settings page reads and writes the backend's own keys
// (backend/src/api/routers/settings.py): security `level`, remote-access
// `provider`, maps `provider` + `api_key`.
import { mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import SettingsView from '@/views/SettingsView.vue'
import * as apiModule from '@/services/api'

const SAVED: Record<string, unknown> = {
  '/api/v2/settings/system': { ui: { unit_system: 'metric' }, timezone: 'America/Denver', timezone_source: 'manual' },
  '/api/v2/settings/security': { level: 'password_totp' },
  '/api/v2/settings/remote-access': { enabled: true, provider: 'cloudflare' },
  '/api/v2/settings/maps': { provider: 'google', bypass_external: false, api_key: 'KEY-1' },
}

describe('SettingsView uses the backend keys', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    setActivePinia(createPinia())
  })

  it('shows what the backend saved and saves it back under the same keys', async () => {
    const put = vi.fn(async () => ({ data: {} }))
    vi.spyOn(apiModule, 'useApiService').mockReturnValue({
      get: vi.fn(async (url: string) => ({ data: SAVED[url] ?? {} })),
      put,
      post: vi.fn(),
      delete: vi.fn(),
    } as any)

    const wrapper = mount(SettingsView)
    await new Promise((resolve) => setTimeout(resolve, 0))
    await new Promise((resolve) => setTimeout(resolve, 0))
    const vm: any = wrapper.vm

    expect(vm.securitySettings.level).toBe('password_totp')
    expect(vm.remoteSettings.provider).toBe('cloudflare')
    expect(vm.mapsSettings.api_key).toBe('KEY-1')

    await vm.saveSecuritySettings()
    await vm.saveRemoteSettings()
    await vm.saveMapsSettings()
    const sent = Object.fromEntries(put.mock.calls.map(([url, body]) => [url, body as any]))
    expect(sent['/api/v2/settings/security'].level).toBe('password_totp')
    expect(sent['/api/v2/settings/remote-access'].provider).toBe('cloudflare')
    expect(sent['/api/v2/settings/maps']).toMatchObject({ provider: 'google', api_key: 'KEY-1' })
    for (const body of Object.values(sent)) {
      for (const stale of ['auth_level', 'method', 'google_api_key']) {
        expect(body).not.toHaveProperty(stale)
      }
    }
  })

  it('offers only the values the backend accepts', async () => {
    const wrapper = mount(SettingsView)
    const vm: any = wrapper.vm
    const values = async (tab: string, id: string) => {
      vm.activeTab = tab
      await wrapper.vm.$nextTick()
      return wrapper.findAll(`#${id} option`).map((o) => o.attributes('value'))
    }
    expect(await values('security', 'auth-level')).toEqual([
      'password_only',
      'password_totp',
      'google_auth',
      'cloudflare_tunnel_auth',
    ])
    expect(await values('remote', 'remote-method')).toEqual(['disabled', 'cloudflare', 'ngrok', 'custom'])
    expect(await values('maps', 'maps-provider')).toEqual(['osm', 'google'])
  })
})
