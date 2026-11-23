// Secrets on the Settings page. The backend answers a stored secret as
// {"configured": bool, "hint": "…last4" | null} (backend/src/core/log_redaction.py) and keeps
// the stored value when a write omits the key. The page shows "Configured ••••abcd" with a
// Replace action, never the secret, and saving other fields sends no secret at all.
import { mount, flushPromises } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import SettingsView from '@/views/SettingsView.vue'
import * as apiModule from '@/services/api'
import { findSecrets, withSecretWrites } from '@/utils/secrets'

const ANSWERS: Record<string, unknown> = {
  '/api/v2/settings/system': { ui: { unit_system: 'metric' } },
  '/api/v2/settings/security': { level: 'password_only' },
  '/api/v2/settings/remote-access': {
    enabled: true,
    provider: 'cloudflare',
    cloudflare_token: { configured: true, hint: '…9f3c' },
    ngrok_token: { configured: false, hint: null },
    tunnel: { auth_key: { configured: true, hint: null } },
  },
  '/api/v2/settings/maps': { provider: 'osm', style: 'satellite', api_key: { configured: true, hint: '…ZYXW' } },
}

function apiWith(answers: Record<string, unknown>) {
  const put = vi.fn(async () => ({ data: {} }))
  const get = vi.fn(async (url: string) => ({ data: answers[url] ?? {} }))
  vi.spyOn(apiModule, 'useApiService').mockReturnValue({ get, put, post: vi.fn(), delete: vi.fn() } as any)
  return { get, put }
}

async function mountOn(tab: string, answers = ANSWERS) {
  const api = apiWith(answers)
  const wrapper = mount(SettingsView, { global: { stubs: { RouterLink: true, GpsPolicyPanel: true } } })
  await flushPromises()
  ;(wrapper.vm as any).activeTab = tab
  await flushPromises()
  return { wrapper, ...api }
}

describe('utils/secrets', () => {
  it('finds masked secrets at any depth and strips the hint prefix', () => {
    expect(findSecrets(ANSWERS['/api/v2/settings/remote-access'])).toEqual([
      { path: ['cloudflare_token'], configured: true, last4: '9f3c' },
      { path: ['ngrok_token'], configured: false, last4: null },
      { path: ['tunnel', 'auth_key'], configured: true, last4: null },
    ])
  })

  it('a raw string under a secret name (an older backend) is "configured" and its value goes no further', () => {
    const found = findSecrets({ api_key: 'AIzaSyD-very-secret-0001', password: '' })
    expect(found).toEqual([
      { path: ['api_key'], configured: true, last4: null },
      { path: ['password'], configured: false, last4: null },
    ])
    expect(JSON.stringify(found)).not.toContain('very-secret')
  })

  it('adds only the secrets that were replaced or removed, at their own depth', () => {
    expect(withSecretWrites({ enabled: true }, {})).toEqual({ enabled: true })
    expect(
      withSecretWrites({ enabled: true }, { cloudflare_token: 'new-token', 'tunnel.auth_key': { clear: true }, ngrok_token: '  ' })
    ).toEqual({ enabled: true, cloudflare_token: 'new-token', tunnel: { auth_key: { clear: true } } })
  })
})

describe('Settings: stored secrets', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.restoreAllMocks()
  })

  it('shows configured with the last four characters, not configured, and a Replace action', async () => {
    const { wrapper } = await mountOn('remote')
    expect(wrapper.get('[data-testid="secret-cloudflare_token-state"]').text()).toBe('Configured ••••9f3c')
    expect(wrapper.get('[data-testid="secret-ngrok_token-state"]').text()).toBe('Not configured')
    expect(wrapper.get('[data-testid="secret-tunnel.auth_key-state"]').text()).toContain('Configured')
    expect(wrapper.get('[data-testid="secret-cloudflare_token-replace"]').text()).toBe('Replace')
    expect(wrapper.get('[data-testid="secret-ngrok_token-replace"]').text()).toBe('Set')
    expect(wrapper.find('[data-testid="secret-ngrok_token-remove"]').exists()).toBe(false)
  })

  it('saving other fields sends no secret, so the backend keeps the stored one', async () => {
    const { wrapper, put } = await mountOn('remote')
    await (wrapper.vm as any).saveRemoteSettings()
    expect(put).toHaveBeenCalledWith('/api/v2/settings/remote-access', { provider: 'cloudflare', enabled: true })
  })

  it('Replace sends the new value once, in a password field, and forgets it after the save', async () => {
    const { wrapper, put } = await mountOn('remote')
    await wrapper.get('[data-testid="secret-cloudflare_token-replace"]').trigger('click')
    const input = wrapper.get('[data-testid="secret-cloudflare_token-input"]')
    expect(input.attributes('type')).toBe('password')
    await input.setValue('brand-new-token-1234')
    await wrapper.get('[data-testid="secret-cloudflare_token-use"]').trigger('click')
    expect(wrapper.get('[data-testid="secret-cloudflare_token-state"]').text()).toBe('New value entered, not saved yet')
    expect(wrapper.text()).not.toContain('brand-new-token-1234')
    await (wrapper.vm as any).saveRemoteSettings()
    expect(put).toHaveBeenLastCalledWith('/api/v2/settings/remote-access', {
      provider: 'cloudflare',
      enabled: true,
      cloudflare_token: 'brand-new-token-1234',
    })
    await (wrapper.vm as any).saveRemoteSettings()
    expect(put).toHaveBeenLastCalledWith('/api/v2/settings/remote-access', { provider: 'cloudflare', enabled: true })
  })

  it('Remove sends {"clear": true}; Undo takes it back', async () => {
    const { wrapper, put } = await mountOn('remote')
    await wrapper.get('[data-testid="secret-cloudflare_token-remove"]').trigger('click')
    expect(wrapper.get('[data-testid="secret-cloudflare_token-state"]').text()).toBe('Will be removed when you save')
    await wrapper.get('[data-testid="secret-cloudflare_token-undo"]').trigger('click')
    expect(wrapper.get('[data-testid="secret-cloudflare_token-state"]').text()).toBe('Configured ••••9f3c')
    await wrapper.get('[data-testid="secret-cloudflare_token-remove"]').trigger('click')
    await (wrapper.vm as any).saveRemoteSettings()
    expect(put).toHaveBeenLastCalledWith('/api/v2/settings/remote-access', {
      provider: 'cloudflare',
      enabled: true,
      cloudflare_token: { clear: true },
    })
  })

  it('the maps key nothing uses is shown and removable, with no field to enter one', async () => {
    const { wrapper, put } = await mountOn('maps')
    expect(wrapper.get('[data-testid="secret-api_key-state"]').text()).toBe('Configured ••••ZYXW')
    expect(wrapper.get('[data-testid="secret-api_key"]').text()).toContain('Nothing uses this key')
    expect(wrapper.find('[data-testid="secret-api_key-replace"]').exists()).toBe(false)
    expect(wrapper.find('[data-testid="secret-api_key-remove"]').exists()).toBe(true)
    await (wrapper.vm as any).saveMapsSettings()
    expect(put).toHaveBeenCalledWith('/api/v2/settings/maps', { style: 'satellite' })
  })

  it('never renders a full secret, even when an older backend sends one', async () => {
    const leaky = {
      ...ANSWERS,
      '/api/v2/settings/maps': { provider: 'osm', style: 'satellite', api_key: 'AIzaSyD-very-secret-0001' },
      '/api/v2/settings/remote-access': { enabled: false, provider: 'disabled', ngrok_token: 'ngrok-full-secret-value' },
    }
    for (const tab of ['maps', 'remote']) {
      const { wrapper } = await mountOn(tab, leaky)
      expect(wrapper.html()).not.toContain('very-secret')
      expect(wrapper.html()).not.toContain('ngrok-full-secret')
      wrapper.unmount()
    }
  })

  it('a group with no secret shows no secrets block', async () => {
    const { wrapper } = await mountOn('security')
    expect(wrapper.find('[data-testid="secrets-security"]').exists()).toBe(false)
  })
})
