// The timezone field is gone from Settings: the backend stored `timezone` in its profile but
// nothing read it (schedules use the mower's own OS timezone), so the page no longer offers
// it, no longer asks GET /system/timezone, and never sends it.
import { mount, flushPromises } from '@vue/test-utils'
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import SettingsView from '@/views/SettingsView.vue'
import * as apiModule from '@/services/api'

describe('SettingsView has no timezone setting', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    setActivePinia(createPinia())
  })

  it('does not show, detect or send a timezone', async () => {
    const get = vi.fn(async (url: string) =>
      url === '/api/v2/settings/system'
        ? { data: { ui: { unit_system: 'metric' }, timezone: 'UTC', timezone_source: 'default' } }
        : { data: {} }
    )
    const put = vi.fn(async () => ({ data: {} }))
    vi.spyOn(apiModule, 'useApiService').mockReturnValue({
      get,
      put,
      post: vi.fn(),
      delete: vi.fn(),
    } as any)

    const wrapper = mount(SettingsView, {
      global: { stubs: { RouterLink: { template: '<a><slot /></a>' } } },
    })
    await flushPromises()

    expect(wrapper.find('#timezone').exists()).toBe(false)
    expect(get.mock.calls.map((c) => c[0])).not.toContain('/api/v2/system/timezone')
    // The page reads: the four groups, the schema and the read-only profile.
    expect(new Set(get.mock.calls.map((c) => c[0]))).toEqual(
      new Set([
        '/api/v2/settings/system',
        '/api/v2/settings/security',
        '/api/v2/settings/remote-access',
        '/api/v2/settings/maps',
        '/api/v2/settings/schema',
        '/api/v2/settings',
      ])
    )
    await (wrapper.vm as any).saveSystemSettings()
    expect(put).toHaveBeenCalledWith('/api/v2/settings/system', { ui: { unit_system: 'metric' } })
    expect(wrapper.get('[data-testid="system-removed"]').text()).toContain('timezone')
  })
})
