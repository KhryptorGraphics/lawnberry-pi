// "Applies immediately / after a backend restart / stored only" comes from GET /settings/schema,
// never guessed: a field the schema does not list, or a schema that failed, says "not known".
import { mount, flushPromises } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import SettingsView from '@/views/SettingsView.vue'
import AppliesNote from '@/components/settings/AppliesNote.vue'
import * as apiModule from '@/services/api'

const row = (key: string, applies: string, applies_detail = `detail of ${key}`) => ({
  key,
  type: 'enum',
  applies,
  applies_detail,
})
const SCHEMA = {
  groups: {
    system: {
      fields: [row('ui.unit_system', 'immediately'), row('telemetry.cadence_hz', 'stored_only')],
    },
    security: { fields: [row('level', 'immediately')] },
    remote_access: { fields: [row('enabled', 'stored_only'), row('provider', 'stored_only')] },
    maps: { fields: [row('style', 'on_restart')] },
    gps_policy: { fields: [] },
  },
}

function api(schema: unknown) {
  const get = vi.fn(async (url: string) => {
    if (url === '/api/v2/settings/schema') {
      if (schema instanceof Error) throw schema
      return { data: schema }
    }
    return { data: {} }
  })
  vi.spyOn(apiModule, 'useApiService').mockReturnValue({
    get,
    put: vi.fn(),
    post: vi.fn(),
    delete: vi.fn(),
  } as any)
}

const mountView = async () => {
  const w = mount(SettingsView, {
    global: { stubs: { RouterLink: { template: '<a><slot /></a>' } } },
  })
  await flushPromises()
  return w
}

describe('applies labels', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    setActivePinia(createPinia())
  })

  it('maps each applies value to its words, and keeps the backend detail behind "Why"', () => {
    const cases: Array<[string, string]> = [
      ['immediately', 'Applies immediately'],
      ['on_restart', 'Applies after a backend restart'],
      ['stored_only', 'Stored only: nothing reads it yet'],
    ]
    for (const [applies, words] of cases) {
      const w = mount(AppliesNote, {
        props: { id: 'x', schemaState: 'ready', field: row('k', applies, 'read by X') },
      })
      expect(w.get('#x').text()).toBe(words)
      expect(w.get('details').text()).toContain('read by X')
      expect(w.attributes('data-applies')).toBe(applies)
    }
    const unlisted = mount(AppliesNote, { props: { id: 'y', schemaState: 'ready', field: null } })
    expect(unlisted.text()).toContain('does not list this field')
    expect(unlisted.attributes('data-applies')).toBe('unknown')
  })

  it('every editable field carries the label the schema gives it, referenced by aria-describedby', async () => {
    api(SCHEMA)
    const w = await mountView()
    const vm: any = w.vm
    const expectLabel = async (tab: string, inputId: string, words: string) => {
      vm.activeTab = tab
      await flushPromises()
      expect(w.get(`#${inputId}-applies`).text(), inputId).toBe(words)
      expect(w.get(`#${inputId}`).attributes('aria-describedby')).toContain(`${inputId}-applies`)
    }
    await expectLabel('system', 'unit-system', 'Applies immediately')
    await expectLabel('security', 'auth-level', 'Applies immediately')
    await expectLabel('remote', 'remote-method', 'Stored only: nothing reads it yet')
    await expectLabel('remote', 'remote-access-toggle', 'Stored only: nothing reads it yet')
    await expectLabel('maps', 'map-style', 'Applies after a backend restart')
    vm.activeTab = 'system'
    await flushPromises()
    // Read-only profile rows take their label too.
    expect(w.get('#profile-telemetry\\.cadence_hz-applies').text()).toBe(
      'Stored only: nothing reads it yet'
    )
  })

  it('says what the security level and the session lengths really do', async () => {
    api(SCHEMA)
    const w = await mountView()
    await w.get('#security').trigger('click')
    const note = w.get('[data-testid="security-unapplied"]').text()
    expect(note).toContain('Signing in always takes the operator credential')
    expect(note).not.toContain('each time someone signs in')
    const removed = w.get('[data-testid="security-removed"]').text()
    expect(removed).toContain('a sign-in lasts 8 hours')
  })

  it('a schema that cannot be read says so, beside each field and once at the top', async () => {
    api(Object.assign(new Error('x'), { response: { status: 500, data: { detail: 'boom' } } }))
    const w = await mountView()
    expect(w.get('[data-testid="settings-schema-error"]').text()).toContain('boom')
    expect(w.get('#unit-system-applies').text()).toContain('not known')
  })
})
