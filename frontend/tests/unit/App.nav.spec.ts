// The app shell: every real route has a nav link, none is dead, and the E-stop
// dock is part of the shell on every route.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount, flushPromises, type VueWrapper } from '@vue/test-utils'
import { createRouter, createMemoryHistory } from 'vue-router'
import { setActivePinia, createPinia } from 'pinia'
import App from '@/App.vue'
import router from '@/router/index'
import { NAV_ITEMS } from '@/router/nav'
import * as api from '@/services/api'

vi.mock('@/stores/auth', () => ({
  useAuthStore: () => ({
    user: null,
    token: null,
    validateSession: vi.fn(),
    updateActivity: vi.fn(),
  }),
}))

vi.mock('@/stores/preferences', () => ({
  usePreferencesStore: () => ({
    ensureInitialized: vi.fn(),
    syncWithServer: vi.fn().mockResolvedValue(undefined),
  }),
}))

const realPaths = router.getRoutes().filter((r) => !r.redirect).map((r) => r.path)

function makeRouter() {
  return createRouter({
    history: createMemoryHistory(),
    routes: realPaths.map((path) => ({ path, component: { template: '<div/>' } })),
  })
}

async function mountApp() {
  const testRouter = makeRouter()
  const wrapper = mount(App, {
    global: {
      plugins: [testRouter],
      stubs: { UserMenu: true, ToastHost: true, ConfirmDialog: true, CommandPalette: true, TopProgress: true },
    },
  })
  await testRouter.isReady()
  await flushPromises()
  return wrapper
}

const navHrefs = (wrapper: VueWrapper) => wrapper.findAll('a.nav-link').map((a) => a.attributes('href'))

describe('App shell navigation', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
    vi.mocked(api.getTractorState).mockRejectedValue(new Error('network down'))
  })

  afterEach(() => {
    const instances = (globalThis as any).__wsMockInstances as Array<any>
    if (instances) instances.length = 0
  })

  it('links every real route except /login, which the Sign In link reaches', async () => {
    const wrapper = await mountApp()
    const hrefs = navHrefs(wrapper)

    for (const path of realPaths.filter((p) => p !== '/login')) {
      expect(hrefs, `nav is missing ${path}`).toContain(path)
    }
    expect(wrapper.find('a.login-link').attributes('href')).toBe('/login')
  })

  it('has no dead link: every nav target is a real, non-redirecting route', async () => {
    const wrapper = await mountApp()
    for (const href of navHrefs(wrapper)) {
      expect(realPaths, `${href} is not a real route`).toContain(href)
    }
    expect(navHrefs(wrapper)).not.toContain('/control')
  })

  it('shows the manual-control link whatever the platform fetch says', async () => {
    // Even with the platform unresolved or reported as disabled, the one
    // manual-control page stays reachable.
    vi.mocked(api.getTractorState).mockResolvedValue({ enabled: false } as any)
    const wrapper = await mountApp()
    expect(navHrefs(wrapper)).toContain('/tractor')
  })

  it('renders nav and palette from the same list', () => {
    expect(NAV_ITEMS.map((i) => i.path).sort()).toEqual(realPaths.filter((p) => p !== '/login').sort())
  })

  it('carries the E-stop control and the status bar in the shell', async () => {
    const wrapper = await mountApp()
    const estop = wrapper.find('[data-testid="estop-button"]')
    expect(estop.exists()).toBe(true)
    expect(estop.attributes('aria-label')).toBe('Emergency stop')
    expect((estop.element as HTMLButtonElement).disabled).toBe(false)
    expect(wrapper.find('[data-testid="status-mode"]').text()).toContain('Unknown')
  })
})
