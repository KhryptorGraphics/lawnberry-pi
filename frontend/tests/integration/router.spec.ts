// Tests the REAL router (src/router/index.ts), not a copy of it.
import { describe, it, expect } from 'vitest'
import router from '@/router/index'

describe('production router', () => {
  it('redirects /control to /tractor, the one manual-control page', async () => {
    await router.push('/control')
    expect(router.currentRoute.value.path).toBe('/tractor')
    expect(router.currentRoute.value.name).toBe('Tractor')
  })

  it('has no auth gate: the dashboard opens with no session', async () => {
    localStorage.clear()
    await router.push('/')
    expect(router.currentRoute.value.path).toBe('/')
    expect(router.currentRoute.value.name).toBe('Dashboard')
  })

  it('no longer ships the push-mower ControlView', () => {
    const control = router.getRoutes().find((r) => r.path === '/control')
    expect(control?.redirect).toBe('/tractor')
    expect(router.getRoutes().some((r) => r.name === 'Control')).toBe(false)
  })
})
