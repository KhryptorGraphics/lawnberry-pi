// The status bar's controller-link item and its phone collapse rule. Width is injected
// (the pure layout function) or stubbed (matchMedia), because jsdom measures nothing.
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { createRouter, createMemoryHistory } from 'vue-router'
import StatusBar from '@/components/shell/StatusBar.vue'
import { isNominal, layoutPills, PINNED, type PillState } from '@/utils/statusBarLayout'
import { summariseLink } from '@/utils/controllerView'
import { controllersExample, realOk } from './helpers/controllersFixtures'

const nominal: PillState[] = [
  { id: 'link', tone: 'ok' },
  { id: 'data', tone: 'signal' },
  { id: 'estop', tone: 'ok' },
  { id: 'controllers', tone: 'ok' },
  { id: 'feed', tone: 'ok' },
]
const withTone = (id: PillState['id'], tone: PillState['tone']) =>
  nominal.map((p) => (p.id === id ? { ...p, tone } : p))

describe('layoutPills (the 360 px collapse logic)', () => {
  it('folds nothing on a wide screen', () => {
    const l = layoutPills(nominal, { narrow: false, expanded: false })
    expect(l.shown).toEqual(['link', 'data', 'estop', 'controllers', 'feed'])
    expect(l.foldable).toEqual([])
    expect(l.folded).toBe(false)
  })

  it('on a phone, with everything nominal, folds the ok pills but never the E-stop or Data', () => {
    const l = layoutPills(nominal, { narrow: true, expanded: false })
    expect(l.shown).toEqual(['data', 'estop'])
    expect(l.foldable).toEqual(['link', 'controllers', 'feed'])
    expect(l.folded).toBe(true)
    for (const id of PINNED) expect(l.shown).toContain(id)
  })

  it('expanding shows them all again', () => {
    const l = layoutPills(nominal, { narrow: true, expanded: true })
    expect(l.shown).toHaveLength(5)
    expect(l.folded).toBe(false)
    expect(l.foldable).toHaveLength(3) // so the button can still say "Hide"
  })

  it.each(['warn', 'fault', 'unknown', 'sim'] as const)('a controller pill that is %s is never folded', (tone) => {
    const l = layoutPills(withTone('controllers', tone), { narrow: true, expanded: false })
    expect(l.shown).toContain('controllers')
    expect(l.foldable).not.toContain('controllers')
  })

  it('a latched E-stop and a simulated Data pill stay out, of course', () => {
    const l = layoutPills(withTone('estop', 'fault').map((p) => (p.id === 'data' ? { ...p, tone: 'sim' as const } : p)), {
      narrow: true,
      expanded: false,
    })
    expect(l.shown).toEqual(expect.arrayContaining(['estop', 'data']))
  })

  it('nothing nominal means no Status button at all', () => {
    const allWrong = nominal.map((p) => ({ ...p, tone: 'warn' as const }))
    const l = layoutPills(allWrong, { narrow: true, expanded: false })
    expect(l.shown).toHaveLength(5)
    expect(l.foldable).toEqual([])
  })

  it('only ok and signal are nominal', () => {
    expect(isNominal('ok')).toBe(true)
    expect(isNominal('signal')).toBe(true)
    for (const t of ['warn', 'fault', 'unknown', 'sim'] as const) expect(isNominal(t)).toBe(false)
  })
})

function mountBar(opts: { narrow: boolean; controllers?: ReturnType<typeof summariseLink> | null; estop?: boolean | null; extra?: Record<string, unknown> }) {
  vi.stubGlobal('matchMedia', (q: string) => ({
    matches: opts.narrow && q.includes('480'),
    media: q,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }))
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [
      { path: '/', component: { template: '<div/>' } },
      { path: '/controllers', component: { template: '<div/>' } },
      { path: '/planning', component: { template: '<div/>' } },
      { path: '/diagnostics', component: { template: '<div/>' } },
    ],
  })
  return mount(StatusBar, {
    props: {
      connection: 'connected',
      dataMode: 'real',
      estopLatched: opts.estop ?? false,
      freshness: { state: 'live', ageMs: 300, label: '0.3 s' },
      controllers: opts.controllers ?? null,
      ...(opts.extra ?? {}),
    },
    global: { plugins: [router] },
  })
}

describe('StatusBar: controllers pill', () => {
  beforeEach(() => vi.unstubAllGlobals())
  afterEach(() => vi.unstubAllGlobals())

  const ok = summariseLink({ status: realOk(), stale: false, problem: 'none' })
  const lost = summariseLink({ status: controllersExample('peer-lost'), stale: false, problem: 'none' })

  it('reads No data until the store has an answer, never ok', () => {
    const wrapper = mountBar({ narrow: false })
    const pill = wrapper.get('[data-testid="status-controllers"]')
    expect(pill.attributes('data-tone')).toBe('unknown')
    expect(pill.text()).toContain('No data')
  })

  it('links to /controllers, with an accessible name that says what it is', () => {
    const wrapper = mountBar({ narrow: false, controllers: lost })
    const link = wrapper.get('[data-testid="status-controllers"] a')
    expect(link.attributes('href')).toBe('/controllers')
    expect(link.attributes('aria-label')).toBe('Controllers: Fault latched. Open the controllers page.')
    expect(wrapper.get('[data-testid="status-controllers"]').attributes('data-tone')).toBe('fault')
  })

  it('a simulated link is the hatched simulated tone, not ok', () => {
    const sim = summariseLink({ status: controllersExample('sim-ok'), stale: false, problem: 'none' })
    const wrapper = mountBar({ narrow: false, controllers: sim })
    expect(wrapper.get('[data-testid="status-controllers"]').attributes('data-tone')).toBe('sim')
  })

  it('wide: all pills, no Status button', () => {
    const wrapper = mountBar({ narrow: false, controllers: ok })
    for (const id of ['link', 'mode', 'estop', 'controllers', 'freshness']) {
      expect(wrapper.find(`[data-testid="status-${id}"]`).exists(), id).toBe(true)
    }
    expect(wrapper.find('[data-testid="status-more"]').exists()).toBe(false)
  })

  it('phone, all nominal: the E-stop and Data pills stay, the rest fold behind a named button', async () => {
    const wrapper = mountBar({ narrow: true, controllers: ok })
    expect(wrapper.find('[data-testid="status-estop"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="status-mode"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="status-controllers"]').exists()).toBe(false)
    const more = wrapper.get('[data-testid="status-more"]')
    expect(more.text()).toBe('Status +3')
    expect(more.attributes('aria-expanded')).toBe('false')
    expect(more.attributes('aria-label')).toContain('Link, Controllers, Telemetry')

    await more.trigger('click')
    expect(wrapper.find('[data-testid="status-controllers"]').exists()).toBe(true)
    expect(wrapper.get('[data-testid="status-more"]').attributes('aria-expanded')).toBe('true')
    expect(wrapper.get('[data-testid="status-more"]').text()).toBe('Hide')
  })

  it('phone, peer lost: the controller pill is not folded, whatever else is', () => {
    const wrapper = mountBar({ narrow: true, controllers: lost })
    expect(wrapper.find('[data-testid="status-controllers"]').exists()).toBe(true)
    expect(wrapper.find('[data-testid="status-estop"]').exists()).toBe(true)
  })

  it('phone, E-stop latched: the latch pill is there and is a fault', () => {
    const wrapper = mountBar({ narrow: true, controllers: ok, estop: true })
    const pill = wrapper.get('[data-testid="status-estop"]')
    expect(pill.attributes('data-tone')).toBe('fault')
    expect(pill.text()).toContain('Latched')
  })

  it('announces the controller state in the polite region', () => {
    const wrapper = mountBar({ narrow: false, controllers: lost })
    expect(wrapper.get('[role="status"]').text()).toContain('controllers Fault latched')
  })
})

describe('StatusBar: due and diagnostics pills', () => {
  beforeEach(() => vi.unstubAllGlobals())
  afterEach(() => vi.unstubAllGlobals())

  it('neither exists while nothing is due and no service is faulted (or the count is not known)', () => {
    for (const extra of [{}, { dueCount: 0, diagFaults: 0 }, { diagFaults: null }]) {
      const w = mountBar({ narrow: true, extra })
      expect(w.find('[data-testid="status-due"]').exists()).toBe(false)
      expect(w.find('[data-testid="status-diag"]').exists()).toBe(false)
    }
  })

  it('a due reminder is a warning pill that links to planning, and never folds on a phone', () => {
    const w = mountBar({ narrow: true, extra: { dueCount: 2 } })
    const pill = w.get('[data-testid="status-due"]')
    expect(pill.attributes('data-tone')).toBe('warn')
    expect(pill.text()).toContain('Due 2')
    expect(pill.get('a').attributes('href')).toBe('/planning')
    expect(pill.get('a').attributes('aria-label')).toBe('2 mowing reminders are due. Open planning.')
  })

  it('a service fault is a fault pill that names the services and links to diagnostics', () => {
    const w = mountBar({ narrow: true, extra: { diagFaults: 1, diagNames: ['Camera'] } })
    const pill = w.get('[data-testid="status-diag"]')
    expect(pill.attributes('data-tone')).toBe('fault')
    expect(pill.text()).toContain('1 fault')
    expect(pill.get('a').attributes('href')).toBe('/diagnostics')
    expect(pill.get('a').attributes('aria-label')).toBe('1 service reports a fault: Camera. Open diagnostics.')
    expect(w.get('[role="status"]').text()).toContain('1 service fault')
  })

  it('a stop that is not confirmed outranks the latch in the E-stop pill', () => {
    const w = mountBar({ narrow: true, estop: true, extra: { stopUnconfirmed: true } })
    expect(w.get('[data-testid="status-estop"]').text()).toContain('Unconfirmed')
    expect(w.get('[data-testid="status-estop"]').attributes('data-tone')).toBe('fault')
  })
})
