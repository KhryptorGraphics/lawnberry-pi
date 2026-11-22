// The log viewer (GET /api/v2/diagnostics/logs): the query it builds, the fixed file ids (never a
// path), follow on and off and paused on a hidden tab, Load older with next_before, the 500-line
// cap, the redaction count, "No log file yet", and log text rendered as text, never as HTML.
import { mount, flushPromises } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LogViewer from '@/components/diagnostics/LogViewer.vue'
import * as apiModule from '@/services/api'

type Line = {
  offset: number
  timestamp: string | null
  level: string | null
  logger: string | null
  message: string
  raw?: string
}
const line = (offset: number, message: string, level: string | null = 'INFO'): Line => ({
  offset,
  timestamp: level ? '2026-11-22T10:00:00+00:00' : null,
  level,
  logger: level ? 'backend.src.main' : null,
  message,
  ...(level ? {} : { raw: message }),
})
const page = (lines: Line[], over: Record<string, unknown> = {}) => ({
  file: 'current',
  exists: true,
  size_bytes: 10_000,
  lines,
  next_before: null,
  truncated: false,
  redactions: 0,
  match: { level: null, level_match: 'at_or_above', q: null },
  limits: { max_lines: 500, max_bytes_scanned: 1048576 },
  files: ['current', '1', '2', '3', '4', '5'].map((id) => ({
    id,
    exists: id === 'current',
    size_bytes: id === 'current' ? 10_000 : 0,
  })),
  ...over,
})

let answer: (url: string) => unknown
function api() {
  const get = vi.fn(async (url: string) => ({ data: answer(url) }))
  vi.spyOn(apiModule, 'useApiService').mockReturnValue({ get } as any)
  return get
}
const params = (url: string) => new URL(url, 'http://x').searchParams
const mountViewer = async () => {
  const w = mount(LogViewer)
  await flushPromises()
  return w
}
function setHidden(hidden: boolean) {
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden })
  document.dispatchEvent(new Event('visibilitychange'))
}

describe('LogViewer', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    setHidden(false)
  })
  afterEach(() => {
    vi.useRealTimers()
    setHidden(false)
  })

  it('builds the query from the filters: a fixed file id, the level, a debounced search, a limit', async () => {
    vi.useFakeTimers()
    answer = () => page([line(0, 'hello')])
    const get = api()
    const w = await mountViewer()
    expect(params(get.mock.calls[0][0]).toString()).toBe('file=current&limit=200')

    await w.get('[data-testid="log-file"]').setValue('2')
    await w.get('[data-testid="log-level"]').setValue('WARNING')
    await flushPromises()
    const last = params(get.mock.calls.at(-1)![0])
    expect(last.get('file')).toBe('2')
    expect(last.get('level')).toBe('WARNING')

    const before = get.mock.calls.length
    await w.get('[data-testid="log-search"]').setValue('gp')
    await w.get('[data-testid="log-search"]').setValue('gps fix')
    await vi.advanceTimersByTimeAsync(299)
    expect(get.mock.calls.length).toBe(before)
    await vi.advanceTimersByTimeAsync(5)
    await flushPromises()
    expect(get.mock.calls.length).toBe(before + 1)
    expect(params(get.mock.calls.at(-1)![0]).get('q')).toBe('gps fix')

    // Every request names one of the fixed ids and nothing that looks like a path.
    for (const [url] of get.mock.calls) {
      expect(['current', '1', '2', '3', '4', '5']).toContain(params(url).get('file'))
      expect(url).not.toMatch(/\.\.|%2F|lawnberry\.log/i)
    }
    // The file control offers only those ids.
    expect(w.findAll('[data-testid="log-file"] option').map((o) => o.attributes('value'))).toEqual([
      'current',
      '1',
      '2',
      '3',
      '4',
      '5',
    ])
    w.unmount()
  })

  it('caps the search at 100 characters', async () => {
    vi.useFakeTimers()
    answer = () => page([])
    const get = api()
    const w = await mountViewer()
    const input = w.get('[data-testid="log-search"]')
    expect(input.attributes('maxlength')).toBe('100')
    await input.setValue('x'.repeat(150))
    await vi.advanceTimersByTimeAsync(400)
    await flushPromises()
    expect(params(get.mock.calls.at(-1)![0]).get('q')).toHaveLength(100)
    w.unmount()
  })

  it('shows lines newest first with their level tone, states the redaction count and the cap', async () => {
    answer = () =>
      page(
        [
          line(20, 'second', 'ERROR'),
          line(10, 'Traceback (most recent call last):', null),
          line(0, 'first'),
        ],
        { redactions: 2 }
      )
    api()
    const w = await mountViewer()
    const msgs = w.findAll('[data-testid="log-line-message"]').map((m) => m.text())
    expect(msgs).toEqual(['second', 'Traceback (most recent call last):', 'first'])
    expect(w.findAll('[data-testid="log-line-level"]')[0].attributes('data-tone')).toBe('fault')
    expect(w.get('[data-testid="log-redactions"]').text()).toBe('2 values hidden by the backend.')
    expect(w.get('[data-testid="log-summary"]').text()).toContain('at most 500')
    const region = w.get('[data-testid="log-lines"]')
    expect(region.attributes('role')).toBe('log')
    expect(region.attributes('aria-live')).toBe('off')
  })

  it('renders a log line as text, never as HTML', async () => {
    const evil = '<img src=x onerror="window.__pwned=1"><b>bold</b>'
    answer = () => page([line(0, evil)])
    api()
    const w = await mountViewer()
    const msg = w.get('[data-testid="log-line-message"]')
    expect(msg.text()).toBe(evil)
    expect(msg.find('img').exists()).toBe(false)
    expect(msg.find('b').exists()).toBe(false)
    expect((window as any).__pwned).toBeUndefined()
  })

  it('a missing log file says "No log file yet", not an error', async () => {
    answer = () => page([], { exists: false, size_bytes: 0 })
    api()
    const w = await mountViewer()
    expect(w.get('[data-testid="log-missing"]').text()).toContain('No log file yet')
    expect(w.find('[data-testid="log-error"]').exists()).toBe(false)
    expect(w.find('[data-testid="log-older"]').exists()).toBe(false)
  })

  it('Load older asks with before=next_before and appends; the start of the file is said', async () => {
    answer = (url) =>
      params(url).get('before') === '100'
        ? page([line(50, 'older'), line(0, 'oldest')], { next_before: null, redactions: 1 })
        : page([line(200, 'new'), line(100, 'mid')], {
            next_before: 100,
            truncated: true,
            redactions: 1,
          })
    const get = api()
    const w = await mountViewer()
    expect(w.get('[data-testid="log-older"]').attributes('disabled')).toBeUndefined()
    await w.get('[data-testid="log-older"]').trigger('click')
    await flushPromises()
    expect(params(get.mock.calls.at(-1)![0]).get('before')).toBe('100')
    expect(w.findAll('[data-testid="log-line-message"]').map((m) => m.text())).toEqual([
      'new',
      'mid',
      'older',
      'oldest',
    ])
    expect(w.get('[data-testid="log-redactions"]').text()).toBe('2 values hidden by the backend.')
    expect(w.get('[data-testid="log-older"]').attributes('disabled')).toBeDefined()
    expect(w.get('[data-testid="log-older-why"]').text()).toContain('start of the file')
  })

  it('an empty page with older bytes left says to load older, not "no match"', async () => {
    answer = () => page([], { next_before: 5000, truncated: true })
    api()
    const w = await mountViewer()
    expect(w.get('[data-testid="log-empty"]').text()).toContain('Load older to search further back')
  })

  it('keeps at most 500 lines on screen and says so', async () => {
    const many = (from: number, n: number) =>
      Array.from({ length: n }, (_, i) => line(from - i * 10, `m${from - i * 10}`))
    let call = 0
    answer = (url) => {
      call++
      const limit = Number(params(url).get('limit'))
      return page(many(100_000 - (call - 1) * 2000, limit), { next_before: 1 })
    }
    const get = api()
    const w = await mountViewer()
    for (let i = 0; i < 3; i++) {
      await w.get('[data-testid="log-older"]').trigger('click')
      await flushPromises()
    }
    expect(w.findAll('[data-testid="log-line"]')).toHaveLength(500)
    // The third Load older asked only for the room left under the cap.
    expect(get.mock.calls.map((c) => Number(params(c[0]).get('limit')))).toEqual([200, 200, 100])
    expect(w.get('[data-testid="log-older"]').attributes('disabled')).toBeDefined()
    expect(w.get('[data-testid="log-older-why"]').text()).toContain('500 lines shown')
  })

  it('Follow is off by default; on, it polls every 3 s, pauses on a hidden tab and announces only the count', async () => {
    vi.useFakeTimers()
    let lines = [line(0, 'one')]
    answer = () => page(lines)
    const get = api()
    const w = await mountViewer()
    expect((w.get('[data-testid="log-follow"]').element as HTMLInputElement).checked).toBe(false)
    await vi.advanceTimersByTimeAsync(10_000)
    expect(get).toHaveBeenCalledTimes(1)

    await w.get('[data-testid="log-follow"]').setValue(true)
    await flushPromises()
    expect(get).toHaveBeenCalledTimes(2) // one poll at once
    lines = [line(20, 'three'), line(10, 'two'), line(0, 'one')]
    await vi.advanceTimersByTimeAsync(3000)
    await flushPromises()
    expect(get).toHaveBeenCalledTimes(3)
    expect(params(get.mock.calls.at(-1)![0]).get('before')).toBeNull()
    expect(w.findAll('[data-testid="log-line-message"]').map((m) => m.text())).toEqual([
      'three',
      'two',
      'one',
    ])
    expect(w.get('[data-testid="log-announce"]').text()).toBe('2 new log lines.')
    // The region stays non-live: the count is the only announcement.
    expect(w.get('[data-testid="log-lines"]').attributes('aria-live')).toBe('off')
    expect(w.get('[data-testid="log-older"]').attributes('disabled')).toBeDefined()

    setHidden(true)
    await vi.advanceTimersByTimeAsync(9000)
    expect(get).toHaveBeenCalledTimes(3)
    expect(w.get('[data-testid="log-follow-state"]').text()).toContain('paused')
    setHidden(false)
    await flushPromises()
    expect(get).toHaveBeenCalledTimes(4) // catches up at once when visible again

    await w.get('[data-testid="log-follow"]').setValue(false)
    await vi.advanceTimersByTimeAsync(9000)
    expect(get).toHaveBeenCalledTimes(4)
    w.unmount()
  })

  it('stops its timers when the page is left', async () => {
    vi.useFakeTimers()
    answer = () => page([line(0, 'one')])
    const get = api()
    const w = await mountViewer()
    await w.get('[data-testid="log-follow"]').setValue(true)
    await flushPromises()
    const n = get.mock.calls.length
    w.unmount()
    await vi.advanceTimersByTimeAsync(10_000)
    expect(get.mock.calls.length).toBe(n)
  })

  it('a slow answer for old filters does not overwrite the newer one', async () => {
    const resolvers: Array<(v: unknown) => void> = []
    const get = vi.fn(
      (url: string) =>
        new Promise((r) =>
          resolvers.push(() =>
            r({ data: page([line(0, `for ${params(url).get('level') ?? 'all'}`)]) })
          )
        )
    )
    vi.spyOn(apiModule, 'useApiService').mockReturnValue({ get } as any)
    const w = mount(LogViewer)
    await flushPromises()
    await w.get('[data-testid="log-level"]').setValue('ERROR')
    await flushPromises()
    resolvers[1]() // the newer request answers first
    await flushPromises()
    resolvers[0]() // then the first, stale one
    await flushPromises()
    expect(w.get('[data-testid="log-line-message"]').text()).toBe('for ERROR')
  })
})
