import { beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'

import api from '@/services/api'
import DocsHubView from '@/views/DocsHubView.vue'

const get = vi.mocked(api.get)

/** Mount with a backend that lists `listed` and has a marked body for each of them. */
async function open(listed: string[]) {
  get.mockImplementation(async (url: string) => {
    if (url === '/api/v2/docs/list') {
      return {
        data: listed.map((path) => ({
          path,
          size_bytes: 2000,
          last_modified: '2026-12-01T12:00:00+00:00',
        })),
      }
    }
    const path = url.replace('/api/v2/docs/', '')
    if (listed.includes(path)) return { data: `Body of ${path}` }
    throw new Error(`404 ${url}`)
  })
  const wrapper = mount(DocsHubView)
  await flushPromises()
  return wrapper
}

const cardTitles = (wrapper: VueWrapper) => wrapper.findAll('.guide-card h3').map((h) => h.text())

/** Click the first `selector` whose text includes `text`. */
async function press(wrapper: VueWrapper, selector: string, text: string) {
  const target = wrapper.findAll(selector).find((el) => el.text().includes(text))
  if (!target) throw new Error(`no ${selector} with "${text}"`)
  await target.trigger('click')
  await flushPromises()
}

/** Everything the page shows: itself, and whatever each card, button and sidebar entry opens. */
async function everyText(listed: string[]) {
  const openers = '.guide-card, .quick-actions button, .nav-item'
  const expanded = async () => {
    const wrapper = await open(listed)
    for (const toggle of wrapper.findAll('.category-toggle:not(.expanded)')) {
      await toggle.trigger('click')
    }
    return wrapper
  }
  const start = await expanded()
  const texts = [start.text()]
  for (let i = 0; i < start.findAll(openers).length; i++) {
    const wrapper = await expanded()
    await wrapper.findAll(openers)[i].trigger('click')
    await flushPromises()
    texts.push(wrapper.text())
  }
  return texts.join('\n')
}

const BENCH = 'runbooks/bench-bring-up.md'

describe('DocsHubView', () => {
  beforeEach(() => {
    get.mockReset()
    vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
  })

  it('names no command or script that does not exist, with or without the backend list', async () => {
    for (const listed of [[BENCH, 'deployment-guide.md'], []]) {
      const text = await everyText(listed)
      expect(text).not.toContain('lawnberry-pi config')
      expect(text).not.toContain('install.sh')
    }
  })

  it('opens the listed document from its card and from Quick Start', async () => {
    const wrapper = await open([BENCH, 'authentication-config.md'])
    await press(wrapper, '.guide-card', 'Bench bring-up')
    expect(get).toHaveBeenCalledWith(`/api/v2/docs/${BENCH}`)
    expect(wrapper.text()).toContain(`Body of ${BENCH}`)

    const second = await open([BENCH])
    await press(second, 'button', 'Quick Start')
    expect(second.text()).toContain(`Body of ${BENCH}`)
  })

  it('offers no card for a document the backend does not list', async () => {
    expect(cardTitles(await open(['deployment-guide.md']))).toEqual(['Deployment guide'])

    const none = await open([])
    expect(cardTitles(none)).toEqual([])
    expect(none.text()).not.toContain('Quick Start')
  })
})
