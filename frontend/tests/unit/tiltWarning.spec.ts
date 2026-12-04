import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import TiltWarning from '@/components/TiltWarning.vue'
import { checkTilt } from '@/utils/tilt'

describe('checkTilt: can tilt protection act?', () => {
  it('no reading', () => {
    expect(checkTilt(null, null).state).toBe('unavailable')
    expect(checkTilt(1.2, null).state).toBe('unavailable')
    expect(checkTilt(null, 0.3).state).toBe('unavailable')
  })
  it('exactly 0 and 0 is the stub, not "level"', () => {
    expect(checkTilt(0, 0).state).toBe('zero')
  })
  it('anything else is a reading', () => {
    expect(checkTilt(0, 0.1).state).toBe('ok')
    expect(checkTilt(3.25, -1.5).state).toBe('ok')
    expect(checkTilt(-0, 2).state).toBe('ok')
  })
})

describe('TiltWarning', () => {
  const mountWith = (props: Record<string, unknown>) => mount(TiltWarning, { props: { roll: null, pitch: null, ...props } })

  it('is there for no reading and for 0/0, in both dialects', () => {
    for (const dialect of ['terminal', 'ready-room'] as const) {
      expect(mountWith({ dialect }).find('[data-testid="tilt-warning"]').exists()).toBe(true)
      expect(mountWith({ dialect, roll: 0, pitch: 0 }).find('[data-testid="tilt-warning"]').exists()).toBe(true)
    }
    expect(mountWith({}).classes()).toContain('tilt-warning--terminal')
    expect(mountWith({ dialect: 'ready-room' }).classes()).toContain('tilt-warning--ready-room')
  })

  it('is absent for a real reading', () => {
    expect(mountWith({ roll: 3, pitch: -1 }).find('[data-testid="tilt-warning"]').exists()).toBe(false)
  })

  it('the backend verdict wins either way', () => {
    expect(mountWith({ roll: 3, pitch: -1, protectionActive: false, backendDetail: 'tilt sensor not reading' }).text()).toContain(
      'Tilt sensor not reading.'
    )
    expect(mountWith({ roll: 0, pitch: 0, protectionActive: true }).find('[data-testid="tilt-warning"]').exists()).toBe(false)
  })

  it('names what is wrong and what to do, in words, without a dismiss control', () => {
    const w = mountWith({})
    expect(w.text()).toContain('Not active')
    expect(w.text()).toContain('Nothing will stop the mower rolling over. Keep it off slopes.')
    expect(w.find('button').exists()).toBe(false)
  })
})
