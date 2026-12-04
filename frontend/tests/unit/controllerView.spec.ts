/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// The state matrix of the controller link, in words and tones: ok, late, lost, latched,
// not configured, simulated, stale, and the values nobody documented.
import { describe, it, expect } from 'vitest'
import {
  controllerSlots,
  failoverBadge,
  halowBadge,
  muxBadge,
  peerBadge,
  relayCommandedBadge,
  relayContactBadge,
  reportedAgeText,
  summariseLink,
  type LinkSummaryInput,
} from '@/utils/controllerView'
import type { HalowLink } from '@/types/controllers'
import { controllersExample, latchedPeerBack, patched, realOk } from './helpers/controllersFixtures'

const summary = (status: any, over: Partial<LinkSummaryInput> = {}) =>
  summariseLink({ status, stale: false, problem: 'none', ...over })

describe('summariseLink: one pill, never a fault hidden and never an unknown called fine', () => {
  it('ok on real hardware', () => {
    expect(summary(realOk())).toMatchObject({ id: 'ok', tone: 'ok', text: 'Peer ok', short: 'OK', simulated: false })
  })

  it('late is a warning, with its own words', () => {
    const late = patched(realOk(), { peer: { status: 'late', last_seen_age_ms: 450 } })
    expect(summary(late)).toMatchObject({ id: 'late', tone: 'warn', short: 'Late' })
  })

  it('lost is a fault', () => {
    const lost = patched(realOk(), { peer: { status: 'lost' }, failover: { state: 'peer_validated' } })
    expect(summary(lost)).toMatchObject({ id: 'lost', tone: 'fault', short: 'Lost' })
  })

  it('latched outranks everything, including a healthy peer', () => {
    expect(summary(latchedPeerBack())).toMatchObject({ id: 'latched', tone: 'fault', short: 'Latched' })
    expect(latchedPeerBack().peer.status).toBe('ok')
  })

  it('a heartbeat transport error is a fault', () => {
    const broken = patched(realOk(), { heartbeat: { state: 'error', error: 'bind failed' } })
    expect(summary(broken)).toMatchObject({ id: 'heartbeat-error', tone: 'fault' })
  })

  it('not configured is unknown, not ok', () => {
    expect(summary(controllersExample('unconfigured'))).toMatchObject({ id: 'not-configured', tone: 'unknown', short: 'Not set' })
  })

  it('simulated is its own tone, and a simulated fault stays a fault with a (sim) mark', () => {
    expect(summary(controllersExample('sim-ok'))).toMatchObject({ id: 'ok', tone: 'sim', text: 'Simulated ok' })
    const simLost = patched(controllersExample('sim-ok'), { peer: { status: 'lost' } })
    expect(summary(simLost)).toMatchObject({ id: 'lost', tone: 'fault', text: 'Peer lost (sim)', simulated: true })
  })

  describe('stale', () => {
    it('an ok reading that stopped arriving is no longer ok', () => {
      expect(summary(realOk(), { stale: true })).toMatchObject({ id: 'stale', tone: 'warn', stale: true })
    })
    it('a late reading that stopped arriving is stale too', () => {
      expect(summary(patched(realOk(), { peer: { status: 'late' } }), { stale: true })).toMatchObject({ id: 'stale' })
    })
    it('a fault keeps its tone and says it is stale', () => {
      expect(summary(controllersExample('peer-lost'), { stale: true })).toMatchObject({ id: 'latched', tone: 'fault', stale: true })
    })
  })

  describe('no status at all', () => {
    it('before the first answer', () => {
      expect(summary(null, { stale: true })).toMatchObject({ id: 'no-data', tone: 'unknown' })
    })
    it('after a failed request', () => {
      expect(summary(null, { problem: 'request-failed' })).toMatchObject({ id: 'request-failed', tone: 'unknown' })
    })
    it('after an unreadable answer', () => {
      expect(summary(null, { problem: 'bad-response' })).toMatchObject({ id: 'bad-response', tone: 'unknown' })
    })
  })

  it('a value nobody documented is unknown', () => {
    expect(summary(patched(realOk(), { peer: { status: 'degraded' } }))).toMatchObject({ id: 'unknown', tone: 'unknown' })
  })
})

describe('words for the other enumerations', () => {
  it('peer status', () => {
    expect(peerBadge('ok')).toMatchObject({ tone: 'ok' })
    expect(peerBadge('late')).toMatchObject({ tone: 'warn' })
    expect(peerBadge('lost')).toMatchObject({ tone: 'fault' })
    expect(peerBadge('not_configured')).toMatchObject({ tone: 'unknown' })
    expect(peerBadge('whatever')).toMatchObject({ tone: 'unknown' })
  })

  it('failover state', () => {
    expect(failoverBadge('fault_latched')).toMatchObject({ tone: 'fault', text: 'Fault latched' })
    expect(failoverBadge('not_configured')).toMatchObject({ tone: 'unknown', text: 'Not running' })
    expect(failoverBadge('nope')).toMatchObject({ tone: 'unknown' })
  })

  it('a missing age is "none received", never 0 ms', () => {
    expect(reportedAgeText(null)).toBe('none received')
    expect(reportedAgeText(0)).toBe('0 ms')
  })

  it('mux: not wired is unknown, a simulated pi is simulated', () => {
    expect(muxBadge('not_wired', false)).toMatchObject({ tone: 'unknown', text: 'Not wired' })
    expect(muxBadge('pi', true)).toMatchObject({ tone: 'sim' })
    expect(muxBadge('alta', false)).toMatchObject({ tone: 'warn' })
    expect(muxBadge('elsewhere', false)).toMatchObject({ tone: 'unknown' })
  })

  it('relays: commanded and contact are separate, and no read-back is not "open"', () => {
    expect(relayCommandedBadge('not_configured')).toMatchObject({ tone: 'unknown' })
    expect(relayCommandedBadge('not_wired')).toMatchObject({ tone: 'unknown' })
    expect(relayCommandedBadge('unknown')).toMatchObject({ tone: 'unknown' })
    expect(relayContactBadge('no_readback')).toMatchObject({ tone: 'unknown', text: 'No read-back' })
    expect(relayContactBadge('open')).toMatchObject({ tone: 'signal' })
    expect(relayContactBadge('closed')).toMatchObject({ tone: 'warn' })
  })
})

describe('HaLow state', () => {
  const link = (over: Partial<HalowLink>): HalowLink => ({
    ...controllersExample('sim-ok').halow.links.peer,
    ...over,
  })

  it('unavailable is the documented state, shown as unavailable', () => {
    expect(halowBadge(link({}))).toMatchObject({ tone: 'unknown', text: 'Unavailable', documented: true })
  })

  it('up is trusted only when association and reachability agree', () => {
    expect(halowBadge(link({ state: 'up', associated: true, peer_reachable: true }))).toMatchObject({ tone: 'ok' })
    expect(halowBadge(link({ state: 'up', associated: true, peer_reachable: false }))).toMatchObject({ tone: 'warn' })
    expect(halowBadge(link({ state: 'up' }))).toMatchObject({ tone: 'warn' })
  })

  it('degraded, down, unknown and an undocumented word', () => {
    expect(halowBadge(link({ state: 'degraded' }))).toMatchObject({ tone: 'warn', documented: true })
    expect(halowBadge(link({ state: 'down' }))).toMatchObject({ tone: 'fault' })
    expect(halowBadge(link({ state: 'unknown' }))).toMatchObject({ tone: 'unknown' })
    expect(halowBadge(link({ state: 'flapping' }))).toMatchObject({ tone: 'unknown', text: 'flapping', documented: false })
  })
})

describe('controllerSlots: Pi 5 left, Alta right, whichever one this backend is', () => {
  it('this backend is the primary', () => {
    const slots = controllerSlots(realOk())
    expect(slots.map((s) => s.side)).toEqual(['local', 'peer'])
    expect(slots.map((s) => s.title)).toEqual(['Pi 5', 'Libre Alta'])
  })

  it('this backend is the backup: the peer (the Pi 5) still comes first', () => {
    const onAlta = patched(realOk(), { local: { role: 'backup', name: null }, peer: { role: 'primary', name: null } })
    const slots = controllerSlots(onAlta)
    expect(slots.map((s) => s.side)).toEqual(['peer', 'local'])
    expect(slots.map((s) => s.title)).toEqual(['Raspberry Pi 5', 'Libre Alta'])
  })

  it('no role set: it does not guess; this backend stays first and is called by what it is', () => {
    const slots = controllerSlots(controllersExample('unconfigured'))
    expect(slots.map((s) => s.title)).toEqual(['This backend', 'The other controller'])
    expect(slots.every((s) => s.role === null)).toBe(true)
  })
})
