/* eslint-disable @typescript-eslint/no-explicit-any -- fixtures are the contract document's JSON, patched loosely */
// The contract is a document (plan/2026-11-22-alignment/05-controller-api.md),
// and its JSON examples are produced by calling the backend. This test reads
// those examples out of the document and runs them through the guards in
// src/types/controllers.ts, so a change to the document that these types do
// not follow fails here. A missing document FAILS the test; it is never skipped.
import { describe, it, expect } from 'vitest'
import {
  controllersProblem,
  isControllersStatus,
  isPowerChannels,
  powerChannelsProblem,
  unknownControllerFields,
  unknownPowerFields,
} from '@/types/controllers'
import { summariseLink } from '@/utils/controllerView'
import { jsonBlocks, readContractDoc } from './helpers/contractDoc'

const doc = readContractDoc()
const sim = jsonBlocks(doc, '### 4.1')[0] as any
const unconfigured = jsonBlocks(doc, '### 4.2')[0] as any
const lost = jsonBlocks(doc, '### 4.3')[0] as any
const wsMessage = jsonBlocks(doc, '## 5.')[0] as any
const [powerSim, powerDown] = jsonBlocks(doc, '## 6.') as any[]

describe('05-controller-api.md examples through the type guards', () => {
  it.each([
    ['4.1 simulation, everything healthy', sim],
    ['4.2 real hardware, nothing configured', unconfigured],
    ['4.3 real hardware, peer lost and latched', lost],
    ['5 the WebSocket message `data`', wsMessage.data],
  ])('%s is a valid ControllersStatus with no field the types do not know', (_name, payload) => {
    expect(controllersProblem(payload)).toBeNull()
    expect(isControllersStatus(payload)).toBe(true)
    expect(unknownControllerFields(payload)).toEqual([])
  })

  it('the WebSocket envelope names the topic this app subscribes to', () => {
    expect(wsMessage.event).toBe('telemetry.data')
    expect(wsMessage.topic).toBe('telemetry.controllers')
  })

  it.each([
    ['6 simulation', powerSim],
    ['6 sensor manager not started', powerDown],
  ])('%s is a valid PowerChannels with no unknown field', (_name, payload) => {
    expect(powerChannelsProblem(payload)).toBeNull()
    expect(isPowerChannels(payload)).toBe(true)
    expect(unknownPowerFields(payload)).toEqual([])
  })

  it('the three documented situations mean what the document says', () => {
    expect(sim.simulated).toBe(true)
    expect(sim.peer.status).toBe('ok')
    expect(unconfigured.simulated).toBe(false)
    expect(unconfigured.peer.status).toBe('not_configured')
    expect(unconfigured.heartbeat.missing.length).toBeGreaterThan(0)
    expect(lost.peer.status).toBe('lost')
    expect(lost.failover.state).toBe('fault_latched')
    expect(lost.failover.action_taken).toBe('none')
    expect(lost.authority).toBe('observe')
  })

  it('summarises each documented situation without calling any of them fine by accident', () => {
    const s = (status: any, stale = false) => summariseLink({ status, stale, problem: 'none' })
    expect(s(sim)).toMatchObject({ id: 'ok', tone: 'sim', simulated: true })
    expect(s(unconfigured)).toMatchObject({ id: 'not-configured', tone: 'unknown' })
    expect(s(lost)).toMatchObject({ id: 'latched', tone: 'fault' })
  })
})

describe('the guards are not vacuous', () => {
  it('names the first missing field', () => {
    const broken = structuredClone(sim)
    delete broken.peer.status
    expect(controllersProblem(broken)).toBe('response.peer.status is missing')
  })

  it('rejects the wrong type for a documented field', () => {
    const broken = structuredClone(sim)
    broken.peer.received = '26'
    expect(controllersProblem(broken)).toBe('response.peer.received has an unexpected type')
  })

  it('rejects the shapes a failing proxy or a missing route produces', () => {
    for (const body of [undefined, null, {}, [], 'ok', '<html>502</html>', 42]) {
      expect(isControllersStatus(body), JSON.stringify(body)).toBe(false)
      expect(isPowerChannels(body), JSON.stringify(body)).toBe(false)
    }
  })

  it('accepts a field the backend adds later, and reports it', () => {
    const extended = structuredClone(sim)
    extended.peer.latency_ms = 3
    expect(isControllersStatus(extended)).toBe(true)
    expect(unknownControllerFields(extended)).toEqual(['response.peer.latency_ms'])
  })

  it('accepts a HaLow link from a backend older than the recovery fields', () => {
    const older = structuredClone(unconfigured)
    delete older.halow.links.local.recovery_mode
    delete older.halow.links.local.recovery_permitted
    expect(controllersProblem(older)).toBeNull()
    const wrong = structuredClone(unconfigured)
    wrong.halow.links.local.recovery_permitted = 'no'
    expect(controllersProblem(wrong)).toBe('response.halow.links.local.recovery_permitted has an unexpected type')
  })

  it('treats an enum value it does not know as unknown, never ok', () => {
    const odd = structuredClone(sim)
    odd.peer.status = 'degraded'
    odd.simulated = false
    expect(isControllersStatus(odd)).toBe(true)
    expect(summariseLink({ status: odd, stale: false, problem: 'none' })).toMatchObject({
      id: 'unknown',
      tone: 'unknown',
    })
  })

  it('rejects a power channel list with a bad channel', () => {
    const broken = structuredClone(powerSim)
    broken.channels[2].voltage_v = '12.6'
    expect(powerChannelsProblem(broken)).toBe('channels[2].voltage_v has an unexpected type')
  })
})
