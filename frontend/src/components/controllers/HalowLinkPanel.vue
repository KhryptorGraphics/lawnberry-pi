<template>
  <PanelCard title="HaLow radio link" title-id="halow-title" :tone="null">
    <template #badge>
      <StatusBadge
        :tone="overall.tone"
        :text="overall.text"
        prefix="HaLow"
      />
    </template>
    <p class="t-text">
      Each controller has its own HaLow link to an access point, reported per controller. The check
      pings the access point and then one address behind it, both bound to the HaLow interface, so it
      measures the radio even while the routing table sends the house network's traffic over Wi-Fi.
    </p>
    <NotAvailable
      v-if="halow.state === 'unavailable'"
      kind="not-available"
      what="HaLow link status"
      :reason="halow.detail"
      action="Check the backend log for &quot;HaLow link service failed to start&quot;."
      data-testid="halow-unavailable"
    />
    <p v-else-if="!notConfigured" class="t-text t-muted" data-testid="halow-detail">{{ halow.detail }}</p>

    <NotAvailable
      v-if="notConfigured"
      kind="not-configured"
      what="HaLow link check"
      reason="The backend was not given the access point to probe."
      action="Run scripts/install_halow_routing.sh on the Pi 5 (it sets HALOW_PEER_ADDR) and restart lawnberry-backend."
      data-testid="halow-not-configured"
    />

    <div class="links">
      <section
        v-for="link in links"
        :key="link.slot.side"
        class="t-sub link"
        :aria-labelledby="`halow-${link.slot.side}-title`"
        :data-testid="`halow-${link.slot.side}`"
      >
        <h3 :id="`halow-${link.slot.side}-title`" class="t-sub__title">{{ link.slot.title }}</h3>
        <p>
          <StatusBadge :tone="link.view.tone" :text="link.view.text" prefix="HaLow link" />
        </p>
        <div v-if="link.slot.side === 'local' && link.link.state !== 'unavailable'" class="check">
          <button
            type="button"
            class="t-btn"
            data-testid="halow-check"
            :disabled="checking"
            @click="checkNow"
          >
            {{ checking ? 'Checking...' : 'Check now' }}
          </button>
          <p
            v-if="checkMessage"
            class="t-small t-text"
            :role="checkMessage.ok ? 'status' : 'alert'"
            :data-tone="checkMessage.ok ? 'ok' : 'fault'"
            data-testid="halow-check-message"
          >
            {{ checkMessage.text }}
          </p>
        </div>
        <p
          v-if="!link.view.documented && link.link.state !== 'unknown' && !KNOWN.has(link.link.state)"
          class="t-muted t-small t-text"
        >
          "{{ link.link.state }}" is not a state the controller API documents, so it is shown as reported and
          not treated as healthy.
        </p>
        <p
          v-if="cutOffBehindAp(link.link)"
          class="t-small t-text"
          data-tone="warn"
          data-testid="halow-cut-off"
        >
          The access point answers, nothing behind it does. This controller's radio works, and
          restarting the controller does not help: look at the access point and its way into the
          house network.
        </p>
        <p v-if="!link.showFields" class="t-muted t-text">No link report for this controller.</p>
        <dl v-else class="t-kv">
          <dt>Interface</dt>
          <dd>{{ link.link.interface ?? 'not reported' }}</dd>
          <dt>Associated</dt>
          <dd>{{ yesNoUnknown(link.link.associated) }}</dd>
          <dt>Access point</dt>
          <dd data-testid="halow-ssid">{{ link.link.ssid ?? notProbed(link.link) }}</dd>
          <dt>Access point BSSID</dt>
          <dd data-testid="halow-bssid">{{ link.link.bssid ?? notProbed(link.link) }}</dd>
          <dt>Expected access point</dt>
          <dd data-testid="halow-expected">{{ expectedAp(link.link.expected_ssid) }}</dd>
          <dt>On the expected access point</dt>
          <dd>{{ yesNoUnknown(link.link.on_expected_ap ?? null) }}</dd>
          <dt>Peer reachable</dt>
          <dd>{{ yesNoUnknown(link.link.peer_reachable) }}</dd>
          <dt>Probe address</dt>
          <dd data-testid="halow-probe">{{ link.link.peer_addr ?? 'not configured' }}</dd>
          <dt>Routing table's way to it</dt>
          <dd data-testid="halow-route">{{ route(link.link.route_dev) }}</dd>
          <dt>Answer from behind the access point</dt>
          <dd data-testid="halow-beyond">{{ beyond(link.link) }}</dd>
          <dt>Round trip</dt>
          <dd>{{ formatNumber(link.link.rtt_ms, 1, 'ms') }}</dd>
          <dt>Failed probes in a row</dt>
          <dd>{{ link.link.consecutive_failures ?? 'not reported' }}</dd>
          <dt>Reconnects tried</dt>
          <dd>{{ link.link.reconnect_attempts ?? 'not reported' }}</dd>
          <dt>Last error</dt>
          <dd>{{ link.link.last_error ?? 'none reported' }}</dd>
          <dt>State changed</dt>
          <dd>{{ when(link.link.last_change) }}</dd>
          <dt>Last checked</dt>
          <dd>{{ when(link.link.last_checked) }}</dd>
          <dt>Recovery</dt>
          <dd data-testid="halow-recovery-mode">{{ recoveryMode(link.link.recovery_mode) }}</dd>
          <dt>Recovery allowed</dt>
          <dd>{{ recoveryPermitted(link.link.recovery_permitted) }}</dd>
        </dl>
      </section>
    </div>
  </PanelCard>
</template>

<script setup lang="ts">
import NotAvailable from '@/components/ui/NotAvailable.vue'
import { computed, ref } from 'vue'
import { checkHalowLink } from '@/services/api'
import type { ControllersStatus, HalowLink } from '@/types/controllers'
import { describeApiFailure, failureText } from '@/utils/apiError'
import {
  controllerSlots,
  formatNumber,
  halowBadge,
  yesNoUnknown,
  type Badge,
  type ControllerSlot,
  type HalowView,
} from '@/utils/controllerView'
import PanelCard from './PanelCard.vue'
import StatusBadge from './StatusBadge.vue'

const props = defineProps<{ status: ControllersStatus }>()
/** A check ran: the page re-reads the controller status so every field is the fresh one. */
const emit = defineEmits<{ checked: [] }>()

const KNOWN = new Set(['unavailable', 'up', 'degraded', 'down', 'unknown'])
const halow = computed(() => props.status.halow)

interface LinkRow {
  slot: ControllerSlot
  link: HalowLink
  view: ReturnType<typeof halowBadge>
  showFields: boolean
}

function hasAnyValue(l: HalowLink): boolean {
  return [l.interface, l.associated, l.ssid ?? null, l.bssid ?? null, l.expected_ssid ?? null,
    l.on_expected_ap ?? null, l.peer_reachable, l.peer_addr, l.route_dev ?? null, l.beyond_addr ?? null, l.rtt_ms,
    l.consecutive_failures, l.reconnect_attempts, l.last_error, l.last_change, l.last_checked,
    l.recovery_mode ?? null, l.recovery_permitted ?? null].some((v) => v !== null)
}

/** The service's own words for "nothing was probed because nobody said what to probe". */
const PEER_NOT_CONFIGURED = 'peer not configured'

/** The one badge that is not a verdict: the check has no access point to measure against. */
const NOT_CONFIGURED_VIEW: HalowView = {
  tone: 'unknown',
  text: 'Not configured',
  short: 'Not configured',
  documented: true,
}

/**
 * True when the local link is unknown only because the backend was given no access point.
 *
 * That is a configuration gap on this host, not a radio fault, and the panel must say so: a
 * "Down"/"Unknown" badge sends an operator to the antenna for a missing environment variable.
 */
function peerNotConfigured(side: string, link: HalowLink): boolean {
  if (side !== 'local' || link.state !== 'unknown') return false
  return (props.status.halow.detail ?? '').includes(PEER_NOT_CONFIGURED)
}

const links = computed<LinkRow[]>(() =>
  controllerSlots(props.status).map((slot) => {
    const link = props.status.halow.links[slot.side]
    const view = peerNotConfigured(slot.side, link) ? NOT_CONFIGURED_VIEW : halowBadge(link)
    // 'unavailable' with nothing in it is one honest line, not ten "not reported" rows.
    return { slot, link, view, showFields: link.state !== 'unavailable' || hasAnyValue(link) }
  })
)

const notConfigured = computed<boolean>(() =>
  links.value.some((l) => peerNotConfigured(l.slot.side, l.link)),
)

const overall = computed<Badge>(() => {
  // A link nothing reports (the peer's, always) cannot pull a reported link's verdict down to
  // "Unavailable", nor can it count as up.
  const reported = links.value.filter((l) => l.link.state !== 'unavailable').map((l) => l.view)
  if (reported.length === 0) return { tone: 'unknown', text: 'Unavailable', short: 'Unavailable' }
  // A measured fault outranks the configuration gap: it is the newer, harder fact.
  if (notConfigured.value && !reported.some((v) => v.tone === 'fault')) {
    return { tone: 'unknown', text: 'Not configured', short: 'Not configured' }
  }
  const worst = reported.find((v) => v.tone === 'fault') ?? reported.find((v) => v.tone === 'warn') ?? reported.find((v) => v.tone === 'unknown')
  if (worst) return worst
  return reported.length === links.value.length
    ? { tone: 'ok', text: 'Both links up', short: 'Up' }
    : { tone: 'ok', text: 'This controller up, peer not reported', short: 'Up' }
})

// --- Check now: one read-only check of this controller's link (never a recovery) ---------------
const checking = ref(false)
const checkMessage = ref<{ ok: boolean; text: string } | null>(null)

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v)

async function checkNow() {
  checking.value = true
  checkMessage.value = null
  try {
    const body = await checkHalowLink()
    if (isRecord(body) && typeof body.state === 'string') {
      const why = typeof body.last_error === 'string' ? ` (${body.last_error})` : ''
      checkMessage.value = { ok: true, text: `Checked just now: ${body.state}${why}.` }
    } else {
      checkMessage.value = {
        ok: false,
        text: 'The mower answered, but the check result could not be read. The status shown is being re-read.',
      }
    }
    emit('checked')
  } catch (e) {
    checkMessage.value = { ok: false, text: failureText(describeApiFailure(e), 'HaLow check') }
  } finally {
    checking.value = false
  }
}

function notProbed(l: HalowLink): string {
  return l.associated === false ? 'not associated' : 'not reported'
}

function expectedAp(ssid: string | null | undefined): string {
  if (ssid === undefined) return 'not reported'
  return ssid ?? 'not configured, so the access point is not judged'
}

function route(dev: string | null | undefined): string {
  if (dev === undefined || dev === null) return 'not reported'
  return `${dev} (information only: another uplink to the same network is normal)`
}

/** Degraded for that reason alone: another access point than the expected one is the nearer fault. */
function cutOffBehindAp(l: HalowLink): boolean {
  return l.state === 'degraded' && l.peer_reachable === true && l.beyond_reachable === false &&
    l.on_expected_ap !== false
}

function beyond(l: HalowLink): string {
  if (l.beyond_reachable === undefined) return 'not reported'
  if (l.beyond_reachable === null) return 'not checked'
  if (l.beyond_reachable) return `yes, from ${l.beyond_addr}`
  const checks = l.beyond_failures === 1 ? '1 check' : `${l.beyond_failures ?? 'several'} checks`
  return `no, ${l.beyond_addr} has been silent for ${checks} in a row`
}

function recoveryMode(mode: string | null | undefined): string {
  if (mode === 'observe') return 'observe only: the privileged link service repairs it'
  if (mode === 'actuate') return 'this backend repairs it'
  return mode ?? 'not reported'
}

function recoveryPermitted(v: boolean | null | undefined): string {
  if (v === undefined) return 'not reported'
  return v === null ? 'not determined yet' : v ? 'yes' : 'no'
}

function when(iso: string | null): string {
  if (iso === null) return 'not reported'
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString([], { hour12: false })
}
</script>

<style scoped>
.links {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 18rem), 1fr));
  gap: var(--space-md);
}
.link + .link {
  padding-top: 0;
  border-top: 0;
}
.link {
  padding: var(--space-sm) var(--space-md);
  border: 1px solid rgb(var(--cyan-rgb) / 0.25);
  border-radius: var(--radius-md);
  align-content: start;
}
.link p {
  margin: 0;
}
.check {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-sm);
}
</style>
