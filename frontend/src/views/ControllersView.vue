<template>
  <div class="controllers-view" data-testid="controllers-view">
    <header class="page-head">
      <div class="page-head__text">
        <h1>Controllers</h1>
        <p class="t-muted t-text">
          Pi 5 (primary), Libre Alta (backup) and the link between them.
          <span data-testid="received-age">{{ receivedLine }}</span>
        </p>
      </div>
      <button
        type="button"
        class="t-btn"
        data-testid="controllers-refresh"
        :disabled="store.loading"
        @click="refresh"
      >
        {{ store.loading ? 'Reading…' : 'Refresh' }}
      </button>
    </header>

    <!-- State changes that matter are announced once, when they happen; not every tick. -->
    <span class="visually-hidden" role="status" aria-live="polite" data-testid="announce-polite">{{ announcement }}</span>
    <span class="visually-hidden" role="alert" data-testid="announce-alert">{{ alertAnnouncement }}</span>

    <div v-if="store.error" class="t-alert" data-tone="fault" role="alert" data-testid="controllers-error">
      <p class="t-alert__lead">{{ store.error.text }}</p>
      <p v-if="store.status" class="t-text">
        What is shown below was last received {{ receivedAgo }} ago and may not be current.
      </p>
      <p v-else class="t-text">
        Nothing is shown as ok while the controller status cannot be read.
      </p>
      <button type="button" class="t-btn" data-testid="controllers-retry" :disabled="store.loading" @click="refresh">
        {{ store.loading ? 'Reading…' : 'Retry' }}
      </button>
    </div>

    <p
      v-if="store.status && store.stale && !store.error"
      class="t-alert"
      data-tone="warn"
      role="status"
      data-testid="controllers-stale"
    >
      <span class="t-alert__lead">The controller status has stopped updating.</span>
      Last update {{ receivedAgo }} ago. What is shown below was true then; do not read it as current.
    </p>

    <p
      v-if="store.status?.simulated"
      class="t-alert"
      data-tone="sim"
      data-testid="controllers-simulated"
    >
      <span class="t-alert__lead">Simulated.</span>
      The peer, heartbeat, failover state and steering source below are a simulated peer (SIM_MODE), not the mower.
    </p>

    <!-- The backend's verdict wins: telemetry can carry roll and pitch while the cutoff has no reading. -->
    <TiltWarning
      :roll="safety.roll.value"
      :pitch="safety.pitch.value"
      :protection-active="tractor.state?.tilt_protection_active ?? null"
      :backend-detail="tractor.state?.tilt?.detail ?? null"
      dialect="terminal"
    />

    <div v-if="!store.status && !store.error" class="t-skeleton" role="status" data-testid="controllers-loading">
      <span class="visually-hidden">Reading the controller status…</span>
    </div>

    <template v-if="store.status">
      <NotConfiguredPanel v-if="store.status.heartbeat.state === 'not_configured'" :status="store.status" />

      <ControllerLinkPanel
        :status="store.status"
        :summary="store.summary"
        :received-age-ms="store.receivedAgeMs"
        :rearming="store.rearming"
        :rearm-message="rearmMessage"
        @rearm="onRearm"
      />

      <div class="pair">
        <ControllerCard
          v-for="controller in slots"
          :key="controller.side"
          :controller="controller"
          :status="store.status"
          :received-age-s="(store.receivedAgeMs ?? 0) / 1000"
        />
      </div>

      <ServoMuxPanel :mux="store.status.mux" />
      <HalowLinkPanel :status="store.status" @checked="refresh" />
    </template>

    <PowerChannelsPanel
      :data="power.data"
      :error="power.error"
      :received-age-s="power.receivedAgeS"
      @retry="power.refresh()"
    />
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useControllersStore } from '@/stores/controllers'
import { usePowerStore } from '@/stores/power'
import { useConfirmStore } from '@/stores/confirm'
import { useSafetyChain } from '@/composables/useSafetyChain'
import { controllerSlots, failoverBadge, type LinkSummaryId } from '@/utils/controllerView'
import { formatAge } from '@/utils/freshness'
import TiltWarning from '@/components/TiltWarning.vue'
import { useTractorStore } from '@/stores/tractor'
import ControllerLinkPanel from '@/components/controllers/ControllerLinkPanel.vue'
import ControllerCard from '@/components/controllers/ControllerCard.vue'
import ServoMuxPanel from '@/components/controllers/ServoMuxPanel.vue'
import HalowLinkPanel from '@/components/controllers/HalowLinkPanel.vue'
import PowerChannelsPanel from '@/components/controllers/PowerChannelsPanel.vue'
import NotConfiguredPanel from '@/components/controllers/NotConfiguredPanel.vue'

const store = useControllersStore()
const tractor = useTractorStore()
const power = usePowerStore()
const confirm = useConfirmStore()
const safety = useSafetyChain()

const slots = computed(() => (store.status ? controllerSlots(store.status) : []))
const receivedAgo = computed(() => (store.receivedAgeMs === null ? 'never' : formatAge(store.receivedAgeMs)))
const receivedLine = computed(() =>
  store.receivedAgeMs === null ? 'No update received yet.' : `Last update ${receivedAgo.value} ago.`
)

let stopPower: (() => void) | null = null
onMounted(() => {
  void store.fetchStatus()
  stopPower = power.watch()
})
onBeforeUnmount(() => stopPower?.())

function refresh() {
  void store.fetchStatus()
}

// --- re-arm ---------------------------------------------------------------
const rearmMessage = ref<{ ok: boolean; text: string } | null>(null)

async function onRearm() {
  rearmMessage.value = null
  const confirmed = await confirm.ask({
    title: 'Clear the latched peer fault?',
    message:
      (store.status?.authority === 'stop'
        ? 'After this the mower can be authorised again. Nothing moves by itself. '
        : 'This clears the fault shown on this backend and changes nothing on the mower. ') +
      'Do it only after you have inspected the mower and the other controller. The other controller keeps its own latch.',
    confirmLabel: 'Clear fault',
    cancelLabel: 'Keep latched',
    danger: true,
  })
  if (!confirmed) return
  const result = await store.rearm()
  if (result.ok) {
    const now = store.status ? failoverBadge(store.status.failover.state).text.toLowerCase() : 'unknown'
    rearmMessage.value = {
      ok: true,
      text: `Cleared on this backend. The failover state is now "${now}". Nothing on the mower changed, and the other controller keeps its own latch.`,
    }
  } else {
    rearmMessage.value = { ok: false, text: result.text }
  }
}

// A new latch after a re-arm must not sit under the old "cleared" message.
watch(
  () => store.summary.id,
  (id) => {
    if (id === 'latched') rearmMessage.value = null
  }
)

// --- announcements ----------------------------------------------------------
const announcement = ref('')
const alertAnnouncement = ref('')

const ALERT: Partial<Record<LinkSummaryId, string>> = {
  latched: 'Controller fault latched.',
  lost: 'Peer controller lost.',
  'heartbeat-error': 'Controller heartbeat error.',
}
const POLITE: Partial<Record<LinkSummaryId, string>> = {
  late: 'Peer controller is late.',
  stale: 'Controller status has stopped updating.',
  ok: 'Peer controller is ok.',
  'not-configured': 'Controller link is not configured.',
}
const NOT_A_STATUS: LinkSummaryId[] = ['no-data', 'request-failed', 'bad-response']

watch(
  () => store.summary.id,
  (id, previous) => {
    const alert = ALERT[id]
    if (alert) {
      alertAnnouncement.value = alert
      return
    }
    alertAnnouncement.value = ''
    // The first real status after load is the page appearing, not a change.
    if (NOT_A_STATUS.includes(previous)) return
    announcement.value = POLITE[id] ?? ''
  }
)
</script>

<style scoped>
.controllers-view {
  display: grid;
  gap: var(--space-md);
  min-width: 0;
  color: var(--text);
}

.page-head {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: var(--space-sm) var(--space-md);
}
.page-head__text {
  min-width: 0;
}
.page-head h1 {
  margin: 0 0 var(--space-xs);
  overflow-wrap: anywhere;
}

.pair {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 22rem), 1fr));
  gap: var(--space-md);
  align-items: start;
}
</style>
