<template>
  <div class="ai-view">
    <div class="page-header">
      <h1>AI &amp; Model Control</h1>
      <p class="text-muted">Autonomous inference control, model deployment, and live metrics</p>
    </div>

    <div class="ai-grid">
      <!-- Autonomous AI control -->
      <div class="card">
        <div class="card-header">
          <h3>Autonomous AI Control</h3>
          <span class="badge" :class="statusBadge.cls" data-testid="ai-status-badge">{{ statusBadge.text }}</span>
        </div>
        <div class="card-body">
          <!-- A failed read is said out loud: no "LOADING…" forever, no default that looks like an answer. -->
          <p
            v-if="statusError"
            class="health-warn"
            role="alert"
            data-testid="ai-status-error"
          >
            Could not read the AI status ({{ statusError }}).
            <span v-if="status">What is shown is the last reading, {{ statusAgeText }} old.</span>
            <button
              class="link-btn"
              type="button"
              data-testid="ai-status-retry"
              @click="refreshAll"
            >
              Retry
            </button>
          </p>
          <div class="status-rows">
            <div class="row"><span>Mode</span><strong>{{ status?.mode ?? 'not reported' }}</strong></div>
            <div class="row"><span>Model loaded</span><strong data-testid="ai-model-loaded">{{ yn(status?.model_loaded) }}</strong></div>
            <div class="row">
              <span>Runs on the Hailo</span>
              <strong data-testid="ai-hailo">{{ hailoText }}</strong>
            </div>
            <div v-if="status?.hailo_temperature != null" class="row">
              <span>Hailo temp</span><strong>{{ status?.hailo_temperature?.toFixed(1) }} °C</strong>
            </div>
            <div class="row">
              <span>Inference</span>
              <strong data-testid="ai-inference">{{ inferenceText }}</strong>
            </div>
            <div class="row" :class="{ warn: status?.safety_engaged }">
              <span>Safety</span>
              <strong data-testid="ai-safety">{{ safetyText }}</strong>
            </div>
          </div>
          <!-- Not from a stale reading: the mower it calls standing may drive again by now. -->
          <p
            v-if="status?.obstacle_hold && !statusError"
            :class="['health-warn', { 'health-warn--wait': status.obstacle_hold.cause !== 'sensor' }]"
            :role="status.obstacle_hold.cause === 'sensor' ? 'alert' : 'status'"
            data-testid="ai-hold"
          >
            <strong>{{ HOLD_TITLE }}</strong> {{ holdText(status.obstacle_hold) }}
          </p>
          <div class="actions">
            <button class="btn btn-success" :disabled="busy || !status || status.enabled" @click="enableAI">Enable AI</button>
            <button class="btn btn-secondary" :disabled="busy || !status || !status.enabled" @click="disableAI">Disable AI</button>
          </div>
          <p v-if="status && !status.model_loaded" class="hint">
            No model is loaded — deploy a <code>.hef</code> below before autonomous mowing.
          </p>
          <p v-if="health && !health.healthy" class="health-warn">⚠️ {{ health.message }}</p>
        </div>
      </div>

      <!-- Deployed model -->
      <div class="card">
        <div class="card-header"><h3>Deployed Model</h3></div>
        <div class="card-body">
          <div class="status-rows">
            <div class="row"><span>Name</span><strong>{{ metrics?.model_name ?? 'not reported' }}</strong></div>
            <div class="row"><span>Version</span><strong>{{ metrics?.model_version ?? 'not reported' }}</strong></div>
            <div class="row">
              <span>Acceleration</span>
              <strong>{{ metrics ? (metrics.hardware_accelerated ? 'Hailo INT8' : 'CPU / simulation') : 'not reported' }}</strong>
            </div>
          </div>
          <div class="load-model">
            <!-- The Pi's own inventory first, so an operator picks a HEF that exists rather
                 than typing a path from memory; the free-text field stays for anything the
                 inventory cannot see (a model copied in but not linked yet). -->
            <label for="model-choice">Deploy a HEF on the Pi</label>
            <select
              id="model-choice"
              v-model="modelChoice"
              class="form-control"
              data-testid="ai-model-choice"
            >
              <option v-for="option in modelOptions" :key="option.value" :value="option.value">
                {{ option.label }}
              </option>
              <option value="__other__">Other path…</option>
            </select>
            <input
              v-if="modelChoice === '__other__' || modelOptions.length === 0"
              id="model-path"
              v-model="modelPath"
              type="text"
              class="form-control"
              placeholder="/apps/lawnberry-pi/data/hailo/models/yolo26s_yard1.hef"
            >
            <button class="btn btn-primary" :disabled="busy || !modelPath" @click="loadModel">Deploy</button>
          </div>
        </div>
      </div>

      <!-- Inference metrics -->
      <div class="card metrics-card">
        <div class="card-header">
          <h3>Inference Metrics</h3>
          <button class="btn btn-xs btn-secondary" :disabled="busy" @click="resetMetrics">Reset</button>
        </div>
        <div class="card-body">
          <p
            v-if="metricsError"
            class="health-warn"
            role="alert"
            data-testid="ai-metrics-error"
          >
            Could not read the inference metrics ({{ metricsError }}).
            <span v-if="metrics">These are the last ones read.</span>
            <button class="link-btn" type="button" @click="loadMetrics">Retry</button>
          </p>
          <div class="metric-grid">
            <MetricWidget label="Inferences" :value="metrics?.total_inferences ?? '—'" icon="🔁" />
            <MetricWidget
              label="Success rate"
              :value="pct(metrics?.success_rate)"
              unit="%"
              icon="✅"
              :variant="rateVariant"
            />
            <MetricWidget
              label="Avg latency"
              :value="fmt(metrics?.avg_inference_time_ms)"
              unit="ms"
              icon="⏱️"
              :variant="latVariant"
            />
            <MetricWidget
              label="FPS"
              :value="fmt(metrics?.inferences_per_second)"
              icon="🎞️"
              :variant="metrics?.meets_target_fps ? 'success' : 'warning'"
            />
            <MetricWidget
              label="Avg confidence"
              :value="pct(metrics?.avg_confidence)"
              unit="%"
              icon="🎯"
            />
            <MetricWidget
              label="Safety overrides"
              :value="metrics?.safety_overrides ?? '—'"
              icon="🛡️"
              :variant="(metrics?.safety_overrides ?? 0) > 0 ? 'warning' : 'info'"
            />
          </div>
        </div>
      </div>

      <!-- Both object detectors (GET /api/v2/ai/detectors, topic telemetry.detections); advisory. -->
      <DetectorsCard />

      <!-- The Alta's cut-line grid and the fitted line (GET /api/v2/ai/cutline); advisory. -->
      <CutlineCard />

      <!-- The Thor link and its training uploads (GET /api/v2/thor/{link,uploads}); read only. -->
      <ThorLinkCard />
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { useApiService } from '@/services/api'
import { useToastStore } from '@/stores/toast'
import { formatAge } from '@/utils/freshness'
import MetricWidget from '@/components/MetricWidget.vue'
import ThorLinkCard from '@/components/ai/ThorLinkCard.vue'
import { getOpsInventory } from '@/services/api'
import type { OpsModel } from '@/types/ops'
import type { ObstacleHold } from '@/types/control'
import { HOLD_TITLE, holdText } from '@/utils/missionText'
import DetectorsCard from '@/components/ai/DetectorsCard.vue'
import CutlineCard from '@/components/ai/CutlineCard.vue'

interface AIStatus {
  enabled: boolean
  mode: string
  model_loaded: boolean
  hailo_available: boolean
  hailo_temperature?: number | null
  using_hardware: boolean
  safety_engaged: boolean
  safety_reason?: string | null
  success_rate: number
  avg_latency_ms: number
  current_fps: number
  obstacle_hold?: ObstacleHold | null
}
interface AIMetrics {
  total_inferences: number
  safety_overrides: number
  avg_inference_time_ms: number
  inferences_per_second: number
  meets_target_fps: boolean
  success_rate: number
  avg_confidence: number
  model_name: string
  model_version: string
  hardware_accelerated: boolean
}
interface AIHealth {
  healthy: boolean
  message: string
}

const api = useApiService()
const status = ref<AIStatus | null>(null)
const metrics = ref<AIMetrics | null>(null)
const health = ref<AIHealth | null>(null)
const modelPath = ref('')
/** The Pi entries of GET /api/v2/ops/inventory, as deploy options; empty when it cannot read. */
const deployedModels = ref<OpsModel[]>([])
const modelChoice = ref<string>('__other__')
const busy = ref(false)
const toast = useToastStore()
let timer: ReturnType<typeof setInterval> | null = null

function notify(msg: string, ok = true) {
  toast.show(msg, ok ? 'success' : 'error')
}
function yn(v: boolean | undefined) {
  return v == null ? '—' : v ? 'Yes' : 'No'
}
function fmt(v: number | undefined | null) {
  return v == null ? '—' : v.toFixed(1)
}
function pct(v: number | undefined | null) {
  return v == null ? '—' : Math.round(v * 100)
}
function detail(e: unknown): string {
  return (e as { response?: { data?: { detail?: string } } })?.response?.data?.detail || ''
}

// What the card says about each reported fact. Nothing here is a default: a fact that was not
// read is "not reported", and "inference running" is derived only from enabled, model_loaded and current_fps.
const statusBadge = computed<{ text: string; cls: string }>(() => {
  if (statusError.value && !status.value) return { text: 'UNAVAILABLE', cls: 'badge-unknown' }
  if (!status.value) return { text: 'LOADING…', cls: 'badge-unknown' }
  if (statusError.value) return { text: status.value.enabled ? 'ENABLED (STALE)' : 'DISABLED (STALE)', cls: 'badge-unknown' }
  return status.value.enabled ? { text: 'ENABLED', cls: 'badge-on' } : { text: 'DISABLED', cls: 'badge-off' }
})
// Whether this model runs there. Whether the chip itself answers is on the detectors card.
const hailoText = computed(() => {
  const s = status.value
  if (!s) return 'not reported'
  return s.using_hardware ? 'Yes' : 'No'
})
const inferenceText = computed(() => {
  const s = status.value
  if (!s) return 'not reported'
  if (!s.enabled) return 'Not running: AI is disabled'
  if (!s.model_loaded) return 'Not running: no model loaded'
  return s.current_fps > 0 ? `Running, ${s.current_fps.toFixed(1)} per second` : 'Enabled, model loaded, no inferences yet'
})
const safetyText = computed(() => {
  const s = status.value
  if (!s) return 'not reported'
  if (s.safety_engaged) return s.safety_reason || 'engaged'
  return s.obstacle_hold ? 'obstacle stop holds' : 'clear'
})

const rateVariant = computed(() => {
  const r = metrics.value?.success_rate
  if (r == null) return 'info'
  return r >= 0.9 ? 'success' : r >= 0.7 ? 'warning' : 'danger'
})
const latVariant = computed(() => {
  const l = metrics.value?.avg_inference_time_ms
  if (l == null) return 'info'
  return l <= 100 ? 'success' : l <= 200 ? 'warning' : 'danger'
})

// A failed read keeps the last good one on screen, marked, and says so.
const statusError = ref<string | null>(null)
const metricsError = ref<string | null>(null)
const statusAt = ref<number | null>(null)
const nowMs = ref(Date.now())
const clock = setInterval(() => (nowMs.value = Date.now()), 1000)
const statusAgeText = computed(() => (statusAt.value === null ? 'never read' : formatAge(nowMs.value - statusAt.value)))

const reason = (e: unknown) => detail(e) || (e as { message?: string })?.message || 'no answer'

async function loadStatus() {
  try {
    const body = (await api.get('/api/v2/ai/status')).data
    if (!body || typeof body !== 'object' || typeof body.enabled !== 'boolean') {
      statusError.value = 'the answer was not an AI status'
      return
    }
    status.value = body
    statusAt.value = Date.now()
    nowMs.value = statusAt.value
    statusError.value = null
  } catch (e) {
    statusError.value = reason(e)
  }
}
async function loadMetrics() {
  try {
    const body = (await api.get('/api/v2/ai/metrics')).data
    if (!body || typeof body !== 'object' || typeof body.total_inferences !== 'number') {
      metricsError.value = 'the answer was not AI metrics'
      return
    }
    metrics.value = body
    metricsError.value = null
  } catch (e) {
    metricsError.value = reason(e)
  }
}
async function loadHealth() {
  try {
    health.value = (await api.get('/api/v2/ai/health')).data
  } catch {
    /* ignore */
  }
}
async function refreshAll() {
  await Promise.all([loadStatus(), loadMetrics(), loadHealth()])
}

async function enableAI() {
  busy.value = true
  try {
    // A refused start is an answer, not an error: success is false and message says why.
    const { data } = await api.post<{ success: boolean; message: string }>('/api/v2/ai/enable', { mode: 'ai_autonomous' })
    if (data.success) notify('AI autonomous control enabled')
    else toast.show(`AI not enabled: ${data.message.replace(/\.?$/, '.')}`, 'error', 6000)
    await refreshAll()
  } catch (e) {
    notify(detail(e) || 'Failed to enable AI', false)
  } finally {
    busy.value = false
  }
}
async function disableAI() {
  busy.value = true
  try {
    await api.post('/api/v2/ai/disable', {})
    notify('AI control disabled')
    await refreshAll()
  } catch (e) {
    notify(detail(e) || 'Failed to disable AI', false)
  } finally {
    busy.value = false
  }
}
const modelOptions = computed(() =>
  deployedModels.value
    .filter((model) => model.path)
    .map((model) => ({
      value: model.path as string,
      label: `${model.model ?? model.path} — ${model.state}${
        model.classes ? ` (${model.classes} classes)` : ''
      }`,
    }))
)

/** Keep the select and the deployable path in step; "Other path…" clears it for the text field. */
watch(modelChoice, (choice) => {
  modelPath.value = choice === '__other__' ? '' : choice
})

async function loadInventory() {
  try {
    const inventory = await getOpsInventory()
    deployedModels.value = inventory.models.filter((model) => model.host === 'pi5' && model.path)
    const deployed = deployedModels.value.find((model) => model.state === 'deployed')
    if (deployed?.path) modelChoice.value = deployed.path
  } catch {
    // The inventory is a convenience: the free-text path still deploys.
    deployedModels.value = []
    modelChoice.value = '__other__'
  }
}

async function loadModel() {
  busy.value = true
  try {
    const r = (await api.post('/api/v2/ai/model', { model_path: modelPath.value })).data
    notify(
      r?.success ? `Deployed ${r.model_name} v${r.model_version}` : r?.message || 'Model load failed',
      !!r?.success
    )
    await refreshAll()
  } catch (e) {
    notify(detail(e) || 'Failed to load model', false)
  } finally {
    busy.value = false
  }
}
async function resetMetrics() {
  busy.value = true
  try {
    await api.post('/api/v2/ai/metrics/reset', {})
    notify('Metrics reset')
    await loadMetrics()
  } catch {
    notify('Failed to reset metrics', false)
  } finally {
    busy.value = false
  }
}

onMounted(async () => {
  await Promise.all([refreshAll(), loadInventory()])
  timer = setInterval(refreshAll, 3000)
})
onUnmounted(() => {
  if (timer) clearInterval(timer)
  clearInterval(clock)
})
</script>

<style scoped>
.ai-view { padding: 0; }
.page-header { margin-bottom: 1.5rem; }
.page-header h1 { margin-bottom: 0.25rem; }
.ai-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 1.25rem;
}
.metrics-card { grid-column: 1 / -1; }
.card {
  background: linear-gradient(135deg, var(--surface-0) 0%, var(--panel-navy-hi) 30%, var(--panel-navy) 70%, var(--surface-0) 100%);
  border: 2px solid var(--signal-cyan);
  border-radius: 8px;
  backdrop-filter: blur(10px);
  box-shadow: 0 8px 32px rgb(var(--cyan-rgb) / calc(0.3 * var(--glow-alpha))), 0 0 20px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha))), inset 0 1px 0 rgba(255,255,255,0.1), inset 0 0 30px rgb(var(--cyan-rgb) / calc(0.05 * var(--glow-alpha)));
}
.card-header { display: flex; align-items: center; justify-content: space-between; padding: 1rem 1.25rem; border-bottom: 1px solid var(--signal-cyan); background: rgb(var(--cyan-rgb) / 0.1); }
.card-header h3 { margin: 0; font-size: 1.05rem; color: var(--signal-cyan); text-shadow: 0 0 10px rgb(var(--cyan-rgb) / calc(0.5 * var(--glow-alpha))); text-transform: uppercase; letter-spacing: 2px; }
.card-body { padding: 1.25rem; }
.status-rows { display: flex; flex-direction: column; gap: 0.5rem; margin-bottom: 1rem; }
.status-rows .row { display: flex; justify-content: space-between; gap: 1rem; }
.status-rows .row span { color: var(--text-muted); }
.status-rows .row.warn strong { color: var(--status-fault); }
.actions { display: flex; gap: 0.75rem; }
.hint { margin-top: 0.75rem; color: var(--text-muted); font-size: 0.9rem; }
.hint code { background: rgb(var(--cyan-rgb) / 0.08); color: var(--signal-cyan); padding: 0.05rem 0.3rem; border-radius: 4px; }
.health-warn { margin-top: 0.75rem; color: var(--status-fault); }
.health-warn--wait { color: var(--status-warn); }
.link-btn { background: none; border: none; padding: 0; color: var(--status-fault); cursor: pointer; text-decoration: underline; font: inherit; }
.text-muted { color: var(--text-muted); }
.load-model { display: flex; flex-direction: column; gap: 0.5rem; }
.load-model label { font-size: 0.9rem; color: var(--text-muted); }
.load-model .form-control {
  padding: 0.75rem;
  background: var(--surface-0);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  color: var(--text);
  font-family: inherit;
}
.load-model .form-control:focus {
  outline: none;
  border-color: var(--accent-green);
  box-shadow: 0 0 0 2px rgb(var(--mint-rgb) / calc(0.2 * var(--glow-alpha)));
}
.metric-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 1rem; }
.badge { padding: 0.25rem 0.6rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }
.badge-on { background: rgb(var(--green-rgb) / 0.15); color: var(--status-ok); border: 1px solid var(--status-ok); text-shadow: 0 0 10px rgb(var(--green-rgb) / calc(0.7 * var(--glow-alpha))); }
.badge-off { background: rgb(var(--ink-rgb) / 0.15); color: var(--text-muted); border: 1px solid var(--text-muted); }
.badge-unknown { background: transparent; color: var(--status-unknown); border: 1px dashed var(--status-unknown); }
.btn {
  padding: 0.75rem 1.5rem;
  border-radius: 6px;
  font-weight: 700;
  cursor: pointer;
  background: linear-gradient(135deg, var(--panel-navy-hi), var(--panel-navy), var(--panel-navy-lo));
  border: 2px solid var(--signal-cyan);
  color: var(--signal-cyan);
  font-family: inherit;
  text-transform: uppercase;
  letter-spacing: 2px;
  backdrop-filter: blur(10px);
  box-shadow: 0 4px 15px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha))), inset 0 1px 0 rgba(255,255,255,0.1);
  transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.btn:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--signal-cyan), var(--surface-0));
  color: var(--text-on-accent);
  box-shadow: 0 0 20px rgb(var(--cyan-rgb) / calc(0.8 * var(--glow-alpha)));
}
.btn:focus-visible { outline: 2px solid var(--accent-green); outline-offset: 2px; }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.btn-secondary { border-color: var(--text-muted); color: var(--text-muted); box-shadow: none; }
.btn-secondary:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--text-muted), var(--surface-0));
  color: var(--text-on-accent);
  box-shadow: 0 0 15px rgb(var(--ink-rgb) / 0.5);
}
.btn-success:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--status-ok), var(--surface-0));
  color: var(--text-on-accent);
  box-shadow: 0 0 20px rgb(var(--green-rgb) / calc(0.8 * var(--glow-alpha)));
}
.btn-xs { padding: 0.25rem 0.5rem; font-size: 0.75rem; min-height: 44px; min-width: 44px; }
</style>
