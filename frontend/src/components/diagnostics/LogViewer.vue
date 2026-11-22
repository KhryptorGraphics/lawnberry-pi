<template>
  <PanelCard title="Backend log" title-id="logs-title" data-testid="log-viewer">
    <template #badge>
      <StatusBadge
        v-if="following"
        :tone="paused ? 'unknown' : 'signal'"
        :text="paused ? 'Follow paused' : 'Following'"
        data-testid="log-follow-state"
      />
    </template>

    <form
      class="filters"
      role="search"
      aria-label="Filter the log"
      @submit.prevent
    >
      <label class="filter">
        <span>File</span>
        <select v-model="file" class="t-input" data-testid="log-file">
          <option v-for="id in LOG_FILE_IDS" :key="id" :value="id">{{ fileLabel(id) }}</option>
        </select>
      </label>
      <label class="filter">
        <span>Level</span>
        <select
          v-model="level"
          class="t-input"
          data-testid="log-level"
          aria-describedby="log-level-hint"
        >
          <option value="">All levels</option>
          <option v-for="l in LOG_LEVELS" :key="l" :value="l">{{ levelLabel(l) }}</option>
        </select>
      </label>
      <label class="filter filter--grow">
        <span>Search</span>
        <input
          v-model="query"
          class="t-input"
          type="search"
          :maxlength="MAX_QUERY_CHARS"
          autocomplete="off"
          spellcheck="false"
          data-testid="log-search"
          aria-describedby="log-search-hint"
        >
      </label>
      <label class="switch">
        <input
          v-model="following"
          type="checkbox"
          role="switch"
          data-testid="log-follow"
        >
        <span>Follow (every 3 s)</span>
      </label>
    </form>
    <p class="t-muted t-small t-text">
      <span id="log-level-hint">A level shows that level and above; lines without a level are hidden while one is
        chosen.</span>
      <span id="log-search-hint"> Search matches the redacted text, ignoring case, up to {{ MAX_QUERY_CHARS }}
        characters.</span>
    </p>

    <!-- Count-only announcement: the log region itself is never live. -->
    <span
      class="visually-hidden"
      role="status"
      aria-live="polite"
      data-testid="log-announce"
    >{{ announcement }}</span>

    <div
      v-if="error"
      class="t-alert"
      data-tone="fault"
      role="alert"
      data-testid="log-error"
    >
      <p class="t-alert__lead">{{ error }}</p>
      <button
        type="button"
        class="t-btn"
        data-testid="log-retry"
        @click="reload"
      >
        Retry
      </button>
    </div>

    <p
      v-else-if="loading && !lines.length"
      class="t-muted t-text"
      role="status"
      data-testid="log-loading"
    >
      Reading the log…
    </p>
    <p
      v-else-if="response && !response.exists"
      class="t-alert"
      data-tone="unknown"
      role="status"
      data-testid="log-missing"
    >
      No log file yet. The backend writes <code>{{ fileName(file) }}</code> once it has logged something there.
    </p>
    <template v-else-if="response">
      <p class="t-small t-text" data-testid="log-summary">
        {{ summaryText }}
        <span data-testid="log-redactions">{{ redactionText }}</span>
      </p>
      <p
        v-if="!lines.length"
        class="t-text"
        role="status"
        data-testid="log-empty"
      >
        {{ response.next_before !== null
          ? `No matching line in the newest ${scanText} scanned. Load older to search further back.`
          : 'No line matches.' }}
      </p>
    </template>

    <div
      v-show="lines.length"
      class="log"
      role="log"
      aria-live="off"
      aria-labelledby="logs-title"
      tabindex="0"
      data-testid="log-lines"
    >
      <ol class="log__list">
        <li
          v-for="line in lines"
          :key="line.offset"
          class="log__line"
          data-testid="log-line"
        >
          <div class="log__meta">
            <span
              v-if="line.level"
              class="log__level"
              :data-tone="levelTone(line.level)"
              data-testid="log-line-level"
            >{{ line.level }}</span>
            <span v-else class="log__level log__level--none">No level</span>
            <span v-if="line.timestamp" class="log__time">{{ line.timestamp }}</span>
            <span v-if="line.logger" class="log__logger">{{ line.logger }}</span>
          </div>
          <!-- Text only: a log line is never HTML. -->
          <p class="log__msg" :class="{ 'log__msg--raw': line.raw !== undefined }" data-testid="log-line-message">{{ line.message }}</p>
          <p v-if="line.message_truncated" class="t-muted t-small t-text">Cut at 2,000 characters by the backend.</p>
        </li>
      </ol>
    </div>

    <div v-if="response?.exists" class="actions">
      <button
        type="button"
        class="t-btn"
        :disabled="!canLoadOlder"
        :aria-describedby="olderWhy ? 'log-older-why' : undefined"
        data-testid="log-older"
        @click="loadOlder"
      >
        {{ loadingOlder ? 'Reading…' : 'Load older' }}
      </button>
      <span
        v-if="olderWhy"
        id="log-older-why"
        class="t-muted t-small"
        data-testid="log-older-why"
      >{{ olderWhy }}</span>
    </div>
  </PanelCard>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useApiService } from '@/services/api'
import { failureMessage } from '@/utils/apiError'
import PanelCard from '@/components/controllers/PanelCard.vue'
import StatusBadge from '@/components/controllers/StatusBadge.vue'
import {
  LOG_FILE_IDS,
  LOG_LEVELS,
  MAX_QUERY_CHARS,
  MAX_RENDERED_LINES,
  formatBytes,
  levelTone,
  type LogFileId,
  type LogLine,
  type LogsResponse,
} from './types'

const ENDPOINT = '/api/v2/diagnostics/logs'
const PAGE = 200
const FOLLOW_MS = 3000
const DEBOUNCE_MS = 300

const api = useApiService()

const file = ref<LogFileId>('current')
const level = ref('')
const query = ref('')
const following = ref(false)
const paused = ref(false)

const response = ref<LogsResponse | null>(null)
const lines = ref<LogLine[]>([])
const redactions = ref(0)
const nextBefore = ref<number | null>(null)
const loading = ref(false)
const loadingOlder = ref(false)
const error = ref<string | null>(null)
const announcement = ref('')

// Every request takes a ticket; an answer to an older ticket (a slow poll, a filter that
// has since changed) is dropped instead of overwriting what is on screen.
let ticket = 0

function url(params: { limit: number; before?: number | null }): string {
  const q = new URLSearchParams()
  // Only one of the fixed ids is ever sent.
  q.set('file', LOG_FILE_IDS.includes(file.value) ? file.value : 'current')
  if (level.value && (LOG_LEVELS as readonly string[]).includes(level.value)) q.set('level', level.value)
  const text = query.value.slice(0, MAX_QUERY_CHARS)
  if (text.trim()) q.set('q', text)
  q.set('limit', String(Math.min(Math.max(1, params.limit), MAX_RENDERED_LINES)))
  if (params.before !== undefined && params.before !== null) q.set('before', String(params.before))
  return `${ENDPOINT}?${q.toString()}`
}

async function fetchLogs(params: { limit: number; before?: number | null }) {
  const mine = ++ticket
  const body = (await api.get<LogsResponse>(url(params))).data
  if (!body || !Array.isArray(body.lines) || typeof body.exists !== 'boolean') {
    throw new Error('not a log page')
  }
  return mine === ticket ? body : null
}

function describe(e: unknown, what: string) {
  return e instanceof Error && e.message === 'not a log page'
    ? 'The mower answered, but not with a page of the log.'
    : failureMessage(e, what)
}

/** First page for the current filters: replaces what is shown. */
async function reload() {
  loading.value = true
  error.value = null
  announcement.value = ''
  const mine = ticket + 1
  try {
    const body = await fetchLogs({ limit: PAGE })
    if (!body) return
    response.value = body
    lines.value = body.lines.slice(0, MAX_RENDERED_LINES)
    redactions.value = body.redactions
    nextBefore.value = body.next_before
  } catch (e) {
    if (mine === ticket) error.value = describe(e, 'Could not read the log')
  } finally {
    // A newer request owns the flag once it has started.
    if (mine === ticket) loading.value = false
  }
}

async function loadOlder() {
  if (!canLoadOlder.value) return
  loadingOlder.value = true
  try {
    const room = MAX_RENDERED_LINES - lines.value.length
    const body = await fetchLogs({ limit: Math.min(PAGE, room), before: nextBefore.value })
    if (!body) return
    const known = new Set(lines.value.map((l) => l.offset))
    lines.value = [...lines.value, ...body.lines.filter((l) => !known.has(l.offset))].slice(0, MAX_RENDERED_LINES)
    // Older pages do not overlap, so their counts add up.
    redactions.value += body.redactions
    nextBefore.value = body.next_before
    response.value = body
    error.value = null
  } catch (e) {
    error.value = describe(e, 'Could not read older lines')
  } finally {
    loadingOlder.value = false
  }
}

/**
 * Follow: ask for the newest lines again, as many as are on screen, and show that answer
 * as it is. Its redaction count then covers exactly the lines shown.
 */
let polling = false
async function poll() {
  if (polling || document.hidden || loading.value || loadingOlder.value) return
  polling = true
  try {
    const top = lines.value[0]?.offset ?? -1
    const size = response.value?.size_bytes ?? 0
    const body = await fetchLogs({ limit: Math.max(PAGE, lines.value.length) })
    if (!body || !following.value) return
    // A rotated file starts again at offset 0: everything in it is new.
    const rotated = body.size_bytes < size
    const fresh = rotated ? body.lines.length : body.lines.filter((l) => l.offset > top).length
    response.value = body
    lines.value = body.lines.slice(0, MAX_RENDERED_LINES)
    redactions.value = body.redactions
    nextBefore.value = body.next_before
    error.value = null
    // Cleared on a quiet poll, so the same count twice in a row is announced again.
    announcement.value = fresh === 0 ? '' : fresh === 1 ? '1 new log line.' : `${fresh} new log lines.`
  } catch (e) {
    error.value = describe(e, 'Could not read the log')
  } finally {
    polling = false
  }
}

let timer: ReturnType<typeof setInterval> | null = null
function stopTimer() {
  if (timer) clearInterval(timer)
  timer = null
}
function syncFollow() {
  stopTimer()
  paused.value = following.value && document.hidden
  if (following.value && !document.hidden) {
    timer = setInterval(() => void poll(), FOLLOW_MS)
  }
}
function onVisibility() {
  const wasPaused = paused.value
  syncFollow()
  if (wasPaused && following.value && !document.hidden) void poll()
}

watch(following, (on) => {
  announcement.value = ''
  syncFollow()
  if (on) void poll()
})

let debounce: ReturnType<typeof setTimeout> | null = null
watch(query, (value) => {
  if (value.length > MAX_QUERY_CHARS) {
    query.value = value.slice(0, MAX_QUERY_CHARS)
    return
  }
  if (debounce) clearTimeout(debounce)
  debounce = setTimeout(() => void reload(), DEBOUNCE_MS)
})
watch([file, level], () => void reload())

onMounted(() => {
  document.addEventListener('visibilitychange', onVisibility)
  void reload()
})
onBeforeUnmount(() => {
  stopTimer()
  if (debounce) clearTimeout(debounce)
  document.removeEventListener('visibilitychange', onVisibility)
  ticket++ // drop any answer still on its way
})

// --- words ---
const FILE_NAMES: Record<LogFileId, string> = {
  current: 'lawnberry.log',
  '1': 'lawnberry.log.1',
  '2': 'lawnberry.log.2',
  '3': 'lawnberry.log.3',
  '4': 'lawnberry.log.4',
  '5': 'lawnberry.log.5',
}
function fileName(id: LogFileId) {
  return FILE_NAMES[id]
}
function fileLabel(id: LogFileId) {
  const name = id === 'current' ? 'Current log' : `Older log ${id}`
  const row = response.value?.files?.find((f) => f.id === id)
  if (!row) return name
  return row.exists ? `${name} (${formatBytes(row.size_bytes)})` : `${name} (none)`
}
function levelLabel(l: string) {
  return l === 'CRITICAL' ? 'Critical only' : `${l[0]}${l.slice(1).toLowerCase()} and above`
}

const scanText = computed(() => formatBytes(response.value?.limits?.max_bytes_scanned ?? 1048576))
const atCap = computed(() => lines.value.length >= MAX_RENDERED_LINES)
const canLoadOlder = computed(
  () => !following.value && !atCap.value && nextBefore.value !== null && !loadingOlder.value && !loading.value
)
const olderWhy = computed(() => {
  if (following.value) return 'Turn Follow off to load older lines.'
  if (atCap.value) return `${MAX_RENDERED_LINES} lines shown, the most this page keeps. Narrow the level or the search to see further back.`
  if (nextBefore.value === null && response.value?.exists) return 'This is the start of the file.'
  return null
})
const summaryText = computed(() => {
  const n = lines.value.length
  const shown = n === 1 ? '1 line' : `${n} lines`
  return `${shown}, newest first; at most ${MAX_RENDERED_LINES} are kept on screen.`
})
const redactionText = computed(() =>
  redactions.value === 1 ? '1 value hidden by the backend.' : `${redactions.value} values hidden by the backend.`
)

defineExpose({ reload, loadOlder, poll, file, level, query, following, lines })
</script>

<style scoped>
.filters {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 11rem), 1fr));
  gap: var(--space-sm) var(--space-md);
  align-items: end;
  margin: 0;
}
.filter {
  display: grid;
  gap: var(--space-xs);
  min-width: 0;
  font-size: var(--text-label);
}
.filter--grow {
  grid-column: span 2;
}
@media (max-width: 480px) {
  .filter--grow {
    grid-column: auto;
  }
}
.t-input {
  width: 100%;
  min-height: var(--touch-min);
  padding: 0 var(--space-sm);
  color: var(--text);
  background: var(--surface-0);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  font-size: 1rem;
}
.t-input:focus-visible,
.switch input:focus-visible,
.log:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: var(--focus-ring-offset);
}
.switch {
  display: inline-flex;
  align-items: center;
  gap: var(--space-sm);
  min-height: var(--touch-min);
  cursor: pointer;
}
.switch input {
  width: 1.25rem;
  height: 1.25rem;
  accent-color: var(--signal-cyan);
}
.log {
  max-height: 70vh;
  overflow-y: auto;
  overflow-x: hidden;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  background: var(--surface-0);
}
.log__list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.log__line {
  display: grid;
  gap: 2px;
  padding: var(--space-xs) var(--space-sm);
  border-bottom: 1px solid rgb(var(--cyan-rgb) / 0.15);
  min-width: 0;
}
.log__meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0 var(--space-sm);
  font-family: var(--font-mono);
  font-size: var(--text-small);
  color: var(--text-muted);
  min-width: 0;
}
.log__level {
  font-weight: 700;
  color: var(--tone, var(--text-muted));
}
.log__level[data-tone='fault'] {
  color: var(--status-fault-text);
}
.log__level--none {
  font-weight: 400;
  font-style: italic;
}
.log__time,
.log__logger {
  overflow-wrap: anywhere;
}
.log__msg {
  margin: 0;
  font-family: var(--font-mono);
  font-size: var(--text-small);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  word-break: break-word;
  min-width: 0;
}
.log__msg--raw {
  color: var(--text-muted);
}
.actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: var(--space-sm) var(--space-md);
}
.t-alert code,
.log code {
  font-family: var(--font-mono);
  overflow-wrap: anywhere;
}
</style>
