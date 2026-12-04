// How many services the diagnostics summary reports as faulted, for the shell's status bar.
// Read only (GET /api/v2/diagnostics/summary). null = not known: the pill is then not shown,
// because the Link pill already says when the mower cannot be reached.
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useApiService } from '@/services/api'
import { serviceTone, type DiagnosticsSummary } from '@/components/diagnostics/types'

const POLL_MS = 30_000

export function useDiagnosticsFaults() {
  const faults = ref<number | null>(null)
  const names = ref<string[]>([])
  let timer: ReturnType<typeof setInterval> | null = null

  async function poll() {
    try {
      const body = (await useApiService().get('/api/v2/diagnostics/summary')).data as DiagnosticsSummary
      const rows = Array.isArray(body?.services) ? body.services.filter((r) => serviceTone(r) === 'fault') : null
      faults.value = rows ? rows.length : null
      names.value = rows ? rows.map((r) => r.name) : []
    } catch {
      faults.value = null
      names.value = []
    }
  }

  onMounted(() => {
    void poll()
    timer = setInterval(() => void poll(), POLL_MS)
  })
  onBeforeUnmount(() => {
    if (timer) clearInterval(timer)
  })
  return { faults, names, poll }
}
