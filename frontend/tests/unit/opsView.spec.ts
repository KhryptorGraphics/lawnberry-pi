// The /ops page: what is deployed on each host, the data captured, the stereo calibration's
// readiness, and the backup. The one action that needs a privilege must be visibly disabled
// and must show the backend's own 403 sentence when it refuses - "not enabled" and "failed"
// are different facts for an operator.
import { describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import * as api from '@/services/api'
import type { OpsInventory } from '@/types/ops'
import OpsView from '@/views/OpsView.vue'

vi.mock('@/services/api', () => ({
  getOpsInventory: vi.fn(),
  getRecordingSessions: vi.fn(),
  runOpsBackup: vi.fn(),
  checkOpsCalibration: vi.fn(),
  loadAiModel: vi.fn(),
  startCapture: vi.fn(),
  stopCapture: vi.fn(),
  startRecording: vi.fn(),
  stopRecording: vi.fn(),
}))

const INVENTORY: OpsInventory = {
  models: [
    {
      host: 'pi5',
      state: 'deployed',
      model: 'yolo26s_yard1',
      classes: 26,
      path: '/data/hailo/models/yolo26s_yard1.hef',
      sha256: 'a'.repeat(64),
      detail: 'sidecar yolo26s_yard1.json',
    },
    { host: 'thor', state: 'offline', model: 'yard_yolo26s.tflite', classes: null, path: null },
    { host: 'alta', state: 'not readable', model: null, classes: null, path: null },
  ],
  calibration: {
    path: 'config/stereo_calibration.yaml',
    present: false,
    rms: null,
    baseline_m: null,
    created_at: null,
    mount: { height_m: 0.62, pitch_down_deg: 14.5 },
    detail: 'config/stereo_calibration.yaml does not exist: run scripts/stereo_calibrate.py',
  },
  datasets: {
    recordings: 2,
    newest_recording_at: '2026-12-10T09:00:00Z',
    captures: 1,
    newest_capture_at: null,
    root: '/apps/lawnberry-pi/data',
  },
  backup: {
    path: '/apps/lawnberry-pi/backups',
    newest_at: null,
    count: 0,
    timer: 'lawnberry-backup.timer',
    next_run: null,
    privileged: false,
  },
}

let wrapper: VueWrapper | null = null

async function mountView(inventory: OpsInventory = INVENTORY) {
  vi.mocked(api.getOpsInventory).mockResolvedValue(inventory)
  vi.mocked(api.getRecordingSessions).mockResolvedValue({ sessions: [] })
  wrapper = mount(OpsView)
  await flushPromises()
  return wrapper
}

const text = (id: string) => wrapper!.get(`[data-testid="${id}"]`).text()

describe('Ops view', () => {
  it('lists each host with its model, class count and state', async () => {
    await mountView()
    expect(text('ops-model-pi5')).toContain('yolo26s_yard1')
    expect(text('ops-model-pi5')).toContain('26')
    expect(text('ops-model-pi5')).toContain('deployed')
    expect(text('ops-model-thor')).toContain('offline')
    expect(text('ops-model-alta')).toContain('not readable')
    // A sha is shortened; the full digest would swamp the row.
    expect(text('ops-model-pi5')).toContain('aaaaaaaaaaaa…')
  })

  it("says the property's name for the GPU machine, never the first property's", async () => {
    await mountView({ ...INVENTORY, gpu_host_name: 'V100 server' })
    expect(text('ops-model-thor')).toContain('V100 server')
    const page = wrapper?.text()
    expect(page).toContain('The calibration is run on the V100 server with')
    expect(page).not.toContain('Thor')
  })

  it('says what the calibration is missing instead of pretending it is ready', async () => {
    await mountView()
    expect(text('ops-calibration-path')).toContain('stereo_calibration.yaml')
    expect(text('ops-calibration-rms')).toContain('not reported')
    expect(text('ops-calibration-mount')).toContain('height_m=0.62')
    expect(wrapper!.text()).toContain('run scripts/stereo_calibrate.py')
  })

  it('reports the dataset counts and says when nothing was captured', async () => {
    await mountView()
    expect(text('ops-recordings')).toContain('2')
    expect(text('ops-captures')).toContain('never')
    expect(text('ops-no-sessions')).toContain('No sessions')
  })

  it('disables the backup button when the deployment did not opt in', async () => {
    await mountView()
    const button = wrapper!.get('[data-testid="ops-backup-now"]')
    expect(button.attributes('disabled')).toBeDefined()
    // The backend's own sentence, not a paraphrase: the operator greps the log for it.
    expect(text('ops-backup-hint')).toContain('OPS_ALLOW_PRIVILEGED is not enabled')
    expect(vi.mocked(api.runOpsBackup)).not.toHaveBeenCalled()
  })

  it('runs the backup when enabled and shows its result', async () => {
    const enabled = { ...INVENTORY, backup: { ...INVENTORY.backup, privileged: true } }
    await mountView(enabled)
    vi.mocked(api.runOpsBackup).mockResolvedValue({
      ok: true,
      exit: 0,
      last_line: 'backup complete',
    })
    await wrapper!.get('[data-testid="ops-backup-now"]').trigger('click')
    await flushPromises()
    expect(vi.mocked(api.runOpsBackup)).toHaveBeenCalledTimes(1)
    expect(text('ops-backup-message')).toContain('backup complete')
  })

  it("shows the backend's 403 sentence verbatim when it refuses", async () => {
    const enabled = { ...INVENTORY, backup: { ...INVENTORY.backup, privileged: true } }
    await mountView(enabled)
    vi.mocked(api.runOpsBackup).mockRejectedValue({
      isAxiosError: true,
      response: {
        status: 403,
        data: { detail: 'OPS_ALLOW_PRIVILEGED is not enabled' },
        headers: {},
      },
    })
    await wrapper!.get('[data-testid="ops-backup-now"]').trigger('click')
    await flushPromises()
    expect(text('ops-backup-message')).toContain('OPS_ALLOW_PRIVILEGED is not enabled')
    expect(wrapper!.get('[data-testid="ops-backup-message"]').attributes('data-tone')).toBe('fault')
  })

  it('reports the calibration check as ready or with its problems', async () => {
    await mountView()
    vi.mocked(api.checkOpsCalibration).mockResolvedValue({
      calibration: INVENTORY.calibration,
      detections_active: false,
      ready: false,
      problems: ['no calibration file', 'camera geometry not measured (hfov_deg null in thor_link.yaml)'],
    })
    await wrapper!.get('[data-testid="ops-calibration-check"]').trigger('click')
    await flushPromises()
    expect(text('ops-calibration-result')).toContain('no calibration file')
  })

  it('deploys a HEF path through the existing AI model endpoint', async () => {
    await mountView()
    vi.mocked(api.loadAiModel).mockResolvedValue({ success: true, model_name: 'yolo26s_yard1' })
    await wrapper!.get('[data-testid="ops-hef-input"]').setValue('/data/hailo/models/yolo26s_yard1.hef')
    await wrapper!.get('[data-testid="ops-deploy"]').trigger('click')
    await flushPromises()
    expect(vi.mocked(api.loadAiModel)).toHaveBeenCalledWith('/data/hailo/models/yolo26s_yard1.hef')
    expect(text('ops-deploy-message')).toContain('Deployed yolo26s_yard1')
  })

  it('says what a recording lacks, at the start and when it is stopped', async () => {
    await mountView()
    vi.mocked(api.startRecording).mockResolvedValue({ missing: ['Position: no current position'] })
    await wrapper!.get('[data-testid="ops-recording-start"]').trigger('click')
    await flushPromises()
    expect(text('ops-data-message')).toContain('Recording as session_')
    expect(text('ops-recording-missing')).toContain('Position: no current position')

    const line = 'Stereo camera: missing in 4 of 90 frames (The camera service is not running.)'
    vi.mocked(api.stopRecording).mockResolvedValue({ frame_count: 90, missing: [line] })
    await wrapper!.get('[data-testid="ops-recording-stop"]').trigger('click')
    await flushPromises()
    expect(text('ops-data-message')).toContain('90 frames')
    expect(text('ops-recording-missing')).toBe(line)
  })

  it('shows why a recording ended by itself, in the answer to Stop and in the list', async () => {
    const because = 'the disk has only 0.9 GB free'
    await mountView()
    vi.mocked(api.getRecordingSessions).mockResolvedValue({
      sessions: [{ session_id: 'a', name: 'back lawn', frame_count: 12, ended_because: because }],
    })
    await wrapper!.get('[data-testid="ops-capture-stop"]').trigger('click') // reloads the list
    await flushPromises()
    expect(text('ops-sessions')).toContain('12 frames')
    expect(text('ops-sessions')).toContain(because)

    const detail = `Not currently recording; the last recording ended by itself: ${because}`
    vi.mocked(api.stopRecording).mockRejectedValue({
      isAxiosError: true,
      response: { status: 400, data: { detail }, headers: {} },
    })
    await wrapper!.get('[data-testid="ops-recording-stop"]').trigger('click')
    await flushPromises()
    expect(text('ops-data-message')).toContain(because)
    expect(wrapper!.find('[data-testid="ops-recording-missing"]').exists()).toBe(false)
  })

  it('an unreadable inventory is an error with Retry, not an empty page', async () => {
    vi.mocked(api.getOpsInventory).mockRejectedValue({
      isAxiosError: true,
      response: { status: 503, data: { detail: 'database is down' }, headers: {} },
    })
    wrapper = mount(OpsView)
    await flushPromises()
    expect(text('ops-error')).toContain('database is down')
    expect(wrapper.find('[data-testid="ops-models-table"]').exists()).toBe(false)
  })
})
