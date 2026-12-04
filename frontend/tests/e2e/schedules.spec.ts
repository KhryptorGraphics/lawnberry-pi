// Schedules, due reminders and job history, at both shell sizes, against the mocks
// that implement the real router rules (utils/mock-schedules.ts, utils/mock-history.ts).
// The one rule above all: a schedule only reminds. No start, resume or Quick Mow
// request ever leaves the page without a Start press, and that is asserted on the
// mock's request log in every test. With F3_SHOTS_DIR set it writes viewport captures.
import { test, expect, type Page } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { launchApp } from './utils/test-setup'

const SHOTS = process.env.F3_SHOTS_DIR
const SIZES = [
  { name: 'phone', width: 360, height: 740 },
  { name: 'desktop', width: 1280, height: 800 },
]
const MOTION =
  /\/planning\/jobs\/[^/]+\/(start|resume)$|\/navigation\/start$|\/missions\/[^/]+\/(start|resume)$/
const motionRequests = (backend: MockBackend) =>
  backend.getRequests().filter((r) => MOTION.test(r.path))
const ENGINE_OFF =
  'Cannot start: the engine is not running (crank it with the press-and-hold starter first).'
const NOT_AUTHORISED =
  'Cannot start: the tractor is not authorised (authorise it on the Tractor page first).'

/** No sideways page scroll, and the E-stop fully on screen, enabled and the topmost thing at its centre. */
async function expectShellIntact(page: Page) {
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth - document.documentElement.clientWidth
  )
  expect(overflow, 'no horizontal page scroll').toBeLessThanOrEqual(0)
  const button = page.getByTestId('estop-button')
  await expect(button).toBeEnabled()
  await expect(button).toBeInViewport({ ratio: 1 })
  const box = (await button.boundingBox())!
  await button.click({ trial: true, timeout: 3000 })
  const topmost = await page.evaluate(
    ([x, y]) => document.elementFromPoint(x, y)?.closest('[data-estop]') !== null,
    [box.x + box.width / 2, box.y + box.height / 2]
  )
  expect(topmost, 'E-stop is the topmost element at its centre').toBe(true)
}

const shot = async (page: Page, name: string, size: string) => {
  if (SHOTS) await page.screenshot({ path: `${SHOTS}/${name}-${size}.png` })
}

function seedJob(backend: MockBackend, id = 'job-1', name = 'Front lawn') {
  const job = {
    id,
    name,
    zones: ['front'],
    priority: 1,
    enabled: true,
    created_at: '2026-11-22T00:00:00Z',
  }
  backend.tractor.jobs.push(job)
  return job
}

for (const size of SIZES) {
  test.describe(`schedules ${size.name}`, () => {
    test.use({ viewport: { width: size.width, height: size.height } })

    test('create, refuse, edit, disable and delete a schedule', async ({ page }) => {
      const backend = new MockBackend()
      const job = seedJob(backend)
      await launchApp(page, backend, '/planning')
      await page.getByRole('tab', { name: 'Scheduling' }).click()
      await expect(page.getByTestId('schedules-statement')).toContainText(
        'Schedules remind; they never start the mower.'
      )
      await expect(page.getByTestId('schedules-empty')).toContainText('No schedules yet.')
      await expect(page.getByTestId('weather-readings')).toContainText('24.5 °C')
      await expect(page.getByTestId('weather-simulated')).toHaveText('Simulated')
      await expectShellIntact(page)
      await shot(page, 'scheduling-empty', size.name)
      await page
        .getByTestId('weather-card')
        .evaluate((el) => el.scrollIntoView({ block: 'center' }))
      await expect(page.getByTestId('weather-note')).toContainText(
        'No rain, wind or forecast source is configured.'
      )
      await shot(page, 'weather-card', size.name)
      await page
        .getByTestId('schedules-card')
        .evaluate((el) => el.scrollIntoView({ block: 'start' }))

      await page.getByTestId('schedule-new').click()
      const form = page.getByTestId('schedule-form')
      // Skip rules the weather cannot support: shown, locked, with the backend's reason.
      await expect(form.getByTestId('skip-raining-why')).toContainText('does not report rain')
      await expect(form.getByLabel('It is raining')).toBeDisabled()
      await form.getByTestId('schedule-save').click()
      await expect(form.getByTestId('error-name')).toHaveText(
        'Give the schedule a name of 1 to 80 characters.'
      )
      await expect(form.getByLabel('Name', { exact: true })).toHaveAttribute('aria-invalid', 'true')
      expect(
        backend.getRequests().some((r) => r.method === 'POST' && r.path === '/api/v2/schedules')
      ).toBe(false)

      await form.getByLabel('Name', { exact: true }).fill('Front weekly')
      await form.getByLabel('Mon', { exact: true }).check()
      await form.getByLabel('Thu', { exact: true }).check()
      await form.getByLabel('Time', { exact: true }).fill('07:30')
      await form.getByLabel('A planning job').check()
      await form.getByLabel('Planning job', { exact: true }).selectOption('job-1')
      // The job is deleted on the mower meanwhile: the backend refuses, beside the field.
      backend.tractor.jobs.splice(0)
      await form.getByTestId('schedule-save').click()
      await expect(form.getByTestId('error-job')).toHaveText("No planning job has the id 'job-1'.")
      await expect(form.getByLabel('Planning job', { exact: true })).toHaveAttribute(
        'aria-invalid',
        'true'
      )
      await form.getByTestId('error-job').scrollIntoViewIfNeeded()
      await expectShellIntact(page)
      await shot(page, 'scheduling-refused', size.name)

      backend.tractor.jobs.push(job)
      await form.getByTestId('schedule-save').click()
      const id = 'sched-1' // the mock's first id
      const item = page.getByTestId(`schedule-${id}`)
      await expect(item).toContainText('Mon, Thu at 07:30 UTC')
      await expect(item).toContainText('Planning job "Front lawn"')
      await expect(page.getByTestId(`schedule-next-${id}`)).toContainText(
        /07:30 UTC, (in|tomorrow)/
      )
      await item.scrollIntoViewIfNeeded()
      await expectShellIntact(page)
      await shot(page, 'scheduling-list', size.name)

      await item.getByRole('button', { name: 'Edit' }).click()
      await page.getByTestId('schedule-form').getByLabel('Time', { exact: true }).fill('18:05')
      await page.getByTestId('schedule-form').getByTestId('schedule-save').click()
      await expect(item).toContainText('Mon, Thu at 18:05 UTC')
      expect(
        backend
          .getRequests()
          .some((r) => r.method === 'PUT' && r.path === `/api/v2/schedules/${id}`)
      ).toBe(true)

      await page.getByTestId(`schedule-enabled-${id}`).uncheck()
      await expect(page.getByTestId(`schedule-next-${id}`)).toHaveText(
        'None: the schedule is disabled.'
      )
      expect(backend.getRequests().find((r) => r.method === 'PATCH')?.body).toEqual({
        enabled: false,
      })

      await page.getByTestId(`schedule-delete-${id}`).click()
      await page.getByRole('alertdialog').getByRole('button', { name: 'Delete schedule' }).click()
      await expect(page.getByTestId('schedules-empty')).toBeVisible()
      expect(backend.schedules.schedules).toEqual({})
      expect(motionRequests(backend)).toEqual([])
    })

    test('a due reminder raises the banner on another page; Acknowledge and Skip answer it', async ({
      page,
    }) => {
      const backend = new MockBackend()
      seedJob(backend)
      const a = backend.schedules.seedSchedule({
        name: 'Front weekly',
        job: { planning_job_id: 'job-1', zones: [], pattern: null },
      })
      const b = backend.schedules.seedSchedule({ name: 'Back strip', timezone: 'America/New_York' })
      const dueA = backend.schedules.makeDue(a.id)
      const dueB = backend.schedules.makeDue(b.id, { minutesAgo: 3 })
      await launchApp(page, backend, '/')

      const banner = page.getByTestId('due-banner')
      await expect(banner).toContainText(
        `Front weekly is due (${dueA.due_at_local.slice(11, 16)} UTC)`
      )
      await expect(banner).toContainText(
        `Back strip is due (${dueB.due_at_local.slice(11, 16)} America/New_York)`
      )
      await expect(page.getByTestId('due-announcement')).toContainText('Front weekly is due')
      // In the flow under the header: above the page, never over the dock.
      const bannerBox = (await banner.boundingBox())!
      const headerBox = (await page.locator('.app-header').boundingBox())!
      const dockBox = (await page.locator('.app-dock').boundingBox())!
      expect(bannerBox.y).toBeGreaterThanOrEqual(headerBox.y + headerBox.height - 1)
      expect(bannerBox.y + bannerBox.height).toBeLessThanOrEqual(dockBox.y)
      for (const name of ['Acknowledge', 'Skip', 'Open in Planning']) {
        const h = (await banner
          .getByRole(name === 'Open in Planning' ? 'link' : 'button', { name })
          .first()
          .boundingBox())!.height
        expect(h, `${name} is a 44 px target`).toBeGreaterThanOrEqual(44)
      }
      await expectShellIntact(page)
      await shot(page, 'due-banner', size.name)

      await page.getByTestId(`due-ack-${dueA.id}`).click()
      await expect(page.getByTestId(`due-banner-${dueA.id}`)).toHaveCount(0)
      expect(backend.schedules.dueItems.find((i) => i.id === dueA.id)?.status).toBe('acknowledged')
      await page.getByTestId(`due-skip-${dueB.id}`).click()
      await expect(banner).toHaveCount(0)
      expect(backend.schedules.dueItems.find((i) => i.id === dueB.id)).toMatchObject({
        status: 'skipped',
        note: 'Skipped by the operator.',
      })
      await expectShellIntact(page)
      expect(motionRequests(backend)).toEqual([])
    })

    test('"Open in Planning" lands on the reminder; Start uses the normal flow and its real refusals', async ({
      page,
    }) => {
      const backend = new MockBackend()
      seedJob(backend)
      backend.setTractorState({ authorized: true, engine: 'off' })
      const s = backend.schedules.seedSchedule({
        name: 'Front weekly',
        job: { planning_job_id: 'job-1', zones: [], pattern: null },
      })
      const due = backend.schedules.makeDue(s.id)
      await launchApp(page, backend, '/')

      await page.getByTestId(`due-open-${due.id}`).click()
      await expect(page).toHaveURL(new RegExp(`/planning\\?due=${due.id}`))
      const item = page.getByTestId(`due-item-${due.id}`)
      await expect(item).toBeFocused()
      await expect(item).toBeInViewport()
      // Engine not marked running: Start is locked and says why, in the backend's words.
      await expect(page.getByTestId(`due-start-${due.id}`)).toBeDisabled()
      await expect(page.getByTestId(`due-start-why-${due.id}`)).toHaveText(ENGINE_OFF)
      await expectShellIntact(page)
      await shot(page, 'planning-due-engine-off', size.name)
      expect(motionRequests(backend)).toEqual([])

      // Engine running but not authorised: the client does not pre-check that, the backend refuses.
      backend.setTractorState({ authorized: false, engine: 'running' })
      await expect(page.getByTestId(`due-start-${due.id}`)).toBeEnabled({ timeout: 10_000 })
      await page.getByTestId(`due-start-${due.id}`).click()
      await expect(page.getByText(`Job not started: ${NOT_AUTHORISED}`)).toBeVisible()
      expect(motionRequests(backend).map((r) => r.path)).toEqual([
        '/api/v2/planning/jobs/job-1/start',
      ])
      expect(backend.getRequests().some((r) => r.path.endsWith('/started'))).toBe(false)
      await expect(item).toBeVisible()
      await shot(page, 'planning-due-refused', size.name)

      // Authorised: the start is accepted and only then recorded on the reminder.
      backend.setTractorState({ authorized: true })
      await page.getByTestId(`due-start-${due.id}`).click()
      await expect(item).toHaveCount(0, { timeout: 10_000 })
      expect(motionRequests(backend)).toHaveLength(2)
      const started = backend
        .getRequests()
        .find((r) => r.path === `/api/v2/schedules/due/${due.id}/started`)
      expect(started?.body).toEqual({ planning_job_id: 'job-1', mission_id: 'mission-job-1' })
      expect(backend.schedules.dueItems[0]).toMatchObject({
        status: 'started',
        started: { planning_job_id: 'job-1', mission_id: 'mission-job-1' },
      })
      await expectShellIntact(page)
    })

    test('job history: empty, then a table that pages and stacks on a phone', async ({ page }) => {
      const backend = new MockBackend()
      await launchApp(page, backend, '/planning')
      await page.getByRole('tab', { name: 'History' }).click()
      await expect(page.getByTestId('history-empty')).toHaveText(
        'No finished runs recorded yet. A run appears here when a mission ends.'
      )
      await expect(page.getByTestId('history-recorder')).toContainText('every 2 s')
      await expectShellIntact(page)
      await shot(page, 'history-empty', size.name)

      for (let i = 0; i < 25; i++) {
        backend.history.addRun(
          i % 3 === 1
            ? {
                outcome: 'aborted',
                reason: 'estop',
                reason_detail: 'Emergency stop (tractor_api).',
                waypoints_reached: 12,
                completion_percentage: 30,
              }
            : i % 3 === 2
              ? {
                  outcome: 'failed',
                  reason: 'error',
                  reason_detail: 'Mission failed: simulated error.',
                  waypoints_reached: 3,
                  completion_percentage: 7.5,
                }
              : {}
        )
      }
      await page.getByTestId('history-card').getByRole('button', { name: 'Refresh' }).click()
      const table = page.getByTestId('history-table')
      await expect(table.locator('tbody tr')).toHaveCount(20)
      await expect(page.getByTestId('history-range')).toHaveText('1–20 of 25')
      await expect(table).toContainText('Paused by the E-stop.')
      await expect(table).toContainText('not reported')
      await expect(table).toContainText('not recorded')
      await expectShellIntact(page)
      if (size.width < 900) {
        await expect(table.locator('thead')).toHaveCSS('position', 'absolute') // stacked rows, labels inline
      }
      await shot(page, 'history-table', size.name)
      await page.getByTestId('history-next').click()
      await expect(page.getByTestId('history-range')).toHaveText('21–25 of 25')
      await expect(table.locator('tbody tr')).toHaveCount(5)
      await expect(page.getByTestId('history-next')).toBeDisabled()
      await page.getByTestId('history-prev').click()
      await expect(page.getByTestId('history-range')).toHaveText('1–20 of 25')
      await expectShellIntact(page)
      expect(motionRequests(backend)).toEqual([])
    })
  })
}
