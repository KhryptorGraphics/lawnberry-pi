import { test, expect } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { MockSettingsExtra } from './utils/mock-settings-extra'
import { launchApp, resetAppStores } from './utils/test-setup'

test.describe('System settings persistence', () => {
  test.beforeEach(async ({ page }) => {
    await resetAppStores(page)
  })

  test('saves only the backend key and shows it again after a reload', async ({ page }) => {
    const backend = new MockBackend()
    backend.use(new MockSettingsExtra())

    await launchApp(page, backend, '/settings')

    const units = page.getByLabel('Measurement Units')
    await expect(units).toHaveValue('metric')
    await expect(page.locator('#unit-system-applies')).toHaveText('Applies immediately')
    // Fields the backend never had are gone.
    await expect(page.getByLabel('Timezone')).toHaveCount(0)
    await expect(page.getByLabel('Enable Debug Mode')).toHaveCount(0)

    await units.selectOption('imperial')
    await page.getByRole('button', { name: 'Save system settings' }).click()
    await expect(page.getByTestId('save-ok-system')).toBeVisible()

    const saveCall = backend
      .getRequests()
      .find((entry) => entry.method === 'PUT' && entry.path === '/api/v2/settings/system')
    expect(saveCall?.body).toEqual({ ui: { unit_system: 'imperial' } })

    await page.reload()
    await expect(page.getByLabel('Measurement Units')).toHaveValue('imperial')
    expect(backend.unknownRequests).toEqual([])
  })

  test('a value the backend refuses is shown beside its field in the backend words', async ({
    page,
  }) => {
    const backend = new MockBackend()
    backend.use(new MockSettingsExtra())
    await launchApp(page, backend, '/settings')
    await page.getByRole('tab', { name: 'Security' }).click()
    // A level the backend does not accept, as an old page or a hand edit could send it.
    await page.locator('#auth-level').evaluate((el: HTMLSelectElement) => {
      const o = document.createElement('option')
      o.value = 'none'
      o.textContent = 'none'
      el.appendChild(o)
      el.value = 'none'
      el.dispatchEvent(new Event('change'))
    })
    await page.getByRole('button', { name: 'Save security settings' }).click()
    await expect(page.locator('#auth-level-error')).toHaveText('Unsupported security level: none')
    await expect(page.locator('#auth-level')).toHaveAttribute('aria-invalid', 'true')
  })
})
