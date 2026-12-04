// Stored secrets on Settings, against a mock that masks and keeps secrets as the backend does
// (backend/src/core/log_redaction.py: mask_secrets, keep_secrets).
import { test, expect } from '@playwright/test'
import { MockBackend } from './utils/mock-backend'
import { MockSettingsExtra } from './utils/mock-settings-extra'
import { launchApp } from './utils/test-setup'

const TOKEN = 'cf-tunnel-token-abcdef9f3c'

for (const size of [
  { width: 360, height: 740 },
  { width: 1280, height: 800 },
]) {
  test(`a stored secret is shown masked, kept by other saves and replaced on request at ${size.width}x${size.height}`, async ({ page }) => {
    await page.setViewportSize(size)
    const backend = new MockBackend()
    backend.use(new MockSettingsExtra())
    backend.seedSettings('remote', { cloudflare_token: TOKEN, ngrok_token: '' })
    backend.seedSettings('maps', { api_key: 'AIzaSyD-old-google-key-ZYXW' })
    await launchApp(page, backend, '/settings')

    await page.getByRole('tab', { name: 'Remote Access' }).click()
    await expect(page.getByTestId('secret-cloudflare_token-state')).toHaveText('Configured ••••9f3c')
    await expect(page.getByTestId('secret-ngrok_token-state')).toHaveText('Not configured')
    await expect(page.locator('body')).not.toContainText(TOKEN)

    // Saving the other fields keeps the stored secret.
    await page.getByLabel('Enable Remote Access').check()
    await page.getByRole('button', { name: 'Save remote access settings' }).click()
    await expect(page.getByTestId('save-ok-remote')).toBeVisible()
    expect(backend.storedSettings('remote').cloudflare_token).toBe(TOKEN)
    const first = backend.getRequests().filter((r) => r.method === 'PUT' && r.path === '/api/v2/settings/remote-access').at(-1)
    expect(first?.body).toEqual({ provider: 'disabled', enabled: true })

    // Replace: a password field, sent once, never shown again.
    await page.getByRole('button', { name: 'Replace cloudflare token' }).click()
    const input = page.getByLabel('New value for cloudflare token')
    await expect(input).toHaveAttribute('type', 'password')
    await input.fill('a-new-tunnel-token-7777')
    await page.getByTestId('secret-cloudflare_token-use').click()
    await page.getByRole('button', { name: 'Save remote access settings' }).click()
    await expect(page.getByTestId('secret-cloudflare_token-state')).toHaveText('Configured ••••7777')
    expect(backend.storedSettings('remote').cloudflare_token).toBe('a-new-tunnel-token-7777')
    await expect(page.locator('body')).not.toContainText('a-new-tunnel-token-7777')

    // The maps key nothing uses: shown, removable, no field for a new one.
    await page.getByRole('tab', { name: 'Maps' }).click()
    await expect(page.getByTestId('secret-api_key-state')).toHaveText('Configured ••••ZYXW')
    await expect(page.getByTestId('secret-api_key-replace')).toHaveCount(0)
    await page.getByRole('button', { name: 'Save maps settings' }).click()
    await expect(page.getByTestId('save-ok-maps')).toBeVisible()
    expect(backend.storedSettings('maps').api_key).toBe('AIzaSyD-old-google-key-ZYXW')
    await page.getByRole('button', { name: 'Remove api key' }).click()
    await page.getByRole('button', { name: 'Save maps settings' }).click()
    await expect(page.getByTestId('secrets-maps')).toContainText('Not configured')
    expect(backend.storedSettings('maps').api_key).toBeNull()

    // Nothing is wider than the phone.
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true)
    expect(backend.unknownRequests).toEqual([])
  })
}
