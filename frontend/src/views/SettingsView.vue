<template>
  <div class="settings-view">
    <div class="page-header">
      <h1>Settings</h1>
      <p class="text-muted">
        What the backend stores, and when each change takes effect. Backend version, services, safety events and
        logs are on the <router-link to="/diagnostics">Diagnostics page</router-link>.
      </p>
    </div>

    <!-- A failed load stays on screen until it succeeds: a toast that fades is not a state. -->
    <div
      v-if="loadError"
      class="notice notice--fault"
      role="alert"
      data-testid="settings-load-error"
    >
      <strong>{{ loadError }}</strong>
      The fields below show defaults, not what is saved on the mower, so do not save from this page until it loads.
      <button
        type="button"
        class="btn btn-secondary"
        data-testid="settings-retry"
        @click="loadAllSettings"
      >
        Retry
      </button>
    </div>

    <p
      v-if="schemaState === 'failed'"
      class="notice notice--warn"
      role="status"
      data-testid="settings-schema-error"
    >
      <strong>{{ schemaError }}</strong>
      Saving still works, but this page cannot say when each change takes effect.
      <button type="button" class="btn btn-secondary" @click="loadSchema">Retry</button>
    </p>

    <!-- Settings Tabs; the Diagnostics link sits outside the tablist: it is a page, not a tab. -->
    <div class="tabs-row">
      <div class="settings-tabs" role="tablist" aria-label="Settings sections">
        <button
          v-for="(tab, idx) in tabs"
          :id="tab.id"
          :key="tab.id"
          :class="{ active: activeTab === tab.id }"
          class="tab-button"
          role="tab"
          :aria-selected="activeTab === tab.id"
          :tabindex="activeTab === tab.id ? 0 : -1"
          :aria-controls="`panel-${tab.id}`"
          @click="activeTab = tab.id"
          @keydown="(e) => onTabKeydown(e, idx)"
        >
          {{ tab.label }}
        </button>
      </div>
      <router-link to="/diagnostics" class="tab-button tab-link" data-testid="settings-diagnostics-link">
        Diagnostics
      </router-link>
    </div>

    <!-- System Settings -->
    <div
      v-if="activeTab === 'system'"
      :id="'panel-system'"
      class="settings-section"
      role="tabpanel"
      aria-labelledby="system"
    >
      <div class="card">
        <div class="card-header">
          <h3>System Settings</h3>
        </div>
        <div class="card-body">
          <div class="form-group">
            <label for="unit-system">Measurement Units</label>
            <select
              id="unit-system"
              v-model="systemSettings.ui.unit_system"
              class="form-control"
              :aria-invalid="!!fieldError('system', 'ui.unit_system')"
              :aria-describedby="describedBy('system', 'ui.unit_system', 'unit-system')"
            >
              <option value="metric">Metric (°C, m/s, meters)</option>
              <option value="imperial">Imperial (°F, mph, feet)</option>
            </select>
            <small id="unit-system-help" class="form-text text-muted">
              Controls how telemetry is displayed across the dashboard.
            </small>
            <p
              v-if="fieldError('system', 'ui.unit_system')"
              id="unit-system-error"
              class="field-error"
              data-testid="error-ui.unit_system"
            >
              {{ fieldError('system', 'ui.unit_system') }}
            </p>
            <AppliesNote id="unit-system-applies" :field="spec('system', 'ui.unit_system')" :schema-state="schemaState" />
          </div>

          <p class="hint" data-testid="system-removed">
            Device name, timezone and debug mode are not on this page any more: the backend stored them, but nothing
            on the mower read them.
          </p>

          <StoredSecrets
            v-model="secretWrites.system"
            group="system"
            :secrets="secrets.system"
            :unused-keys="UNUSED_SECRETS.system"
          />

          <button
            class="btn btn-primary"
            :disabled="saving !== null"
            aria-label="Save system settings"
            @click="saveSystemSettings"
          >
            {{ saving === 'system' ? 'Saving...' : 'Save System Settings' }}
          </button>
          <p
            v-if="saveState.system?.error"
            class="notice notice--fault save-state"
            role="alert"
            data-testid="save-error-system"
          >
            {{ saveState.system?.error }}
          </p>
          <p
            v-else-if="saveState.system?.ok"
            class="save-state save-state--ok"
            role="status"
            data-testid="save-ok-system"
          >
            {{ saveState.system?.ok }}
          </p>
        </div>
      </div>

      <!-- The backend's own profile (GET /api/v2/settings). Read here, not edited here. -->
      <div class="card" data-testid="backend-profile">
        <div class="card-header">
          <h3>Backend profile (read only)</h3>
        </div>
        <div class="card-body">
          <p
            v-if="profileError"
            class="notice notice--fault"
            role="alert"
            data-testid="profile-error"
          >
            <strong>Could not read the backend profile ({{ profileError }}).</strong>
            <button type="button" class="btn btn-secondary" @click="loadProfile">Retry</button>
          </p>
          <p v-else-if="!profile" class="text-muted" role="status">Reading the backend profile…</p>
          <dl v-else class="profile">
            <template v-for="row in profileRows" :key="row.key">
              <dt>{{ row.label }}</dt>
              <dd :data-testid="row.testid">
                <span>{{ row.value }}</span>
                <AppliesNote :id="`profile-${row.key}-applies`" :field="spec('system', row.key)" :schema-state="schemaState" />
              </dd>
            </template>
          </dl>
          <p class="hint">
            These come from the backend's settings profile and are set on the mower, not from this page. Whether
            the backend runs simulated right now is on the <router-link to="/diagnostics">Diagnostics page</router-link>.
          </p>
        </div>
      </div>
    </div>

    <!-- Security Settings -->
    <div
      v-if="activeTab === 'security'"
      :id="'panel-security'"
      class="settings-section"
      role="tabpanel"
      aria-labelledby="security"
    >
      <div class="card">
        <div class="card-header">
          <h3>Security Settings</h3>
        </div>
        <div class="card-body">
          <p class="notice notice--warn" data-testid="security-unapplied">
            <strong>Not enforced: authentication is off.</strong>
            Signing in always takes the operator credential, whatever this says. The level only picks how the
            manual-control unlock asks when a request names no method, and only Password works today. This
            deployment has authentication off by owner decision, so nobody signs in.
          </p>
          <div class="form-group">
            <label for="auth-level">Authentication Level</label>
            <select
              id="auth-level"
              v-model="securitySettings.level"
              class="form-control"
              :aria-invalid="!!fieldError('security', 'level')"
              :aria-describedby="describedBy('security', 'level', 'auth-level')"
            >
              <option value="password_only">Password Only</option>
              <option value="password_totp">Password + TOTP</option>
              <option value="google_auth">Google Authentication</option>
              <option value="cloudflare_tunnel_auth">Cloudflare Tunnel Auth</option>
            </select>
            <p
              v-if="fieldError('security', 'level')"
              id="auth-level-error"
              class="field-error"
              data-testid="error-level"
            >
              {{ fieldError('security', 'level') }}
            </p>
            <AppliesNote id="auth-level-applies" :field="spec('security', 'level')" :schema-state="schemaState" />
          </div>

          <p class="hint" data-testid="security-removed">
            Session timeout, require HTTPS and auto-lock are not on this page any more. The backend keeps them if
            an older page saved them, but nothing validates or reads them; a sign-in lasts 8 hours and a manual
            unlock 60 minutes, both built in.
          </p>

          <StoredSecrets
            v-model="secretWrites.security"
            group="security"
            :secrets="secrets.security"
            :unused-keys="UNUSED_SECRETS.security"
          />

          <button
            class="btn btn-primary"
            :disabled="saving !== null"
            aria-label="Save security settings"
            @click="saveSecuritySettings"
          >
            {{ saving === 'security' ? 'Saving...' : 'Save Security Settings' }}
          </button>
          <p
            v-if="saveState.security?.error"
            class="notice notice--fault save-state"
            role="alert"
            data-testid="save-error-security"
          >
            {{ saveState.security?.error }}
          </p>
          <p
            v-else-if="saveState.security?.ok"
            class="save-state save-state--ok"
            role="status"
            data-testid="save-ok-security"
          >
            {{ saveState.security?.ok }}
          </p>
        </div>
      </div>
    </div>

    <!-- Remote Access Settings -->
    <div
      v-if="activeTab === 'remote'"
      :id="'panel-remote'"
      class="settings-section"
      role="tabpanel"
      aria-labelledby="remote"
    >
      <div class="card">
        <div class="card-header">
          <h3>Remote Access Settings</h3>
        </div>
        <div class="card-body">
          <p class="notice notice--warn" data-testid="remote-unapplied">
            <strong>Saved, but it does not start or stop anything.</strong>
            The backend keeps the choice in its settings file under <code>provider</code>. Remote access itself
            runs from <code>config/remote_access.json</code> on the mower, so changing this page does not open or
            close a tunnel.
          </p>
          <div class="form-group">
            <label for="remote-method">Remote Access Method</label>
            <select
              id="remote-method"
              v-model="remoteSettings.provider"
              class="form-control"
              :aria-invalid="!!fieldError('remote', 'provider')"
              :aria-describedby="describedBy('remote', 'provider', 'remote-method')"
            >
              <option value="disabled">Disabled</option>
              <option value="cloudflare">Cloudflare Tunnel</option>
              <option value="ngrok">Ngrok</option>
              <option value="custom">Custom Domain</option>
            </select>
            <p
              v-if="fieldError('remote', 'provider')"
              id="remote-method-error"
              class="field-error"
              data-testid="error-provider"
            >
              {{ fieldError('remote', 'provider') }}
            </p>
            <AppliesNote id="remote-method-applies" :field="spec('remote', 'provider')" :schema-state="schemaState" />
          </div>

          <div class="form-group">
            <label>
              <input
                id="remote-access-toggle"
                v-model="remoteSettings.enabled"
                type="checkbox"
                class="form-check-input"
                name="remote-access"
                :aria-invalid="!!fieldError('remote', 'enabled')"
                :aria-describedby="describedBy('remote', 'enabled', 'remote-access-toggle')"
              >
              Enable Remote Access
            </label>
            <p
              v-if="fieldError('remote', 'enabled')"
              id="remote-access-toggle-error"
              class="field-error"
              data-testid="error-enabled"
            >
              {{ fieldError('remote', 'enabled') }}
            </p>
            <AppliesNote id="remote-access-toggle-applies" :field="spec('remote', 'enabled')" :schema-state="schemaState" />
          </div>

          <p class="hint" data-testid="remote-removed">
            Tunnel tokens, a custom domain and automatic TLS are not on this page any more. The backend keeps them
            if an older page saved them, but nothing validates or reads them.
          </p>

          <StoredSecrets
            v-model="secretWrites.remote"
            group="remote"
            :secrets="secrets.remote"
            :unused-keys="UNUSED_SECRETS.remote"
          />

          <button
            class="btn btn-primary"
            :disabled="saving !== null"
            aria-label="Save remote access settings"
            @click="saveRemoteSettings"
          >
            {{ saving === 'remote' ? 'Saving...' : 'Save Remote Access Settings' }}
          </button>
          <p
            v-if="saveState.remote?.error"
            class="notice notice--fault save-state"
            role="alert"
            data-testid="save-error-remote"
          >
            {{ saveState.remote?.error }}
          </p>
          <p
            v-else-if="saveState.remote?.ok"
            class="save-state save-state--ok"
            role="status"
            data-testid="save-ok-remote"
          >
            {{ saveState.remote?.ok }}
          </p>
        </div>
      </div>
    </div>

    <!-- Maps Settings: free and open imagery only (owner decision). -->
    <div
      v-if="activeTab === 'maps'"
      :id="'panel-maps'"
      class="settings-section"
      role="tabpanel"
      aria-labelledby="maps"
    >
      <div class="card">
        <div class="card-header">
          <h3>Maps Settings</h3>
        </div>
        <div class="card-body">
          <p class="form-text" data-testid="maps-open-only">
            Maps use free and open imagery only: USGS and USDA NAIP aerial pictures (public domain), OpenStreetMap
            and OpenTopoMap. No API key is needed.
          </p>
          <p v-if="mapsSettings.provider === 'google'" class="notice notice--warn" data-testid="maps-google-unused">
            <strong>The saved provider is Google Maps, and it is not used.</strong>
            The dashboard loads only the open imagery below. Saving here changes the style and leaves the saved
            provider as it is.
          </p>

          <div class="form-group">
            <label for="map-style">Map Style</label>
            <select
              id="map-style"
              v-model="mapsSettings.style"
              class="form-control"
              :aria-invalid="!!fieldError('maps', 'style')"
              :aria-describedby="describedBy('maps', 'style', 'map-style')"
            >
              <option v-for="s in MAP_STYLES" :key="s.value" :value="s.value">{{ s.label }}</option>
            </select>
            <small id="map-style-help" class="form-text text-muted">
              Maps open on this style. A sharp picture of the area you mow is downloaded on the
              <router-link to="/maps">Maps page</router-link>; until then the aerial styles show the USGS national
              picture, about 2 m per pixel.
            </small>
            <p
              v-if="fieldError('maps', 'style')"
              id="map-style-error"
              class="field-error"
              data-testid="error-style"
            >
              {{ fieldError('maps', 'style') }}
            </p>
            <AppliesNote id="map-style-applies" :field="spec('maps', 'style')" :schema-state="schemaState" />
          </div>

          <StoredSecrets
            v-model="secretWrites.maps"
            group="maps"
            :secrets="secrets.maps"
            :unused-keys="UNUSED_SECRETS.maps"
          />

          <button
            class="btn btn-primary"
            :disabled="saving !== null"
            aria-label="Save maps settings"
            @click="saveMapsSettings"
          >
            {{ saving === 'maps' ? 'Saving...' : 'Save Maps Settings' }}
          </button>
          <p
            v-if="saveState.maps?.error"
            class="notice notice--fault save-state"
            role="alert"
            data-testid="save-error-maps"
          >
            {{ saveState.maps?.error }}
          </p>
          <p
            v-else-if="saveState.maps?.ok"
            class="save-state save-state--ok"
            role="status"
            data-testid="save-ok-maps"
          >
            {{ saveState.maps?.ok }}
          </p>
        </div>
      </div>
    </div>

    <!-- GPS policy: the mission fix gate's limits (GET/PUT /api/v2/settings/gps-policy) -->
    <div
      v-if="activeTab === 'gps'"
      :id="'panel-gps'"
      class="settings-section"
      role="tabpanel"
      aria-labelledby="gps"
    >
      <GpsPolicyPanel :fields="schema?.groups?.gps_policy?.fields ?? []" :schema-state="schemaState" />
    </div>

    <!-- Camera picture: exposure and tone, applied to the running stream -->
    <div
      v-if="activeTab === 'camera'"
      id="panel-camera"
      class="settings-section"
      role="tabpanel"
      aria-labelledby="camera"
    >
      <CameraPictureCard />
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, watch, computed } from 'vue'
import { useApiService } from '@/services/api'
import { useToastStore } from '@/stores/toast'
import { usePreferencesStore } from '@/stores/preferences'
import { failureMessage } from '@/utils/apiError'
import AppliesNote from '@/components/settings/AppliesNote.vue'
import CameraPictureCard from '@/components/controls/CameraPictureCard.vue'
import GpsPolicyPanel from '@/components/settings/GpsPolicyPanel.vue'
import StoredSecrets from '@/components/settings/StoredSecrets.vue'
import { findSecrets, withSecretWrites, type SecretWrite, type StoredSecret } from '@/utils/secrets'
import {
  rejection,
  schemaField,
  type FieldErrors,
  type SchemaField,
  type SchemaState,
  type SettingsSchema,
} from '@/components/settings/settingsSchema'

const api = useApiService()
const toast = useToastStore()
const preferences = usePreferencesStore()
preferences.ensureInitialized()

type Group = 'system' | 'security' | 'remote' | 'maps'

// Keys and values below are the backend's own (backend/src/api/routers/settings.py). Every
// PUT is built from this list, never from the GET answer: the backend stores unknown keys
// as sent, so stale keys saved by older pages would otherwise be sent back forever.
const ENDPOINT: Record<Group, string> = {
  system: '/api/v2/settings/system',
  security: '/api/v2/settings/security',
  remote: '/api/v2/settings/remote-access',
  maps: '/api/v2/settings/maps',
}
const SCHEMA_GROUP: Record<Group, string> = {
  system: 'system',
  security: 'security',
  remote: 'remote_access',
  maps: 'maps',
}
const SHOWN: Record<Group, string[]> = {
  system: ['ui.unit_system', 'ui'],
  security: ['level'],
  remote: ['provider', 'enabled'],
  maps: ['style'],
}

const MAP_STYLES = [
  { value: 'satellite', label: 'Aerial (USGS / NAIP, public domain)' },
  { value: 'hybrid', label: 'Aerial with labels (USGS)' },
  { value: 'standard', label: 'Street map (OpenStreetMap)' },
  { value: 'terrain', label: 'Terrain (OpenTopoMap)' },
]

// State
const activeTab = ref('system')
const saving = ref<Group | null>(null)
const loadError = ref<string | null>(null)
const saveState = ref<Partial<Record<Group, { ok?: string; error?: string | null }>>>({})
const fieldErrors = ref<Partial<Record<Group, FieldErrors>>>({})

// GET /api/v2/settings/schema: when each key applies, never guessed.
const schema = ref<SettingsSchema | null>(null)
const schemaState = ref<SchemaState>('loading')
const schemaError = ref('')
async function loadSchema() {
  schemaState.value = 'loading'
  try {
    const body = (await api.get('/api/v2/settings/schema')).data
    if (!body || typeof body !== 'object' || !body.groups) throw new Error('not a schema')
    schema.value = body
    schemaState.value = 'ready'
  } catch (e) {
    schemaError.value =
      e instanceof Error && e.message === 'not a schema'
        ? 'The mower answered, but not with the settings schema.'
        : failureMessage(e, 'Could not read the settings schema')
    schemaState.value = 'failed'
  }
}

function spec(group: Group, key: string): SchemaField | null {
  return schemaField(schema.value, SCHEMA_GROUP[group], key)
}
function fieldError(group: Group, key: string): string | null {
  const byField = fieldErrors.value[group]?.byField ?? {}
  return byField[key] ?? (key.startsWith('ui.') ? byField.ui : undefined) ?? null
}
function describedBy(group: Group, key: string, id: string) {
  const help = group === 'system' || (group === 'maps' && key === 'style') ? `${id}-help` : null
  return [help, fieldError(group, key) ? `${id}-error` : null, `${id}-applies`].filter(Boolean).join(' ')
}

// GET /api/v2/settings: the backend's own profile, read-only here.
interface BackendProfile {
  profile_version?: string
  hardware?: { platform?: string; ai_accelerator?: string }
  network?: { hostname?: string; backend_port?: number }
  telemetry?: { cadence_hz?: number; latency_targets?: { pi5_ms?: number; pi4b_ms?: number } }
  simulation_mode?: boolean
  ai_acceleration?: string
}
const profile = ref<BackendProfile | null>(null)
const profileError = ref<string | null>(null)
async function loadProfile() {
  try {
    const body = (await api.get('/api/v2/settings')).data
    if (!body || typeof body !== 'object') throw new Error('not a settings profile')
    profile.value = body
    profileError.value = null
  } catch (e) {
    profileError.value = failureMessage(e, 'Backend profile').replace(/^Backend profile: /, '')
  }
}

const NR = 'not reported'
const profileRows = computed(() => {
  const p = profile.value ?? {}
  const t = p.telemetry ?? {}
  const unit = (v: number | undefined, u: string) => (v === undefined ? NR : `${v} ${u}`)
  return [
    { key: 'profile_version', label: 'Profile version', value: p.profile_version ?? NR },
    { key: 'hardware.platform', label: 'Platform', value: p.hardware?.platform ?? NR },
    {
      key: 'hardware.ai_accelerator',
      label: 'AI accelerator',
      value: p.hardware?.ai_accelerator ?? p.ai_acceleration ?? NR,
    },
    { key: 'network.hostname', label: 'Hostname', value: p.network?.hostname ?? NR },
    { key: 'network.backend_port', label: 'Backend port', value: p.network?.backend_port ?? NR },
    { key: 'telemetry.cadence_hz', label: 'Telemetry rate', value: unit(t.cadence_hz, 'Hz') },
    {
      key: 'telemetry.latency_targets.pi5_ms',
      label: 'Latency target, Pi 5',
      value: unit(t.latency_targets?.pi5_ms, 'ms'),
    },
    {
      key: 'telemetry.latency_targets.pi4b_ms',
      label: 'Latency target, Pi 4B',
      value: unit(t.latency_targets?.pi4b_ms, 'ms'),
    },
    {
      key: 'simulation_mode',
      label: 'Simulation mode (saved)',
      testid: 'profile-sim',
      // The schema: this only echoes SIM_MODE as it was when the profile was first written.
      value:
        p.simulation_mode === undefined
          ? NR
          : `${p.simulation_mode ? 'on' : 'off'}, as saved when the profile was created; not the live mode`,
    },
  ]
})

// Tabs configuration
const tabs = [
  { id: 'system', label: 'System' },
  { id: 'security', label: 'Security' },
  { id: 'remote', label: 'Remote Access' },
  { id: 'maps', label: 'Maps' },
  { id: 'gps', label: 'GPS Policy' },
  { id: 'camera', label: 'Camera' },
]

// Settings objects: only the keys the backend has.
const systemSettings = ref<{ ui: { unit_system: 'metric' | 'imperial' } }>({ ui: { unit_system: 'metric' } })
const securitySettings = ref({ level: 'password_only' })
const remoteSettings = ref({ provider: 'disabled', enabled: false })
// `provider` is shown (a saved "google" is not used), never sent.
// Secrets a group holds come back masked ({configured, hint}); they are listed, and only one the
// operator replaced or removed is ever sent. The rest are omitted, which the backend keeps.
const emptyByGroup = <T,>(make: () => T): Record<Group, T> => ({ system: make(), security: make(), remote: make(), maps: make() })
const secrets = ref(emptyByGroup<StoredSecret[]>(() => []))
const secretWrites = ref(emptyByGroup<Record<string, SecretWrite>>(() => ({})))
// Keys nothing reads (the backend's own schema says so): shown and removable, not replaceable.
const UNUSED_SECRETS: Record<Group, Record<string, string>> = {
  system: {},
  security: {},
  remote: {},
  maps: {
    api_key: 'Nothing uses this key: the maps load free and open imagery only. It can be removed.',
    google_api_key: 'Nothing uses this key: the maps load free and open imagery only. It can be removed.',
  },
}
const mapsSettings = ref({ provider: 'osm', style: 'satellite' })

const isObj = (v: unknown): v is Record<string, any> => !!v && typeof v === 'object'
const APPLY: Record<Group, (d: unknown) => void> = {
  system(d) {
    const u = isObj(d) && isObj(d.ui) ? d.ui.unit_system : undefined
    if (u === 'metric' || u === 'imperial') systemSettings.value.ui.unit_system = u
  },
  security(d) {
    if (isObj(d) && typeof d.level === 'string') securitySettings.value.level = d.level
  },
  remote(d) {
    if (!isObj(d)) return
    if (typeof d.provider === 'string') remoteSettings.value.provider = d.provider
    if (typeof d.enabled === 'boolean') remoteSettings.value.enabled = d.enabled
  },
  maps(d) {
    if (!isObj(d)) return
    if (typeof d.provider === 'string') mapsSettings.value.provider = d.provider
    if (typeof d.style === 'string') mapsSettings.value.style = d.style
  },
}
const PAYLOAD: Record<Group, () => Record<string, unknown>> = {
  system: () => ({ ui: { unit_system: systemSettings.value.ui.unit_system } }),
  security: () => ({ level: securitySettings.value.level }),
  remote: () => ({ provider: remoteSettings.value.provider, enabled: remoteSettings.value.enabled }),
  maps: () => ({ style: mapsSettings.value.style }),
}

watch(
  () => systemSettings.value.ui.unit_system,
  (value) => {
    if (value === 'metric' || value === 'imperial') {
      preferences.setUnitSystem(value)
    }
  },
  { immediate: true }
)

function applyGroup(group: Group, data: unknown) {
  APPLY[group](data)
  secrets.value[group] = findSecrets(data)
}

// Load settings
async function loadAllSettings() {
  try {
    const groups: Group[] = ['system', 'security', 'remote', 'maps']
    const answers = await Promise.all(groups.map((g) => api.get(ENDPOINT[g])))
    groups.forEach((g, i) => applyGroup(g, answers[i]?.data))
    loadError.value = null
    toast.show('Settings loaded', 'info', 2000)
  } catch (error) {
    console.error('Failed to load settings:', error)
    loadError.value = failureMessage(error, 'Could not load the saved settings')
    toast.show('Failed to load settings', 'error', 4000)
  }
}

/** PUT the group's own keys, then show what the backend now holds (a fresh GET). */
async function saveGroup(group: Group) {
  saving.value = group
  saveState.value = { ...saveState.value, [group]: undefined }
  fieldErrors.value = { ...fieldErrors.value, [group]: undefined }
  try {
    await api.put(ENDPOINT[group], withSecretWrites(PAYLOAD[group](), secretWrites.value[group]))
  } catch (error) {
    const r = rejection(error, 'Not saved', SHOWN[group])
    fieldErrors.value = { ...fieldErrors.value, [group]: r }
    saveState.value = { ...saveState.value, [group]: { error: r.general } }
    saving.value = null
    return
  }
  try {
    secretWrites.value[group] = {}
    applyGroup(group, (await api.get(ENDPOINT[group])).data)
    saveState.value = { ...saveState.value, [group]: { ok: 'Saved. The fields show what the backend now holds.' } }
  } catch (error) {
    saveState.value = {
      ...saveState.value,
      [group]: { error: failureMessage(error, 'Saved, but it could not be read back') },
    }
  } finally {
    saving.value = null
  }
}

const saveSystemSettings = () => saveGroup('system')
const saveSecuritySettings = () => saveGroup('security')
const saveRemoteSettings = () => saveGroup('remote')
const saveMapsSettings = () => saveGroup('maps')

onMounted(async () => {
  void loadSchema()
  await loadAllSettings()
  await loadProfile()
})

function onTabKeydown(e: KeyboardEvent, idx: number) {
  if (e.key === 'ArrowRight') {
    const next = (idx + 1) % tabs.length
    activeTab.value = tabs[next].id
    e.preventDefault()
  } else if (e.key === 'ArrowLeft') {
    const prev = (idx - 1 + tabs.length) % tabs.length
    activeTab.value = tabs[prev].id
    e.preventDefault()
  }
}
</script>

<style scoped>
.settings-view {
  padding: 0;
}

.page-header {
  margin-bottom: 2rem;
}

.page-header h1 {
  margin-bottom: 0.5rem;
}

.tabs-row {
  display: flex;
  flex-wrap: wrap;
  border-bottom: 2px solid var(--primary-dark);
  margin-bottom: 2rem;
}

.settings-tabs {
  display: flex;
  overflow-x: auto;
  min-width: 0;
}

.tab-button {
  background: none;
  border: none;
  padding: 1rem 2rem;
  color: var(--text-color);
  font-weight: 500;
  cursor: pointer;
  border-bottom: 3px solid transparent;
  transition: all 0.3s ease;
  white-space: nowrap;
}

/* The tabs and the Diagnostics link share one type, so the row reads as one control strip. */
.tab-button,
.tab-link {
  font-family: var(--font-sans);
  font-size: var(--text-label);
}

.tab-link {
  display: inline-flex;
  align-items: center;
  text-decoration: underline;
  text-underline-offset: 3px;
}

.tab-button:focus-visible {
  outline: 2px solid var(--accent-green);
  outline-offset: 2px;
}

.tab-button:hover {
  background-color: var(--primary-dark);
  color: var(--primary-light);
}

.tab-button.active {
  border-bottom-color: var(--accent-green);
  color: var(--accent-green);
  background-color: var(--primary-dark);
}

.settings-section {
  animation: slideIn 0.3s ease;
}

@keyframes slideIn {
  from {
    opacity: 0;
    transform: translateX(20px);
  }
  to {
    opacity: 1;
    transform: translateX(0);
  }
}

@media (prefers-reduced-motion: reduce) {
  .tab-button, .btn {
    transition: none !important;
  }
  .settings-section {
    animation: none !important;
  }
}

.card {
  background: var(--secondary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 8px;
  margin-bottom: 2rem;
}

.card-header {
  background: var(--primary-dark);
  padding: 1rem 1.5rem;
  border-bottom: 1px solid var(--primary-light);
  border-radius: 8px 8px 0 0;
}

.card-header h3 {
  margin: 0;
  color: var(--accent-green);
  font-size: 1.25rem;
}

.card-body {
  padding: 1.5rem;
}

.form-group {
  margin-bottom: 1.5rem;
}

.form-group label {
  display: block;
  margin-bottom: 0.5rem;
  color: var(--text-color);
  font-weight: 500;
}

.form-control {
  width: 100%;
  padding: 0.75rem;
  background: var(--primary-dark);
  border: 1px solid var(--primary-light);
  border-radius: 4px;
  color: var(--text-color);
  font-size: 1rem;
}

.form-control:focus {
  outline: none;
  border-color: var(--accent-green);
  box-shadow: 0 0 0 2px rgb(var(--mint-rgb) / calc(0.2 * var(--glow-alpha)));
}

.form-control[aria-invalid='true'] {
  border-color: var(--danger);
}

.form-check-input {
  margin-right: 0.5rem;
  width: auto;
}

.form-text {
  font-size: 0.875rem;
  color: var(--text-muted);
  margin-top: 0.25rem;
}

.field-error {
  margin: 0.25rem 0 0;
  color: var(--danger);
  overflow-wrap: anywhere;
}

.btn {
  padding: 0.75rem 1.5rem;
  border: none;
  border-radius: 4px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.3s ease;
}

.btn:focus-visible {
  outline: 2px solid var(--accent-green);
  outline-offset: 2px;
}

.btn-primary {
  background: var(--accent-green);
  color: var(--primary-dark);
}

.btn-primary:hover:not(:disabled) {
  background: var(--accent-green-hover);
  transform: translateY(-2px);
}

.btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.save-state {
  margin: 1rem 0 0;
  overflow-wrap: anywhere;
}
.save-state--ok {
  color: var(--accent-green);
}

@media (max-width: 768px) {
  .tabs-row,
  .settings-tabs {
    flex-direction: column;
    width: 100%;
  }

  .tab-button {
    padding: 0.75rem 1rem;
    text-align: left;
  }
}

.notice {
  margin: 0 0 1rem;
  padding: 0.75rem 1rem;
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-md);
  color: var(--text);
  overflow-wrap: anywhere;
}
.notice--fault { border-color: var(--danger); background: rgb(var(--danger-rgb) / 0.12); }
.notice--warn { border-color: var(--warning); background: rgb(var(--amber-rgb) / 0.12); }
.notice .btn { margin-left: 0.75rem; }
.notice code { font-family: var(--font-mono); }
.profile { display: grid; grid-template-columns: minmax(8rem, max-content) minmax(0, 1fr); gap: 0.25rem 1rem; margin: 0 0 1rem; }
.profile dt { color: var(--text-muted); }
.profile dd { margin: 0 0 0.5rem; overflow-wrap: anywhere; }
.hint { color: var(--text-muted); font-size: var(--text-label); }
@media (max-width: 480px) {
  .profile { grid-template-columns: minmax(0, 1fr); gap: 0; }
  .profile dd { margin-bottom: 0.75rem; }
}
</style>
