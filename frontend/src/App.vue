<template>
  <div class="retro-app" :data-telemetry="freshness.state" :data-mode="systemStore.dataMode">
    <div class="retro-grid-bg" aria-hidden="true" />
    <TopProgress />
    <header class="app-header">
      <a class="skip-link" href="#main-content">Skip to content</a>
      <nav class="navbar" aria-label="Primary">
        <div class="nav-brand">
          <img :src="logoUrl"
               alt=""
               class="logo"
               width="40"
               height="40"
          >
          <span class="retro-title">LawnBerry Pi</span>
        </div>
        <button
          class="nav-hamburger"
          type="button"
          aria-label="Menu"
          :aria-expanded="navOpen"
          aria-controls="primary-nav-links"
          @click="navOpen = !navOpen"
        >
          <span /><span /><span />
        </button>
        <div
          id="primary-nav-links"
          class="nav-links"
          :class="{ open: navOpen }"
          @click="navOpen = false"
        >
          <router-link
            v-for="item in NAV_ITEMS"
            :key="item.path"
            :to="item.path"
            class="nav-link"
          >
            {{ item.name }}
          </router-link>
        </div>
        <div class="nav-user" :class="{ open: navOpen }">
          <button
            class="theme-toggle"
            type="button"
            :aria-pressed="theme === 'pro'"
            title="High-contrast display for bright sunlight"
            @click="toggleTheme"
          >
            Sunlight
          </button>
          <UserMenu v-if="user" />
          <router-link v-else to="/login" class="login-link">Sign In</router-link>
        </div>
      </nav>
    </header>

    <DueBanner />

    <main id="main-content" class="app-main">
      <router-view />
    </main>

    <ToastHost />
    <ConfirmDialog />
    <CommandPalette />

    <!--
      The dock is fixed to the bottom of the viewport on every route and sits
      above every menu and modal (--z-dock), so the E-stop is never covered.
    -->
    <footer
      ref="dockRef"
      class="app-dock"
    >
      <div class="dock-inner">
        <StatusBar
          :connection="systemStore.connectionStatus"
          :data-mode="systemStore.dataMode"
          :estop-latched="tractorStore.estopLatched"
          :stop-unconfirmed="tractorStore.stopUnconfirmed"
          :freshness="freshness"
          :controllers="controllersStore.summary"
          :due-count="dueCount"
          :diag-faults="diagnostics.faults.value"
          :diag-names="diagnostics.names.value"
        />
        <EStopControl />
      </div>
    </footer>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useAuthStore } from './stores/auth'
import { useSystemStore } from './stores/system'
import { useTractorStore } from './stores/tractor'
import { useControllersStore } from './stores/controllers'
import { usePreferencesStore } from './stores/preferences'
import UserMenu from './components/UserMenu.vue'
import ToastHost from './components/ToastHost.vue'
import ConfirmDialog from './components/ui/ConfirmDialog.vue'
import CommandPalette from './components/CommandPalette.vue'
import TopProgress from './components/TopProgress.vue'
import StatusBar from './components/shell/StatusBar.vue'
import EStopControl from './components/shell/EStopControl.vue'
import DueBanner from './components/shell/DueBanner.vue'
import { useSchedulesStore } from './stores/schedules'
import { useDiagnosticsFaults } from './composables/useDiagnosticsFaults'
import { NAV_ITEMS } from './router/nav'
import { telemetryFreshness } from './utils/freshness'
import logoUrl from '@/assets/logo.webp'

const authStore = useAuthStore()
const systemStore = useSystemStore()
const tractorStore = useTractorStore()
const controllersStore = useControllersStore()
const preferencesStore = usePreferencesStore()
// Polls GET /schedules/due for the "due" banner. Reads only; it starts nothing.
const schedulesStore = useSchedulesStore()
const dueCount = computed(() => schedulesStore.due.filter((i) => i.status === 'due').length)
// Service faults for the status bar (GET /diagnostics/summary, read only).
const diagnostics = useDiagnosticsFaults()
const navOpen = ref(false)

// Overlays stop above the dock (see --dock-height users); its height changes
// with the viewport and with the E-stop banner, so it is measured, not assumed.
const dockRef = ref<HTMLElement | null>(null)
let dockObserver: ResizeObserver | null = null

preferencesStore.ensureInitialized()

const user = computed(() => authStore.user)

// Telemetry freshness: a clock that ticks even when no message arrives, so a
// stalled feed visibly ages instead of freezing on its last "live" reading.
const now = ref(Date.now())
let clock: ReturnType<typeof setInterval> | null = null
const freshness = computed(() =>
  telemetryFreshness(systemStore.lastTelemetryAt, now.value, systemStore.wsConnected)
)

// 'retro' is the Neon Field Terminal; 'pro' is the Sunlight variant. Both are
// token sets in assets/theme.css. Read before first paint to avoid a flash.
function readTheme(): 'retro' | 'pro' {
  try {
    return localStorage.getItem('lb_theme') === 'pro' ? 'pro' : 'retro'
  } catch {
    return 'retro' // localStorage may be unavailable (private mode)
  }
}
const theme = ref<'retro' | 'pro'>(readTheme())
document.documentElement.setAttribute('data-theme', theme.value)

function toggleTheme() {
  theme.value = theme.value === 'pro' ? 'retro' : 'pro'
  document.documentElement.setAttribute('data-theme', theme.value)
  try {
    localStorage.setItem('lb_theme', theme.value)
  } catch {
    // ignore: localStorage may be unavailable (private mode, quota)
  }
}

const activityEvents = ['mousedown', 'mousemove', 'keypress', 'scroll', 'touchstart']
const handleActivity = () => authStore.updateActivity()

onMounted(async () => {
  clock = setInterval(() => {
    now.value = Date.now()
  }, 500)

  // Track user activity for session management
  activityEvents.forEach((event) => {
    document.addEventListener(event, handleActivity, { passive: true })
  })

  if (dockRef.value && typeof ResizeObserver !== 'undefined') {
    dockObserver = new ResizeObserver(([entry]) => {
      const height = Math.ceil(entry.target.getBoundingClientRect().height)
      document.documentElement.style.setProperty('--dock-height', `${height}px`)
    })
    dockObserver.observe(dockRef.value)
  }

  systemStore.initialize()
  // First paint of the E-stop latch; the store's telemetry.tractor subscription
  // keeps it current afterwards.
  tractorStore.fetchState().catch(() => undefined)
  // First paint of the controller-link pill; the store's telemetry.controllers
  // subscription keeps it current afterwards.
  void controllersStore.fetchStatus()
  schedulesStore.start()
  await preferencesStore.syncWithServer()

  // Validate user session on app start
  if (authStore.token) {
    await authStore.validateSession()
  }
})

onBeforeUnmount(() => {
  if (clock) clearInterval(clock)
  schedulesStore.stop()
  dockObserver?.disconnect()
  activityEvents.forEach((event) => document.removeEventListener(event, handleActivity))
})
</script>

<style scoped>
.skip-link {
  position: absolute;
  left: -9999px;
  top: auto;
  width: 1px;
  height: 1px;
  overflow: hidden;
}
.skip-link:focus {
  position: static;
  width: auto;
  height: auto;
  padding: 0.5rem 1rem;
  background: var(--signal-cyan);
  color: var(--text-on-accent);
  border-radius: var(--radius-md);
}

/* Neon Field Terminal chrome */
.retro-app {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
  min-height: 100dvh;
  background: var(--surface-0);
  color: var(--text-signal);
  font-family: var(--font-mono);
  position: relative;
  /* clip, not hidden: hidden would turn this into the scroll container. */
  overflow-x: clip;
  /* The dock is fixed (below), so the page keeps clear of it: --dock-height is
     measured from the real dock (see the ResizeObserver in the script). */
  padding-bottom: var(--dock-height);
}

.retro-grid-bg {
  position: fixed;
  inset: 0;
  background-image:
    linear-gradient(rgb(var(--cyan-rgb) / 0.08) 1px, transparent 1px),
    linear-gradient(90deg, rgb(var(--cyan-rgb) / 0.08) 1px, transparent 1px),
    radial-gradient(circle at 25% 25%, rgb(var(--magenta-rgb) / calc(0.05 * var(--glow-alpha))) 0%, transparent 50%),
    radial-gradient(circle at 75% 75%, rgb(var(--cyan-rgb) / calc(0.05 * var(--glow-alpha))) 0%, transparent 50%);
  background-size: 40px 40px, 40px 40px, 200px 200px, 300px 300px;
  z-index: 0;
  pointer-events: none;
  animation: gridPulse 6s ease-in-out infinite, gridShift 20s linear infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes gridShift {
  0% { background-position: 0 0, 0 0, 0 0, 0 0; }
  100% { background-position: 40px 40px, 40px 40px, 200px 200px, 300px 300px; }
}

@keyframes gridPulse {
  0%, 100% { opacity: 0.3; }
  50% { opacity: 0.6; }
}

.app-header {
  background: var(--surface-chrome);
  color: var(--text-signal);
  box-shadow: 0 4px 20px rgb(var(--cyan-rgb) / calc(0.3 * var(--glow-alpha)));
  border-bottom: 2px solid var(--border-signal);
  position: relative;
  z-index: var(--z-nav);
}

.app-header::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background: linear-gradient(
    90deg,
    transparent,
    var(--signal-cyan),
    rgb(var(--magenta-rgb) / var(--glow-alpha)),
    var(--signal-cyan),
    transparent
  );
  animation: neonSweep 3s linear infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes neonSweep {
  0% { transform: translateX(-100%); }
  100% { transform: translateX(100%); }
}

.navbar {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) auto;
  grid-template-areas: 'brand links user';
  align-items: center;
  gap: var(--space-sm) var(--space-md);
  padding: var(--space-sm) var(--space-md);
  max-width: 1400px;
  margin: 0 auto;
}

.nav-brand {
  grid-area: brand;
  display: flex;
  align-items: center;
  gap: 0.75rem;
  min-width: 0;
}

.logo {
  height: 40px;
  width: 40px;
  border-radius: var(--radius-sm);
  filter: drop-shadow(0 0 10px rgb(var(--cyan-rgb) / var(--glow-alpha)));
}

.retro-title {
  margin: 0;
  font-size: var(--text-title);
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: var(--tracking-wide);
  white-space: nowrap;
  /* The brand title's cyan–magenta gradient is a documented signature (DESIGN.md). */
  background: linear-gradient(45deg, var(--signal-cyan), var(--reactor-magenta), var(--signal-cyan));
  background-size: 200% 200%;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  animation: textGlow 3s ease-in-out infinite;
  animation-play-state: var(--ambient-motion);
}

@keyframes textGlow {
  0%, 100% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
}

.nav-links {
  grid-area: links;
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem;
  justify-content: center;
  min-width: 0;
}

.nav-hamburger {
  grid-area: toggle;
  display: none;
  flex-direction: column;
  justify-content: center;
  align-items: center;
  gap: 5px;
  width: var(--touch-min);
  height: var(--touch-min);
  background: transparent;
  border: 1px solid rgb(var(--cyan-rgb) / 0.4);
  border-radius: var(--radius-sm);
  cursor: pointer;
}

.nav-hamburger span {
  display: block;
  width: 22px;
  height: 2px;
  background: var(--signal-cyan);
}

.nav-link {
  display: inline-flex;
  align-items: center;
  min-height: var(--touch-min);
  min-width: var(--touch-min);
  justify-content: center;
  color: var(--text-signal);
  text-decoration: none;
  /* Twelve destinations fit one row at 1280 px with this padding. */
  padding: 0 0.6rem;
  border: 1px solid transparent;
  transition:
    color var(--dur-fast) ease,
    border-color var(--dur-fast) ease,
    background-color var(--dur-fast) ease;
  text-transform: uppercase;
  font-weight: 600;
  font-size: var(--text-label);
  letter-spacing: var(--tracking-label);
  white-space: nowrap;
  background: rgb(var(--cyan-rgb) / 0.05);
  clip-path: var(--chamfer);
}

.nav-link:hover,
.nav-link.router-link-active {
  color: var(--text);
  border-color: var(--border-signal);
  background: rgb(var(--cyan-rgb) / 0.14);
  text-shadow: 0 0 10px rgb(var(--cyan-rgb) / var(--glow-alpha));
}

/* clip-path would cut an outset focus ring off, so the ring goes inside. */
.nav-link:focus-visible,
.login-link:focus-visible {
  outline: var(--focus-ring-width) solid var(--focus-ring-color);
  outline-offset: -4px;
}

.nav-user {
  grid-area: user;
  display: flex;
  align-items: center;
  gap: var(--space-sm);
  position: relative;
}

.theme-toggle {
  min-height: var(--touch-min);
  padding: 0 0.8rem;
  color: var(--text-signal);
  background: rgb(var(--cyan-rgb) / 0.08);
  border: 1px solid rgb(var(--cyan-rgb) / 0.4);
  border-radius: var(--radius-sm);
  font-family: inherit;
  font-size: var(--text-label);
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: var(--tracking-label);
  cursor: pointer;
}

.theme-toggle[aria-pressed='true'] {
  background: var(--signal-cyan);
  color: var(--text-on-accent);
  border-color: var(--signal-cyan);
}

.login-link {
  display: inline-flex;
  align-items: center;
  min-height: var(--touch-min);
  color: var(--text-signal);
  text-decoration: none;
  padding: 0 0.9rem;
  border: 2px solid var(--border-signal);
  background: rgb(var(--cyan-rgb) / 0.1);
  transition: background-color var(--dur-fast) ease;
  text-transform: uppercase;
  font-weight: 600;
  font-size: var(--text-label);
  letter-spacing: var(--tracking-label);
  white-space: nowrap;
  clip-path: var(--chamfer);
}

.login-link:hover {
  background: rgb(var(--cyan-rgb) / 0.2);
  text-shadow: 0 0 5px rgb(var(--cyan-rgb) / var(--glow-alpha));
}

.app-main {
  flex: 1;
  padding: 2rem;
  max-width: 1400px;
  margin: 0 auto;
  width: 100%;
  min-width: 0;
  position: relative;
  z-index: 1;
  transition: opacity var(--dur-base) ease;
}

/* Stale data must look stale: every readout dims until telemetry is live again. */
.retro-app[data-telemetry='stale'] .app-main {
  opacity: 0.6;
}

.app-dock {
  /* Fixed to the viewport, not sticky: a sticky dock is bounded by .retro-app's
     bottom edge, which is a fractional length that moves with the page, so at the
     end of a long page (Maps is 5600 px tall at 360 px) the E-stop sat 0.45 px up
     and moved with any content change. Fixed depends on the viewport alone. */
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  z-index: var(--z-dock);
  background: var(--surface-chrome);
  color: var(--text-signal);
  border-top: 2px solid var(--border-signal);
  box-shadow: 0 -4px 20px rgb(var(--cyan-rgb) / calc(0.2 * var(--glow-alpha)));
  padding-bottom: env(safe-area-inset-bottom);
}

/* SIM: a hatched magenta edge on the dock, on every route, as well as the pill. */
.retro-app[data-mode='sim'] .app-dock {
  border-top: 6px solid transparent;
  border-image: repeating-linear-gradient(
      135deg,
      var(--status-sim) 0 10px,
      var(--surface-0) 10px 20px
    )
    6;
}

.dock-inner {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  grid-template-areas:
    'banner banner'
    'status estop';
  /* End, not center: the E-stop stays on the bottom edge of the dock whatever
     height the status pills take, so its box never moves when a pill unfolds. */
  align-items: end;
  gap: var(--space-sm) var(--space-md);
  padding: var(--space-sm) var(--space-md);
  padding-left: max(var(--space-md), env(safe-area-inset-left));
  padding-right: max(var(--space-md), env(safe-area-inset-right));
  max-width: 1400px;
  margin: 0 auto;
}

/* Two rows below the width where twelve links plus the brand fit on one. */
@media (max-width: 1399px) {
  .navbar {
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas:
      'brand user'
      'links links';
  }

  .nav-links {
    justify-content: flex-start;
  }
}

/* Phones and small tablets: the links collapse behind the menu button. */
@media (max-width: 768px) {
  .navbar {
    grid-template-columns: minmax(0, 1fr) auto;
    grid-template-areas:
      'brand toggle'
      'links links'
      'user user';
  }

  .nav-hamburger {
    display: flex;
  }

  .nav-links,
  .nav-user {
    display: none;
  }

  .nav-links.open {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-sm);
  }

  .nav-user.open {
    display: flex;
    flex-wrap: wrap;
  }

  .nav-link {
    clip-path: none;
    border-color: rgb(var(--cyan-rgb) / 0.3);
    border-radius: var(--radius-sm);
  }

  .app-main {
    padding: 1rem;
  }

  .retro-title {
    font-size: 1.15rem;
    letter-spacing: 1.5px;
  }

  .dock-inner {
    gap: var(--space-sm);
    padding: var(--space-sm) var(--space-md);
  }
}

@media (prefers-reduced-motion: reduce) {
  .retro-grid-bg,
  .app-header::before,
  .retro-title {
    animation: none;
  }
}

/* Themed browser surfaces */
:global(::-webkit-scrollbar) {
  width: 8px;
  height: 8px;
}

:global(::-webkit-scrollbar-track) {
  background: var(--surface-2);
}

:global(::-webkit-scrollbar-thumb) {
  background: var(--signal-cyan);
  border-radius: var(--radius-sm);
}

:global(::-webkit-scrollbar-thumb:hover) {
  background: var(--text);
}
</style>
