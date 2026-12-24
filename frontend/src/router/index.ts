import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      name: 'Dashboard',
      component: () => import('@/views/DashboardView.vue'),
    },
    {
      path: '/controllers',
      name: 'Controllers',
      component: () => import('@/views/ControllersView.vue'),
    },
    {
      path: '/rtk',
      name: 'RtkDiagnostics',
      component: () => import('@/views/RtkDiagnosticsView.vue'),
    },
    // The push-mower control page is gone (owner decision D4); /tractor is the
    // one manual-control page. Old bookmarks keep working.
    { path: '/control', redirect: '/tractor' },
    {
      path: '/tractor',
      name: 'Tractor',
      component: () => import('@/views/TractorControlView.vue'),
    },
    {
      path: '/maps',
      name: 'Maps',
      component: () => import('@/views/MapsView.vue'),
    },
    {
      path: '/planning',
      name: 'Planning',
      component: () => import('@/views/PlanningView.vue'),
    },
    {
      path: '/settings',
      name: 'Settings',
      component: () => import('@/views/SettingsView.vue'),
    },
    {
      path: '/teach',
      name: 'Teach',
      component: () => import('@/views/TeachView.vue'),
    },
    {
      path: '/diagnostics',
      name: 'Diagnostics',
      component: () => import('@/views/DiagnosticsView.vue'),
    },
    {
      path: '/ai',
      name: 'AI',
      component: () => import('@/views/AIView.vue'),
    },
    {
      path: '/telemetry',
      name: 'Telemetry',
      component: () => import('@/views/TelemetryView.vue'),
    },
    {
      path: '/docs',
      name: 'DocsHub',
      component: () => import('@/views/DocsHubView.vue'),
    },
    {
      path: '/mission-planner',
      name: 'MissionPlanner',
      component: () => import('@/views/MissionPlannerView.vue'),
    },
    {
      path: '/ops',
      name: 'Ops',
      component: () => import('@/views/OpsView.vue'),
    },
    {
      path: '/login',
      name: 'Login',
      component: () => import('@/views/LoginView.vue'),
    },
  ],
})

// Auth is not required for this deployment (LAN-only, single operator) --
// no login gate, every route is open.
// TopProgress (window.__TopProgress, typed in env.d.ts) is absent until it is mounted.
router.beforeEach((to, from, next) => {
  window.__TopProgress?.start()
  next()
})

router.afterEach(() => {
  window.__TopProgress?.done()
})

export default router
