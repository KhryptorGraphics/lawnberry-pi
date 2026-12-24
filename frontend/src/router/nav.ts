/**
 * The one list of operator destinations. The header nav and the command
 * palette both render from it, so a route cannot be in one and missing from
 * the other. `/login` is reached from the header's Sign In link instead.
 */
export interface NavItem {
  name: string
  path: string
  /** Extra words the command palette matches on. */
  keywords?: string
}

export const NAV_ITEMS: readonly NavItem[] = [
  { name: 'Dashboard', path: '/' },
  { name: 'Control', path: '/tractor', keywords: 'manual tractor drive levers blade engine' },
  {
    name: 'Controllers',
    path: '/controllers',
    keywords: 'dual controller pi alta backup heartbeat failover halow power relay mux',
  },
  { name: 'Maps', path: '/maps', keywords: 'boundary zones pins' },
  {
    name: 'Teach',
    path: '/teach',
    keywords: 'record drive boundary exclusion path repeat rtk trace teach-and-repeat',
  },
  { name: 'Planning', path: '/planning', keywords: 'jobs schedule' },
  { name: 'Mission Planner', path: '/mission-planner', keywords: 'waypoints' },
  { name: 'AI', path: '/ai', keywords: 'model inference hailo' },
  { name: 'Telemetry', path: '/telemetry', keywords: 'streams latency' },
  { name: 'RTK', path: '/rtk', keywords: 'gps ntrip diagnostics' },
  {
    name: 'Diagnostics',
    path: '/diagnostics',
    keywords: 'logs services safety events version uptime',
  },
  {
    name: 'Ops',
    path: '/ops',
    keywords: 'inventory deployed models hef calibration datasets backup capture recording',
  },
  { name: 'Docs', path: '/docs', keywords: 'documentation help' },
  { name: 'Settings', path: '/settings' },
]
