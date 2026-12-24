<template>
  <div class="docs-view">
    <div class="page-header">
      <h1>Documentation Hub</h1>
      <p class="text-muted">Complete setup guides, documentation, and troubleshooting resources</p>
    </div>

    <!-- Search and Quick Actions -->
    <div class="search-section">
      <div class="search-bar">
        <input
          ref="searchInputRef"
          v-model="searchQuery"
          type="text"
          placeholder="Search documentation..."
          class="search-input"
          @input="performSearch"
        >
        <button class="search-button" type="button" @click="searchInputRef?.focus()">Search</button>
      </div>

      <!-- Results sit right under the search bar at every width. In the sidebar they
           ended up below the whole page on a phone, out of sight of the box that made them. -->
      <div
        v-if="searchQuery.trim()"
        class="search-results"
        role="region"
        aria-label="Search results"
        data-testid="docs-search-results"
      >
        <h3 id="search-results-title">
          Search results<span v-if="searchResults.length" class="result-count"> ({{ searchResults.length }})</span>
        </h3>
        <div v-if="searchResults.length > 0" class="result-list">
          <button
            v-for="result in searchResults"
            :key="result.id"
            class="search-result"
            @click="selectDoc(result)"
          >
            <div class="result-title">{{ result.title }}</div>
            <div class="result-excerpt">{{ result.excerpt }}</div>
          </button>
        </div>
        <p v-else class="result-excerpt" role="status">No results for "{{ searchQuery }}"</p>
      </div>

      <div class="quick-actions">
        <button v-if="featured.length" class="btn btn-primary" @click="selectDoc(featured[0])">⚡ Quick Start</button>
        <button v-if="troubleshootingDoc" class="btn btn-secondary" @click="selectDoc(troubleshootingDoc)">🔧 Troubleshooting</button>
        <button v-if="apiDoc" class="btn btn-info" @click="selectDoc(apiDoc)">📖 API Reference</button>
      </div>
    </div>

    <div class="docs-layout">
      <!-- Sidebar Navigation -->
      <div class="sidebar">
        <div class="nav-section">
          <h3>📚 Documentation</h3>
          <div class="nav-tree">
            <div 
              v-for="section in docSections" 
              :key="section.id"
              class="nav-category"
            >
              <button 
                class="category-toggle"
                :class="{ expanded: expandedSections.includes(section.id) }"
                @click="toggleSection(section.id)"
              >
                {{ section.icon }} {{ section.title }}
              </button>
              <div 
                v-if="expandedSections.includes(section.id)"
                class="nav-items"
              >
                <button 
                  v-for="doc in section.docs" 
                  :key="doc.id"
                  class="nav-item"
                  :class="{ active: selectedDoc?.id === doc.id }"
                  @click="selectDoc(doc)"
                >
                  {{ doc.title }}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Main Content -->
      <div class="main-content">
        <div v-if="!selectedDoc" class="welcome-content">
          <div class="welcome-header">
            <h2>Welcome to LawnBerry Pi Documentation</h2>
            <p>Your comprehensive guide to setup, configuration, and operation</p>
          </div>

          <!-- The documents a person at the mower needs, as far as the backend lists them -->
          <div class="featured-guides">
            <div
              v-for="doc in featured"
              :key="doc.id"
              class="guide-card"
              tabindex="0"
              role="button"
              :aria-label="`Open guide: ${doc.title}`"
              @click="selectDoc(doc)"
              @keydown.enter="selectDoc(doc)"
              @keydown.space.prevent="selectDoc(doc)"
            >
              <div class="guide-icon">{{ doc.icon }}</div>
              <div class="guide-content">
                <h3>{{ doc.title }}</h3>
                <p>{{ doc.description }}</p>
                <span class="guide-time">{{ doc.readTime }} read</span>
              </div>
            </div>
          </div>

          <!-- Status Overview -->
          <div class="status-overview">
            <h3>📊 System Status</h3>
            <div class="status-grid">
              <div class="status-item">
                <div class="status-icon">🟢</div>
                <div class="status-info">
                  <span class="status-label">Documentation</span>
                  <span class="status-value">{{ totalDocs }} docs available</span>
                </div>
              </div>
              <div v-if="lastUpdated" class="status-item">
                <div class="status-icon">🔄</div>
                <div class="status-info">
                  <span class="status-label">Last Updated</span>
                  <span class="status-value">{{ lastUpdated }}</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- Document Content -->
        <div v-else class="document-content">
          <div class="document-header">
            <div class="breadcrumb">
              <button class="breadcrumb-item" @click="selectedDoc = null">
                📚 Documentation
              </button>
              <span class="breadcrumb-separator">›</span>
              <span class="breadcrumb-current">{{ selectedDoc.title }}</span>
            </div>
            <div class="document-actions">
              <button class="btn btn-sm btn-secondary" @click="printDoc">🖨️ Print</button>
              <button class="btn btn-sm btn-info" @click="shareDoc">🔗 Share</button>
              <button class="btn btn-sm btn-primary" @click="downloadDoc">📥 Download</button>
            </div>
          </div>

          <div class="document-body">
            <h1>{{ selectedDoc.title }}</h1>
            <div class="document-meta">
              <span v-if="selectedDoc.lastUpdated">📅 Updated: {{ formatDate(selectedDoc.lastUpdated) }}</span>
              <span>⏱️ Read time: {{ selectedDoc.readTime }}</span>
            </div>

            <div class="content-wrapper">
              <div class="standard-content">
                <div class="content" v-html="renderMarkdown(selectedDoc.content ?? '')" />
                
                <!-- Table of Contents for longer documents -->
                <div v-if="selectedDoc.toc && selectedDoc.toc.length > 0" class="toc">
                  <h4>📑 Table of Contents</h4>
                  <ul>
                    <li v-for="item in selectedDoc.toc" :key="item.id">
                      <a :href="`#${item.id}`" @click="scrollToSection(item.id)">
                        {{ item.title }}
                      </a>
                    </li>
                  </ul>
                </div>
              </div>
            </div>

            <!-- Related Documents -->
            <div v-if="relatedDocs.length > 0" class="related-docs">
              <h4>📖 Related Documentation</h4>
              <div class="related-list">
                <button 
                  v-for="doc in relatedDocs" 
                  :key="doc.id"
                  class="related-item"
                  @click="selectDoc(doc)"
                >
                  <span class="related-icon">{{ doc.icon }}</span>
                  <span class="related-title">{{ doc.title }}</span>
                  <span class="related-type">{{ doc.type }}</span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Status Messages -->
    <div v-if="statusMessage" class="alert" :class="statusSuccess ? 'alert-success' : 'alert-danger'">
      {{ statusMessage }}
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, computed, onMounted, watch } from 'vue'
import { renderMarkdownSafe } from '@/utils/markdown'
import api from '@/services/api'

interface DocInfo {
  id: string
  title: string
  description?: string
  content?: string
  type: 'guide' | 'reference' | 'troubleshooting'
  category: string
  icon: string
  // The listed file's date; the built-in summaries have none.
  lastUpdated?: Date
  readTime: string
  tags: string[]
  toc?: { id: string; title: string }[]
  // Attached by performSearch()'s extractExcerpt() — only present on search-result entries.
  excerpt?: string
}

// One entry of GET /api/v2/docs/list.
interface DocEntry {
  path: string
  size_bytes: number
  last_modified: string
}

interface DocSection {
  id: string
  title: string
  icon: string
  docs: DocInfo[]
}

// Core state
const docs = ref<DocInfo[]>([])
const selectedDoc = ref<DocInfo | null>(null)
const searchQuery = ref('')
const searchResults = ref<DocInfo[]>([])
const searchInputRef = ref<HTMLInputElement | null>(null)
const expandedSections = ref<string[]>(['getting-started'])

// UI state
const statusMessage = ref('')
const statusSuccess = ref(false)

// The documents a person at the mower needs, in the order of the welcome cards. A card (and
// Quick Start, which opens the first) is offered only for a document the backend lists.
const FEATURED_DOCS: Partial<Record<string, { title: string; description: string; icon: string }>> = {
  'runbooks/bench-bring-up.md': {
    title: 'Bench bring-up',
    description: 'The order to bring up the boards, and what each step proves',
    icon: '🚀'
  },
  'runbooks/recovery.md': {
    title: 'Recovery',
    description: 'A board is unreachable, or a service will not start',
    icon: '🚨'
  },
  'operator-dashboard.md': {
    title: 'Operator dashboard',
    description: 'What each page of this dashboard does',
    icon: '🖥️'
  },
  'deployment-guide.md': {
    title: 'Deployment guide',
    description: 'Installing and running the software',
    icon: '📦'
  },
  'authentication-config.md': {
    title: 'Authentication',
    description: 'Login, the auth switch, and getting back in',
    icon: '🔐'
  },
  'remote-access-setup.md': {
    title: 'Remote access',
    description: 'Tunnels to reach the mower from outside, and their risk',
    icon: '🌐'
  }
}

// Documentation sections structure
const docSections = computed<DocSection[]>(() => [
  {
    id: 'getting-started',
    title: 'Getting Started',
    icon: '🚀',
    docs: docs.value.filter(doc => doc.category === 'getting-started')
  },
  {
    id: 'hardware',
    title: 'Hardware Setup',
    icon: '🔧',
    docs: docs.value.filter(doc => doc.category === 'hardware')
  },
  {
    id: 'networking',
    title: 'Networking & Remote Access',
    icon: '🌐',
    docs: docs.value.filter(doc => doc.category === 'networking')
  },
  {
    id: 'security',
    title: 'Security & Authentication',
    icon: '🔐',
    docs: docs.value.filter(doc => doc.category === 'security')
  },
  {
    id: 'mapping',
    title: 'Mapping & Navigation',
    icon: '🗺️',
    docs: docs.value.filter(doc => doc.category === 'mapping')
  },
  {
    id: 'ai',
    title: 'AI & Machine Learning',
    icon: '🤖',
    docs: docs.value.filter(doc => doc.category === 'ai')
  },
  {
    id: 'troubleshooting',
    title: 'Troubleshooting',
    icon: '🔧',
    docs: docs.value.filter(doc => doc.category === 'troubleshooting')
  },
  {
    id: 'api',
    title: 'API Reference',
    icon: '📖',
    docs: docs.value.filter(doc => doc.category === 'api')
  }
])

// Computed properties
const totalDocs = computed(() => docs.value.length)
const lastUpdated = computed(() => {
  const dates = docs.value.flatMap(doc => doc.lastUpdated ?? []).map(Number)
  return dates.length ? formatDate(new Date(Math.max(...dates))) : null
})

const featured = computed(() =>
  Object.keys(FEATURED_DOCS).flatMap(path => docs.value.find(doc => doc.id === path) ?? [])
)
const troubleshootingDoc = computed(() =>
  docs.value.find(doc => doc.id === 'runbooks/recovery.md') ??
  docs.value.find(doc => doc.id === 'troubleshooting-guide')
)
const apiDoc = computed(() => docs.value.find(doc => doc.id === 'api-reference'))

const relatedDocs = computed(() => {
  if (!selectedDoc.value) return []
  
  return docs.value
    .filter(doc => 
      doc.id !== selectedDoc.value?.id &&
      (doc.category === selectedDoc.value?.category ||
       doc.tags.some(tag => selectedDoc.value?.tags.includes(tag)))
    )
    .slice(0, 3)
})

// Methods - Navigation
function toggleSection(sectionId: string) {
  const index = expandedSections.value.indexOf(sectionId)
  if (index === -1) {
    expandedSections.value.push(sectionId)
  } else {
    expandedSections.value.splice(index, 1)
  }
}

async function selectDoc(doc: DocInfo) {
  selectedDoc.value = doc
  if (!expandedSections.value.includes(doc.category)) expandedSections.value.push(doc.category)
  scrollToTop()
  
  // Load content from API if not already loaded
  if (!doc.content) {
    try {
      // Backend contract: GET /api/v2/docs/{path} returns the raw markdown body
      // as text/plain (doc.id holds the document's relative path).
      const response = await api.get(`/api/v2/docs/${doc.id}`)
      if (typeof response.data === 'string' && response.data.length > 0) {
        doc.content = response.data
      } else if (response.data && typeof response.data.content === 'string') {
        doc.content = response.data.content
      }
    } catch (error) {
      console.error(`Failed to load documentation content for ${doc.id}:`, error)
      doc.content = `# ${doc.title}\n\nFailed to load documentation content. Please try again later or check your network connection.`
    }
  }
}

// Methods - Search
function performSearch() {
  if (!searchQuery.value.trim()) {
    searchResults.value = []
    return
  }

  const query = searchQuery.value.toLowerCase()
  searchResults.value = docs.value.filter(doc =>
    doc.title.toLowerCase().includes(query) ||
    doc.description?.toLowerCase().includes(query) ||
    doc.tags.some(tag => tag.toLowerCase().includes(query)) ||
    doc.content?.toLowerCase().includes(query)
  ).map(doc => ({
    ...doc,
    excerpt: extractExcerpt(doc, query)
  }))
}

function extractExcerpt(doc: DocInfo, query: string): string {
  // A one-line plain-text snippet: no heading marks, emphasis or code fences in a result row.
  const content = (doc.content || doc.description || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/[#*`>|]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  const queryIndex = content.toLowerCase().indexOf(query.toLowerCase())
  if (queryIndex === -1) return content.substring(0, 150) + '...'
  
  const start = Math.max(0, queryIndex - 50)
  const end = Math.min(content.length, queryIndex + query.length + 50)
  return (start > 0 ? '...' : '') + content.substring(start, end) + (end < content.length ? '...' : '')
}

// Methods - Document Actions
function printDoc() {
  window.print()
}

function shareDoc() {
  if (navigator.share && selectedDoc.value) {
    navigator.share({
      title: selectedDoc.value.title,
      url: window.location.href
    })
  } else {
    navigator.clipboard.writeText(window.location.href)
    showStatus('Link copied to clipboard!', true)
  }
}

function downloadDoc() {
  if (!selectedDoc.value) return
  
  const content = `# ${selectedDoc.value.title}\n\n${selectedDoc.value.content || ''}`
  const blob = new Blob([content], { type: 'text/markdown' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${selectedDoc.value.title.replace(/[^a-zA-Z0-9]/g, '_')}.md`
  a.click()
  URL.revokeObjectURL(url)
}

// Methods - Utilities
function renderMarkdown(content: string): string {
  return renderMarkdownSafe(content)
}

function formatDate(date: Date): string {
  return new Intl.DateTimeFormat('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric'
  }).format(date)
}

function scrollToSection(id: string) {
  const element = document.getElementById(id)
  if (element) {
    element.scrollIntoView({ behavior: 'smooth' })
  }
}

function scrollToTop() {
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

function showStatus(message: string, success = false) {
  statusMessage.value = message
  statusSuccess.value = success
  setTimeout(() => {
    statusMessage.value = ''
  }, 3000)
}

// Derive a human-readable title from a backend document path
// (e.g. "guides/hardware-overview.md" -> "Hardware Overview").
function docTitleFromPath(docPath: string): string {
  const base = docPath.split('/').pop() ?? docPath
  const stem = base.replace(/\.md$/i, '')
  return stem
    .split(/[-_]/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ')
}

// Map documentation categories from backend
function mapDocCategory(docId: string): string {
  if (docId.includes('install') || docId.includes('setup') || docId.includes('quick')) return 'getting-started'
  if (docId.includes('hardware') || docId.includes('gps-ntrip')) return 'hardware'
  if (docId.includes('remote') || docId.includes('lets-encrypt')) return 'networking'
  if (docId.includes('auth') || docId.includes('privacy')) return 'security'
  if (docId.includes('maps')) return 'mapping'
  if (docId.includes('operations') || docId.includes('disaster')) return 'troubleshooting'
  if (docId.includes('testing')) return 'api'
  return 'reference'
}

// The backend's documents; the built-in summaries only when it lists none.
async function loadDocumentation() {
  try {
    // Try to load real documentation from backend API
    try {
      // Backend contract: GET /api/v2/docs/list -> [{ path, size_bytes, last_modified }]
      const response = await api.get('/api/v2/docs/list')
      const entries: DocEntry[] = Array.isArray(response.data) ? response.data : []
      if (entries.length > 0) {
        const backendDocs: DocInfo[] = entries.map((doc) => {
          const docPath = doc.path
          return {
            id: docPath,
            title: docTitleFromPath(docPath),
            type: 'reference' as const,
            category: mapDocCategory(docPath),
            icon: '📄',
            lastUpdated: new Date(doc.last_modified),
            readTime: `${Math.max(1, Math.ceil(doc.size_bytes / 1000))} min`,
            tags: [docPath, 'documentation'],
            ...FEATURED_DOCS[docPath]
            // Content will be loaded on-demand when doc is selected
          }
        })

        docs.value = backendDocs
      }
    } catch (error) {
      // Backend docs API not available — fall through to offline documentation below
    }
    
    // Add fallback offline documentation if backend fetch failed
    if (docs.value.length === 0) {
      const offlineDocs: DocInfo[] = [
      {
        id: 'hardware-spec',
        title: 'Hardware Specification',
        description: 'Complete hardware requirements and compatibility guide',
        type: 'reference',
        category: 'hardware',
        icon: '🔩',
        readTime: '2 min',
        tags: ['hardware', 'zero-turn', 'raspberry-pi', 'sensors'],
        content: `
# Hardware Specification

This is the built-in summary, shown when the backend's documentation is not
reachable. The full, current documents live in the repository's \`docs/\` folder.

## Machine
- **Mower**: Toro TimeCutter 77603 zero-turn (60 in deck), gas engine
- **Drive**: twin-lever hydrostatic, one servo per lever, plus a throttle servo
- **Blades**: blade (PTO) on/off on the Control page. Blade-on needs authorisation and an attestation that the area is clear; the contact that would switch the PTO clutch is not designed yet

## Controllers
- **Primary**: Raspberry Pi 5 with a Hailo 8L accelerator (runs this dashboard's backend)
- **Backup**: Libre Alta
- **Failsafe**: software heartbeat between the two controllers; the software stop path is the only stop path
- **Radio link**: HaLow, one link per controller

## Sensors
- GNSS: Quectel LC29H-DA with RTK corrections over NTRIP
- IMU: the Raspberry Pi Sense HAT on the Libre Alta, streamed to the Pi over the cable
- Cameras: Pi camera and USB stereo camera
- Time-of-flight pair, battery monitor (INA3221) and BME280: not fitted or not reading

## Emergency stop
- Levers to neutral, blades off; the engine keeps running at idle
- The E-stop control is in the bar at the bottom of every page
        `
      },
      {
        id: 'api-reference',
        title: 'REST API Reference',
        description: 'The endpoints this dashboard uses',
        type: 'reference',
        category: 'api',
        icon: '🔌',
        readTime: '3 min',
        tags: ['api', 'rest', 'websocket'],
        content: `
# REST API Reference

A short list of the endpoints this dashboard uses. All paths are under \`/api/v2\`.

## Access
This deployment has no login gate (single operator on the local network). Write routes ask for a login unless the backend runs with \`OPERATOR_AUTH_REQUIRED=0\`, as shipped.

## State and telemetry

### GET /api/v2/dashboard/telemetry
Current telemetry snapshot, including whether the data is simulated.

### GET /api/v2/tractor/state
Lever positions, throttle, blade, engine, authorisation and E-stop latch.

### WebSocket: /api/v2/ws/telemetry
Live topics such as \`telemetry.system\`, \`telemetry.navigation\` and \`telemetry.tractor\`.

## Manual control
While the mower platform is disabled (\`config/tractor.yaml\`, as shipped), commands answer 503. Emergency-stop, stop-engine and revoke are always accepted.

### POST /api/v2/tractor/authorize and /api/v2/tractor/revoke
Allow or withdraw manual actuation.

### POST /api/v2/tractor/left-lever, /right-lever, /throttle, /blade
Set one actuator. Anything but neutral, idle or blade off is refused while unauthorised or while the E-stop is latched.

### GET and POST /api/v2/tractor/attest
The sentence, and the operator's statement that the area is clear. Blade-on and every autonomous start need it.

### POST /api/v2/tractor/emergency-stop
Latch the emergency stop. Always available.

### POST /api/v2/tractor/clear-emergency
Release the latch; the mower stays unauthorised. While the platform is disabled, use \`POST /api/v2/control/emergency_clear\` with \`{"confirmation": true}\`.

## Settings

### GET /api/v2/settings
The saved settings profile.
        `
      },
      {
        id: 'troubleshooting-guide',
        title: 'Common Issues & Solutions',
        description: 'Troubleshooting guide for common problems',
        type: 'troubleshooting',
        category: 'troubleshooting',
        icon: '🚨',
        readTime: '2 min',
        tags: ['troubleshooting', 'debug', 'issues'],
        content: `
# Troubleshooting Guide

## GPS Issues
**Problem**: GPS not acquiring signal
**Solution**: 
1. Check antenna connection
2. Verify clear sky view
3. Check the fix and the RTK corrections on the RTK page; autonomous driving needs an RTK fix

## Network Connectivity
**Problem**: Cannot access web interface
**Solution**:
1. Check the HaLow link on the Controllers page
2. Test from the same network: \`curl http://<mower>:8081/health\`

## Sensor Malfunctions
**Problem**: Sensors not responding
**Solution**:
1. Check power connections
2. Verify I2C/GPIO configuration (the mower's devices are on I2C bus 3)
3. The IMU is on the Libre Alta: no reading means its stream over the cable is missing

## Performance Issues
**Problem**: System running slowly
**Solution**:
1. Check CPU/memory usage
2. Review log files for errors on the Diagnostics page
        `
      }
    ]
    
      docs.value.push(...offlineDocs)
    }
    
  } catch (error) {
    console.error('Failed to load documentation:', error)
    showStatus('Using offline documentation only', false)
  }
}

// Lifecycle
onMounted(() => {
  loadDocumentation()
})

// Watch for search query changes
watch(searchQuery, (newQuery) => {
  if (newQuery.trim()) {
    performSearch()
  } else {
    searchResults.value = []
  }
})
</script>

<style scoped>
/* Page Structure */
.docs-view {
  max-width: 1400px;
  margin: 0 auto;
  padding: 2rem;
  color: var(--text);
}

.page-header {
  text-align: center;
  margin-bottom: 2rem;
}

.page-header h1 {
  color: var(--accent-green);
  font-size: 2.5rem;
  margin-bottom: 0.5rem;
  text-shadow: 0 0 10px rgb(var(--mint-rgb) / 0.2);
}

/* Search Section */
.search-section {
  margin-bottom: 2rem;
}

.search-bar {
  display: flex;
  max-width: 600px;
  margin: 0 auto 1rem;
  border: 2px solid var(--border-strong);
  border-radius: 25px;
  overflow: hidden;
  background: var(--surface-1);
}

.search-input {
  flex: 1;
  min-width: 0;
  min-height: var(--touch-min);
  padding: 0.75rem 1rem;
  font-size: 16px; /* below 16px iOS zooms the page on focus */
  background: transparent;
  border: none;
  color: var(--text);
  font-size: 1rem;
}

.search-input:focus {
  outline: none;
  box-shadow: 0 0 0 2px rgb(var(--mint-rgb) / var(--glow-alpha));
}

.search-button {
  min-height: var(--touch-min);
  padding: 0.75rem 1rem;
  background: var(--accent-green);
  border: none;
  color: var(--text-on-accent);
  cursor: pointer;
  font-size: 1rem;
  font-weight: 600;
}

.quick-actions {
  display: flex;
  justify-content: center;
  gap: 1rem;
  flex-wrap: wrap;
}

/* Layout */
.docs-layout {
  display: grid;
  grid-template-columns: 300px 1fr;
  gap: 2rem;
  min-height: 600px;
}

@media (max-width: 1024px) {
  .docs-layout {
    grid-template-columns: 1fr;
    min-height: 0;
  }

  /* The document comes first on a narrow screen; the section list follows it. */
  .sidebar {
    order: 2;
    position: static;
  }
}

/* Sidebar */
.sidebar {
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 1.5rem;
  height: fit-content;
  position: sticky;
  top: 2rem;
}

.nav-section h3 {
  color: var(--accent-green);
  margin-bottom: 1rem;
  font-size: 1.1rem;
}

.nav-tree {
  space-y: 0.5rem;
}

.nav-category {
  margin-bottom: 1rem;
}

.category-toggle {
  display: flex;
  align-items: center;
  width: 100%;
  padding: 0.5rem;
  min-height: 44px;
  min-width: 44px;
  background: transparent;
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  color: var(--text);
  cursor: pointer;
  font-weight: 500;
  transition: all 0.2s;
}

.category-toggle:hover,
.category-toggle:focus-visible {
  background: var(--surface-2);
  border-color: var(--accent-green);
}

.category-toggle.expanded {
  background: var(--surface-2);
  border-color: var(--accent-green);
}

.nav-items {
  margin-top: 0.5rem;
  padding-left: 1rem;
  border-left: 2px solid var(--border-strong);
}

.nav-item {
  display: block;
  width: 100%;
  padding: 0.4rem 0.5rem;
  min-height: 44px;
  min-width: 44px;
  background: transparent;
  border: none;
  color: var(--text-muted);
  cursor: pointer;
  text-align: left;
  border-radius: 4px;
  margin-bottom: 0.25rem;
  transition: all 0.2s;
}

.nav-item:hover,
.nav-item:focus-visible {
  background: var(--surface-2);
  color: var(--text);
}

.nav-item.active {
  background: rgb(var(--mint-rgb) / 0.13);
  color: var(--accent-green);
  border-left: 3px solid var(--accent-green);
}

/* Search Results: directly under the search bar, scrolling inside themselves so the
   page below stays reachable on a phone. */
.search-results {
  max-width: 600px;
  margin: 0 auto 1rem;
  padding: 1rem;
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  text-align: left;
}

.search-results h3 {
  color: var(--accent-green);
  margin-bottom: 0.75rem;
  font-size: 1.1rem;
}

.result-count {
  color: var(--text-muted);
  font-weight: 400;
}

.result-list {
  max-height: min(50vh, 420px);
  overflow-y: auto;
  overscroll-behavior: contain;
}

.search-result {
  display: block;
  width: 100%;
  min-height: var(--touch-min);
  padding: 0.75rem;
  background: transparent;
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  color: var(--text);
  cursor: pointer;
  text-align: left;
  transition: all 0.2s;
  margin-bottom: 0.5rem;
}

.search-result:hover {
  background: var(--surface-2);
  border-color: var(--accent-green);
}

.result-title {
  font-weight: 500;
  margin-bottom: 0.25rem;
  color: var(--accent-green);
}

.result-excerpt {
  font-size: 0.875rem;
  color: var(--text-muted);
  line-height: 1.4;
}

/* Main Content */
.main-content {
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 2rem;
  min-height: 600px;
}

/* Welcome Content */
.welcome-content {
  text-align: center;
}

.welcome-header h2 {
  color: var(--accent-green);
  font-size: 2rem;
  margin-bottom: 0.5rem;
}

.welcome-header p {
  color: var(--text-muted);
  font-size: 1.1rem;
  margin-bottom: 2rem;
}

.featured-guides {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 1.5rem;
  margin-bottom: 3rem;
}

.guide-card {
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 1.5rem;
  cursor: pointer;
  transition: all 0.3s;
  text-align: left;
}

.guide-card:hover,
.guide-card:focus-visible {
  background: var(--surface-2);
  border-color: var(--accent-green);
  transform: translateY(-2px);
  box-shadow: 0 4px 20px rgb(var(--mint-rgb) / calc(0.1 * var(--glow-alpha)));
}

.guide-card:focus-visible {
  outline: 2px solid var(--accent-green);
  outline-offset: 2px;
}

.guide-icon {
  font-size: 2rem;
  margin-bottom: 1rem;
}

.guide-content h3 {
  color: var(--accent-green);
  margin-bottom: 0.5rem;
}

.guide-content p {
  color: var(--text-muted);
  margin-bottom: 1rem;
  line-height: 1.5;
}

.guide-time {
  color: var(--info);
  font-size: 0.875rem;
  font-weight: 500;
}

/* Status Overview */
.status-overview {
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 1.5rem;
}

.status-overview h3 {
  color: var(--accent-green);
  margin-bottom: 1rem;
}

.status-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 1rem;
}

.status-item {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}

.status-icon {
  font-size: 1.5rem;
}

.status-info {
  display: flex;
  flex-direction: column;
}

.status-label {
  color: var(--text-muted);
  font-size: 0.875rem;
}

.status-value {
  color: var(--text);
  font-weight: 500;
}

/* Document Content */
.document-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 2rem;
  padding-bottom: 1rem;
  border-bottom: 1px solid var(--border-strong);
}

.breadcrumb {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  color: var(--text-muted);
}

.breadcrumb-item {
  background: none;
  border: none;
  color: var(--info);
  cursor: pointer;
  padding: 0;
  min-height: 44px;
  min-width: 44px;
}

.breadcrumb-current {
  color: var(--text);
  font-weight: 500;
}

.document-actions {
  display: flex;
  gap: 0.5rem;
}

.document-body h1 {
  color: var(--accent-green);
  font-size: 2rem;
  margin-bottom: 1rem;
}

.document-meta {
  display: flex;
  gap: 1rem;
  margin-bottom: 2rem;
  color: var(--text-muted);
  font-size: 0.875rem;
  flex-wrap: wrap;
}

/* Standard Content */
.standard-content {
  max-width: 800px;
}

.content {
  line-height: 1.6;
}

.content h1, .content h2, .content h3, .content h4, .content h5, .content h6 {
  color: var(--accent-green);
  margin: 1.5rem 0 0.75rem;
}

.content h1 { font-size: 2rem; }
.content h2 { font-size: 1.5rem; }
.content h3 { font-size: 1.25rem; }

.content p {
  margin: 0.75rem 0;
  color: var(--text);
}

.content ul, .content ol {
  margin: 0.75rem 0;
  padding-left: 2rem;
}

.content li {
  margin: 0.25rem 0;
  color: var(--text);
}

.content code {
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 0.2rem 0.4rem;
  color: var(--accent-green);
  font-size: 0.9em;
}

.content pre {
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  padding: 1rem;
  overflow-x: auto;
  margin: 1rem 0;
}

.content pre code {
  background: none;
  border: none;
  padding: 0;
  color: var(--text);
}

.content a {
  color: var(--info);
  text-decoration: none;
}

.content a:hover {
  text-decoration: underline;
}

.content blockquote {
  border-left: 4px solid var(--accent-green);
  background: var(--surface-2);
  padding: 1rem;
  margin: 1rem 0;
  color: var(--text-muted);
}

/* Table of Contents */
.toc {
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 1.5rem;
  margin: 2rem 0;
}

.toc h4 {
  color: var(--accent-green);
  margin-bottom: 1rem;
}

.toc ul {
  list-style: none;
  padding-left: 0;
}

.toc li {
  margin-bottom: 0.5rem;
}

.toc a {
  color: var(--info);
  text-decoration: none;
  padding: 0.25rem 0;
  display: block;
}

.toc a:hover {
  color: var(--accent-green);
}

/* Related Documents */
.related-docs {
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 1.5rem;
  margin: 2rem 0;
}

.related-docs h4 {
  color: var(--accent-green);
  margin-bottom: 1rem;
}

.related-list {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.related-item {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.75rem;
  background: transparent;
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  color: var(--text);
  cursor: pointer;
  text-align: left;
  transition: all 0.2s;
}

.related-item:hover {
  background: var(--surface-2);
  border-color: var(--accent-green);
}

.related-icon {
  font-size: 1.2rem;
}

.related-title {
  flex: 1;
  font-weight: 500;
}

.related-type {
  color: var(--text-muted);
  font-size: 0.875rem;
}

/* Buttons */
.btn {
  padding: 0.5rem 1rem;
  border: none;
  border-radius: 4px;
  cursor: pointer;
  font-weight: 500;
  transition: all 0.2s;
  text-decoration: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
}

.btn-primary {
  background: var(--accent-green);
  color: var(--text-on-accent);
}

.btn-primary:hover {
  background: var(--accent-green-hover);
}

.btn-secondary {
  background: var(--surface-2);
  color: var(--text);
}

.btn-secondary:hover {
  background: var(--border-strong);
}

.btn-info {
  background: var(--info);
  color: var(--text-on-accent);
}

.btn-info:hover {
  background: var(--info);
}

.btn-sm {
  padding: 0.375rem 0.75rem;
  font-size: 0.875rem;
}

/* Alerts */
.alert {
  padding: 1rem;
  border-radius: 4px;
  margin: 1rem 0;
  position: fixed;
  top: 2rem;
  right: 2rem;
  z-index: 1000;
  max-width: 400px;
}

.alert-success {
  background: rgb(var(--mint-rgb) / 0.2);
  border: 1px solid var(--accent-green);
  color: var(--accent-green);
}

.alert-danger {
  background: rgb(var(--danger-rgb) / 0.2);
  border: 1px solid var(--danger);
  color: var(--danger);
}

/* Responsive Design */
@media (max-width: 768px) {
  .docs-view {
    padding: 1rem;
  }
  
  .page-header h1 {
    font-size: 2rem;
  }
  
  .main-content {
    padding: 1rem;
  }
  
  .document-header {
    flex-direction: column;
    align-items: flex-start;
    gap: 1rem;
  }
  
  .quick-actions {
    flex-direction: column;
    align-items: center;
  }
  
  .featured-guides {
    grid-template-columns: 1fr;
  }
  
  .status-grid {
    grid-template-columns: 1fr;
  }
  
  .alert {
    position: relative;
    top: auto;
    right: auto;
    max-width: none;
  }
}
</style>
