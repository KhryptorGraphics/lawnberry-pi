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
        <button class="btn btn-primary" @click="showQuickStart">⚡ Quick Start</button>
        <button class="btn btn-secondary" @click="showTroubleshooting">🔧 Troubleshooting</button>
        <button class="btn btn-info" @click="showAPIRef">📖 API Reference</button>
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

          <!-- Featured Guides -->
          <div class="featured-guides">
            <div
              v-for="guide in featuredGuides"
              :key="guide.id"
              class="guide-card"
              tabindex="0"
              role="button"
              :aria-label="`Open guide: ${guide.title}`"
              @click="selectDoc(guide)"
              @keydown.enter="selectDoc(guide)"
              @keydown.space.prevent="selectDoc(guide)"
            >
              <div class="guide-icon">{{ guide.icon }}</div>
              <div class="guide-content">
                <h3>{{ guide.title }}</h3>
                <p>{{ guide.description }}</p>
                <span class="guide-time">{{ guide.estimatedTime }}</span>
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
              <div class="status-item">
                <div class="status-icon">📱</div>
                <div class="status-info">
                  <span class="status-label">Offline Access</span>
                  <span class="status-value">Enabled</span>
                </div>
              </div>
              <div class="status-item">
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
              <span>📅 Updated: {{ formatDate(selectedDoc.lastUpdated) }}</span>
              <span>⏱️ Read time: {{ selectedDoc.readTime }}</span>
              <span v-if="selectedDoc.difficulty">🎯 {{ selectedDoc.difficulty }}</span>
            </div>

            <div class="content-wrapper">
              <div v-if="selectedDoc.type === 'setup_guide'" class="setup-guide">
                <!-- Step-by-step setup guide -->
                <div class="guide-progress">
                  <div class="progress-bar">
                    <div 
                      class="progress-fill" 
                      :style="{ transform: `scaleX(${currentStep / (selectedDoc.steps?.length ?? 1)})` }"
                    />
                  </div>
                  <span class="progress-text">Step {{ currentStep }} of {{ selectedDoc.steps?.length ?? 0 }}</span>
                </div>

                <div class="step-content">
                  <div 
                    v-for="(step, index) in selectedDoc.steps" 
                    :key="index"
                    class="setup-step"
                    :class="{ 
                      active: index === currentStep - 1,
                      completed: index < currentStep - 1 
                    }"
                  >
                    <div class="step-header">
                      <div class="step-number">{{ index + 1 }}</div>
                      <h3>{{ step.title }}</h3>
                    </div>
                    <div v-if="index === currentStep - 1" class="step-body">
                      <div class="step-description" v-html="renderMarkdown(step.description)" />
                      <div v-if="step.code" class="code-block">
                        <div class="code-header">
                          <span>{{ step.codeLanguage || 'bash' }}</span>
                          <button class="copy-btn" @click="copyCode(step.code)">📋 Copy</button>
                        </div>
                        <pre><code>{{ step.code }}</code></pre>
                      </div>
                      <div v-if="step.warning" class="warning-box">
                        ⚠️ {{ step.warning }}
                      </div>
                      <div class="step-actions">
                        <button 
                          v-if="index > 0"
                          class="btn btn-secondary"
                          @click="currentStep = index"
                        >
                          ← Previous
                        </button>
                        <button 
                          v-if="index < (selectedDoc.steps?.length ?? 0) - 1"
                          class="btn btn-primary"
                          @click="currentStep = index + 2"
                        >
                          Next →
                        </button>
                        <button 
                          v-else
                          class="btn btn-success"
                          @click="completeGuide"
                        >
                          ✅ Complete Guide
                        </button>
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <div v-else class="standard-content">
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
  type: 'guide' | 'setup_guide' | 'reference' | 'troubleshooting'
  category: string
  icon: string
  lastUpdated: Date
  readTime: string
  difficulty?: 'Beginner' | 'Intermediate' | 'Advanced'
  tags: string[]
  toc?: { id: string; title: string }[]
  steps?: {
    title: string
    description: string
    code?: string
    codeLanguage?: string
    warning?: string
  }[]
  estimatedTime?: string
  // Attached by performSearch()'s extractExcerpt() — only present on search-result entries.
  excerpt?: string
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
const currentStep = ref(1)

// UI state
const statusMessage = ref('')
const statusSuccess = ref(false)

// Featured guides for welcome page
const featuredGuides = ref<DocInfo[]>([
  {
    id: 'quick-start',
    title: 'Quick Start Guide',
    description: 'Get your LawnBerry Pi up and running in 30 minutes',
    type: 'setup_guide',
    category: 'getting-started',
    icon: '🚀',
    lastUpdated: new Date(),
    readTime: '30 min',
    difficulty: 'Beginner',
    tags: ['setup', 'beginner'],
    estimatedTime: '30 minutes',
    steps: [
      {
        title: 'Hardware Setup',
        description: 'Connect your Raspberry Pi and sensors according to the hardware specification.',
        code: 'sudo systemctl enable lawnberry-backend\nsudo systemctl start lawnberry-backend',
        warning: 'Ensure all connections are secure before powering on'
      },
      {
        title: 'Software Installation',
        description: 'Install the LawnBerry Pi software stack.',
        code: 'git clone https://github.com/lawnberry/lawnberry-pi\ncd lawnberry-pi\n./install.sh'
      },
      {
        title: 'Initial Configuration',
        description: 'Configure your system settings and network.',
        code: 'sudo lawnberry-pi config --setup-wizard'
      }
    ]
  },
  {
    id: 'remote-access-setup',
    title: 'Remote Access Setup',
    description: 'Configure secure remote access with Cloudflare or ngrok',
    type: 'setup_guide',
    category: 'networking',
    icon: '🌐',
    lastUpdated: new Date(),
    readTime: '20 min',
    difficulty: 'Intermediate',
    tags: ['remote', 'security', 'cloudflare'],
    estimatedTime: '20 minutes',
    steps: [
      {
        title: 'Choose Remote Access Method',
        description: 'Select between Cloudflare Tunnel (recommended) or ngrok for remote access.',
        warning: 'Cloudflare Tunnel provides better security and reliability'
      },
      {
        title: 'Configure Cloudflare Tunnel',
        description: 'Set up Cloudflare Tunnel for secure remote access.',
        code: 'sudo cloudflared tunnel create lawnberry\nsudo cloudflared tunnel route dns lawnberry yourdomain.com'
      },
      {
        title: 'Enable ACME TLS',
        description: 'Configure automatic TLS certificate provisioning.',
        code: 'lawnberry-pi config remote-access --enable-acme --domain yourdomain.com'
      }
    ]
  },
  {
    id: 'auth-setup',
    title: 'Authentication Setup',
    description: 'Configure security levels from basic password to enterprise auth',
    type: 'setup_guide',
    category: 'security',
    icon: '🔐',
    lastUpdated: new Date(),
    readTime: '15 min',
    difficulty: 'Intermediate',
    tags: ['auth', 'security', 'totp'],
    estimatedTime: '15 minutes',
    steps: [
      {
        title: 'Basic Password Setup',
        description: 'Set up basic password authentication.',
        code: 'lawnberry-pi config auth --level password --set-password'
      },
      {
        title: 'Enable Two-Factor Authentication',
        description: 'Add TOTP for enhanced security.',
        code: 'lawnberry-pi config auth --level totp --setup-totp'
      },
      {
        title: 'Google OAuth Integration',
        description: 'Configure Google OAuth for enterprise security.',
        code: 'lawnberry-pi config auth --level google --client-id YOUR_CLIENT_ID'
      }
    ]
  },
  {
    id: 'maps-api-setup',
    title: 'Maps API Configuration',
    description: 'Set up Google Maps API or configure OpenStreetMap fallback',
    type: 'setup_guide',
    category: 'mapping',
    icon: '🗺️',
    lastUpdated: new Date(),
    readTime: '10 min',
    difficulty: 'Beginner',
    tags: ['maps', 'google', 'osm'],
    estimatedTime: '10 minutes',
    steps: [
      {
        title: 'Google Maps API Key',
        description: 'Obtain and configure Google Maps API key for premium mapping.',
        code: 'lawnberry-pi config maps --provider google --api-key YOUR_API_KEY'
      },
      {
        title: 'OpenStreetMap Fallback',
        description: 'Configure OpenStreetMap as fallback or primary provider.',
        code: 'lawnberry-pi config maps --provider osm --enable-fallback'
      },
      {
        title: 'GPS Policy Configuration',
        description: 'Configure GPS behavior and dead reckoning policies.',
        code: 'lawnberry-pi config gps --dead-reckoning-limit 120 --reduced-speed-factor 0.5'
      }
    ]
  }
])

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
  const latest = docs.value.reduce((latest, doc) => 
    doc.lastUpdated > latest ? doc.lastUpdated : latest, new Date(0))
  return formatDate(latest)
})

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
  currentStep.value = 1
  scrollToTop()
  
  // Load content from API if not already loaded
  if (!doc.content && !doc.steps) {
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

// Methods - Quick Actions
function showQuickStart() {
  const quickStart = featuredGuides.value.find(g => g.id === 'quick-start')
  if (quickStart) selectDoc(quickStart)
}

function showTroubleshooting() {
  expandedSections.value.push('troubleshooting')
  const troubleshootingDocs = docs.value.filter(doc => doc.category === 'troubleshooting')
  if (troubleshootingDocs.length > 0) selectDoc(troubleshootingDocs[0])
}

function showAPIRef() {
  expandedSections.value.push('api')
  const apiDocs = docs.value.filter(doc => doc.category === 'api')
  if (apiDocs.length > 0) selectDoc(apiDocs[0])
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

function copyCode(code: string) {
  navigator.clipboard.writeText(code)
  showStatus('Code copied to clipboard!', true)
}

// Methods - Setup Guide
function completeGuide() {
  showStatus('🎉 Guide completed! Great job!', true)
  // Could track completion status in localStorage
  localStorage.setItem(`guide_completed_${selectedDoc.value?.id}`, 'true')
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

// Initialize documentation with featured guides and real backend docs
async function loadDocumentation() {
  try {
    // Load featured guides as base documentation
    docs.value = [...featuredGuides.value]
    
    // Try to load real documentation from backend API
    try {
      // Backend contract: GET /api/v2/docs/list -> [{ path, size_bytes, last_modified }]
      const response = await api.get('/api/v2/docs/list')
      const entries: any[] = Array.isArray(response.data)
        ? response.data
        : (response.data?.docs ?? [])
      if (entries.length > 0) {
        const backendDocs: DocInfo[] = entries.map((doc: any) => {
          const docPath: string = doc.path ?? doc.id
          return {
            id: docPath,
            title: docTitleFromPath(docPath),
            type: 'reference' as const,
            category: mapDocCategory(docPath),
            icon: '📄',
            lastUpdated: new Date(doc.last_modified),
            readTime: `${Math.max(1, Math.ceil((doc.size_bytes ?? doc.size ?? 0) / 1000))} min`,
            tags: [docPath, 'documentation'],
            // Content will be loaded on-demand when doc is selected
          }
        })

        // Replace offline docs with real backend docs
        docs.value = [...featuredGuides.value, ...backendDocs]
      }
    } catch (error) {
      // Backend docs API not available — fall through to offline documentation below
    }
    
    // Add fallback offline documentation if backend fetch failed
    if (docs.value.length <= featuredGuides.value.length) {
      const offlineDocs: DocInfo[] = [
      {
        id: 'hardware-spec',
        title: 'Hardware Specification',
        description: 'Complete hardware requirements and compatibility guide',
        type: 'reference',
        category: 'hardware',
        icon: '🔩',
        lastUpdated: new Date(),
        readTime: '2 min',
        tags: ['hardware', 'zero-turn', 'raspberry-pi', 'sensors'],
        content: `
# Hardware Specification

This is the built-in summary, shown when the backend's documentation is not
reachable. The full, current documents live in the repository's \`docs/\` folder.

## Machine
- **Mower**: Toro TimeCutter 77603 zero-turn (60 in deck), gas engine
- **Drive**: twin-lever hydrostatic, one servo per lever, plus a throttle servo
- **Blades**: the dashboard has a blade (PTO) on/off control; the PTO switching circuit is not yet designed

## Controllers
- **Primary**: Raspberry Pi 5 with a Hailo 8L accelerator (runs this dashboard's backend)
- **Backup**: Libre Alta
- **Failsafe**: software heartbeat between the two controllers; the software stop path is the only stop path
- **Radio link**: HaLow, one link per controller

## Sensors
- GNSS: Quectel LC29H-DA with RTK corrections over NTRIP
- IMU: BNO085
- Cameras: Pi camera and USB stereo camera
- Time-of-flight range sensors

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
        lastUpdated: new Date(),
        readTime: '3 min',
        tags: ['api', 'rest', 'websocket'],
        content: `
# REST API Reference

A short list of the endpoints this dashboard uses. All paths are under \`/api/v2\`.

## Access
This deployment has no login gate (single operator on the local network).

## State and telemetry

### GET /api/v2/dashboard/telemetry
Current telemetry snapshot, including whether the data is simulated.

### GET /api/v2/tractor/state
Lever positions, throttle, blade, engine, authorisation and E-stop latch.

### WebSocket: /api/v2/ws/telemetry
Live topics such as \`telemetry.system\`, \`telemetry.navigation\` and \`telemetry.tractor\`.

## Manual control

### POST /api/v2/tractor/authorize and /api/v2/tractor/revoke
Allow or withdraw manual actuation.

### POST /api/v2/tractor/left-lever, /right-lever, /throttle, /blade
Set one actuator. Refused while unauthorised or while the E-stop is latched.

### POST /api/v2/tractor/emergency-stop
Latch the emergency stop. Always available.

### POST /api/v2/tractor/clear-emergency
Release the latch after the operator confirms.

## Settings

### GET /api/v2/settings
Retrieve system configuration.
        `
      },
      {
        id: 'troubleshooting-guide',
        title: 'Common Issues & Solutions',
        description: 'Troubleshooting guide for common problems',
        type: 'troubleshooting',
        category: 'troubleshooting',
        icon: '🚨',
        lastUpdated: new Date(),
        readTime: '15 min',
        tags: ['troubleshooting', 'debug', 'issues'],
        content: `
# Troubleshooting Guide

## GPS Issues
**Problem**: GPS not acquiring signal
**Solution**: 
1. Check antenna connection
2. Verify clear sky view
3. Configure dead reckoning fallback

## Network Connectivity
**Problem**: Cannot access web interface
**Solution**:
1. Check the HaLow link and the network configuration
2. Verify firewall settings
3. Test local network connectivity

## Sensor Malfunctions
**Problem**: Sensors not responding
**Solution**:
1. Check power connections
2. Verify I2C/GPIO configuration
3. Run hardware self-test

## Performance Issues
**Problem**: System running slowly
**Solution**:
1. Check CPU/memory usage
2. Optimize AI model settings
3. Review log files for errors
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

/* Setup Guide */
.setup-guide {
  max-width: 800px;
}

.guide-progress {
  background: var(--surface-2);
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  padding: 1rem;
  margin-bottom: 2rem;
}

.progress-bar {
  width: 100%;
  height: 8px;
  background: var(--surface-2);
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 0.5rem;
}

.progress-fill {
  height: 100%;
  width: 100%;
  transform-origin: left;
  background: linear-gradient(90deg, var(--accent-green), var(--info));
  transition: transform 0.3s ease;
}

.progress-text {
  color: var(--text);
  font-size: 0.875rem;
  font-weight: 500;
}

.setup-step {
  margin-bottom: 2rem;
  border: 1px solid var(--border-strong);
  border-radius: 8px;
  overflow: hidden;
}

.setup-step.active {
  border-color: var(--accent-green);
  box-shadow: 0 0 20px rgb(var(--mint-rgb) / calc(0.1 * var(--glow-alpha)));
}

.setup-step.completed {
  border-color: var(--info);
  opacity: 0.7;
}

.step-header {
  display: flex;
  align-items: center;
  gap: 1rem;
  padding: 1rem;
  background: var(--surface-2);
}

.step-number {
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: var(--accent-green);
  color: var(--text-on-accent);
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: bold;
  font-size: 0.875rem;
}

.step-header h3 {
  color: var(--text);
  margin: 0;
}

.step-body {
  padding: 1.5rem;
}

.step-description {
  margin-bottom: 1.5rem;
  line-height: 1.6;
}

.code-block {
  background: var(--surface-1);
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  margin: 1rem 0;
}

.code-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.5rem 1rem;
  background: var(--surface-2);
  border-bottom: 1px solid var(--border-strong);
  font-size: 0.875rem;
}

.copy-btn {
  background: none;
  border: none;
  color: var(--info);
  cursor: pointer;
  font-size: 0.875rem;
  min-height: 44px;
  min-width: 44px;
}

.code-block pre {
  margin: 0;
  padding: 1rem;
  overflow-x: auto;
}

.code-block code {
  background: none;
  border: none;
  padding: 0;
  color: var(--text);
}

.warning-box {
  background: rgb(var(--orange-rgb) / 0.15);
  border: 1px solid rgb(var(--orange-rgb) / 0.5);
  border-radius: 4px;
  padding: 1rem;
  margin: 1rem 0;
  color: var(--warning);
}

.step-actions {
  display: flex;
  gap: 1rem;
  justify-content: flex-end;
  margin-top: 2rem;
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

.btn-success {
  background: var(--accent-green);
  color: var(--text-on-accent);
}

.btn-success:hover {
  background: var(--accent-green-hover);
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
  
  .step-actions {
    flex-direction: column;
  }

  .alert {
    position: relative;
    top: auto;
    right: auto;
    max-width: none;
  }
}
</style>
