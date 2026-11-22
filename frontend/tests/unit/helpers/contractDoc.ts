// Reads the JSON examples out of plan/2026-11-22-alignment/05-controller-api.md.
// Shared by the contract test, the unit fixtures and the Playwright mock, so the
// fixtures can never drift from the document the backend contract test pins.
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

// Vitest and Playwright both run from frontend/; the document is one level up.
export const CONTRACT_DOC = resolve(process.cwd(), '..', 'plan', '2026-11-22-alignment', '05-controller-api.md')

/** The ```json blocks under the first heading that starts with `heading`, up to the next heading of the same or a higher level. */
export function jsonBlocks(markdown: string, heading: string): unknown[] {
  const lines = markdown.split('\n')
  const start = lines.findIndex((l) => l.startsWith(heading))
  if (start < 0) throw new Error(`heading not found in the contract document: ${heading}`)
  const level = (lines[start].match(/^#+/) ?? [''])[0].length
  const blocks: unknown[] = []
  let current: string[] | null = null
  for (let i = start + 1; i < lines.length; i += 1) {
    const line = lines[i]
    if (current === null) {
      const h = line.match(/^(#+)\s/)
      if (h && h[1].length <= level) break
      if (line.trim() === '```json') current = []
    } else if (line.trim() === '```') {
      blocks.push(JSON.parse(current.join('\n')))
      current = null
    } else {
      current.push(line)
    }
  }
  if (blocks.length === 0) throw new Error(`no json block under: ${heading}`)
  return blocks
}

export function readContractDoc(): string {
  return readFileSync(CONTRACT_DOC, 'utf8') // throws when missing: a missing contract fails, it is not skipped
}
