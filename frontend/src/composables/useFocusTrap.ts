import { watch, type Ref } from 'vue'

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'

/**
 * Traps Tab/Shift+Tab focus inside `containerRef` while `active` is true,
 * restores focus to whatever had it beforehand when `active` goes false.
 * Optionally invokes `onEscape` when Escape is pressed inside the trap.
 */
export function useFocusTrap(
  containerRef: Ref<HTMLElement | null>,
  active: Ref<boolean>,
  onEscape?: () => void
) {
  let previouslyFocused: HTMLElement | null = null

  function getFocusable(): HTMLElement[] {
    const el = containerRef.value
    if (!el) return []
    const inside = Array.from(el.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR))
    // Safety exception to the trap: the app-shell E-stop stays in the Tab cycle
    // of every dialog, so a modal never locks the keyboard out of it.
    const estop = document.querySelector<HTMLElement>('[data-estop]')
    return estop && !el.contains(estop) ? [...inside, estop] : inside
  }

  function onKeydown(e: KeyboardEvent) {
    if (e.key === 'Escape' && onEscape) {
      e.preventDefault()
      onEscape()
      return
    }
    if (e.key !== 'Tab') return
    const focusable = getFocusable()
    if (!focusable.length) return
    // Move focus ourselves: the E-stop is outside the dialog in DOM order, so
    // the browser's own Tab would not reach it from the last dialog control.
    e.preventDefault()
    const index = focusable.indexOf(document.activeElement as HTMLElement)
    const step = e.shiftKey ? -1 : 1
    const next = index === -1 ? 0 : (index + step + focusable.length) % focusable.length
    focusable[next].focus()
  }

  watch(
    active,
    (isActive) => {
      if (isActive) {
        previouslyFocused = document.activeElement as HTMLElement | null
        document.addEventListener('keydown', onKeydown, true)
        requestAnimationFrame(() => getFocusable()[0]?.focus())
      } else {
        document.removeEventListener('keydown', onKeydown, true)
        previouslyFocused?.focus?.()
        previouslyFocused = null
      }
    },
    { immediate: true }
  )
}
