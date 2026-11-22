import { onScopeDispose, ref, getCurrentScope } from 'vue'

/**
 * Reactive `matchMedia`. Reads false where there is no matchMedia (jsdom, old
 * browsers), which is the wide layout: the safe direction for the status bar,
 * because the wide layout folds nothing.
 */
export function useMediaQuery(query: string) {
  const matches = ref(false)
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return matches
  const list = window.matchMedia(query)
  matches.value = list.matches
  const onChange = (event: MediaQueryListEvent) => {
    matches.value = event.matches
  }
  list.addEventListener('change', onChange)
  if (getCurrentScope()) onScopeDispose(() => list.removeEventListener('change', onChange))
  return matches
}
