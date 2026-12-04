import type { Tone } from '@/utils/controllerView'

/**
 * Which status-bar pills show on a phone.
 *
 * At 360 px the bar is a 2-column block beside the E-stop, which fits four
 * pills, not five. The rule that decides what folds behind the "Status" button:
 *
 *   - the E-stop latch and the Data (simulated / real) pill NEVER fold;
 *   - a pill folds only while it is nominal (tone ok or signal);
 *   - anything else (late, lost, latched, stale, unknown, not configured,
 *     simulated) stays out in the open, whatever the width.
 *
 * So the bar can only get quieter when nothing needs reading, and the disclosure
 * can never hide a problem. Width is passed in, not measured, so this is a pure
 * function (jsdom has no matchMedia).
 */
export type PillId = 'link' | 'data' | 'estop' | 'controllers' | 'feed'

export interface PillState {
  id: PillId
  tone: Tone
}

/** Never folded, at any width. */
export const PINNED: readonly PillId[] = ['estop', 'data']

export interface PillLayout {
  /** In the bar, in order. */
  shown: PillId[]
  /** Pills the Status button can fold (empty off a phone, or when nothing is nominal). */
  foldable: PillId[]
  /** true when `foldable` pills are currently folded away. */
  folded: boolean
}

export const isNominal = (tone: Tone) => tone === 'ok' || tone === 'signal'

export function layoutPills(pills: PillState[], opts: { narrow: boolean; expanded: boolean }): PillLayout {
  const all = pills.map((p) => p.id)
  if (!opts.narrow) return { shown: all, foldable: [], folded: false }
  const foldable = pills.filter((p) => !PINNED.includes(p.id) && isNominal(p.tone)).map((p) => p.id)
  if (opts.expanded || foldable.length === 0) return { shown: all, foldable, folded: false }
  return { shown: all.filter((id) => !foldable.includes(id)), foldable, folded: true }
}
