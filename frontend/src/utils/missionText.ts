import type { ObstacleHold } from '@/types/control'
import { gpuHostName } from '@/utils/gpuHost'

/**
 * What the dashboard tells the operator about resuming a mission or job.
 *
 * It is one place because it is a claim about backend behaviour, and that
 * behaviour changed while this UI was being written. At cbc5eed a resumed
 * mission restarted from waypoint 0 (the brief for this UI says so). Commit
 * 262db65 changed `MissionService.resume_mission`: it continues at the saved
 * waypoint (`status.current_waypoint_index`, saved on pause and on an E-stop),
 * drives there with the blade off, and refuses first, before any state change,
 * with a `detail` like "Cannot resume: <reason>." when the mower's position is
 * unknown, no boundary is saved, or the straight transit leg leaves the saved
 * boundary or crosses an exclusion zone. The words below follow the backend as
 * it is in HEAD. If it changes again, change these strings and the tests that
 * pin them, nothing else.
 */
export const RESUME_BUTTON_LABEL = 'Resume…'
export const RESUME_BUTTON_ARIA = 'Resume from the waypoint it stopped at'

export const RESUME_CONFIRM_TITLE = 'Resume from where it stopped?'
export const RESUME_CONFIRM_BUTTON = 'Resume'
export const RESUME_CONFIRM_CANCEL = 'Keep paused'
/** `waypoint` is the 1-based waypoint it stopped at, when the backend reported one. */
export const resumeConfirmMessage = (what: 'mission' | 'job', waypoint?: number | null) =>
  `The mower will drive in a straight line back to ${waypoint ? `waypoint ${waypoint}` : 'the waypoint it stopped at'}, with the blade off, and then carry on with this ${what}. The backend checks that line against your saved boundary first and refuses if it leaves it. Check where the mower is, that people, pets and obstacles are clear along the way, and that the engine is running.`

/**
 * Said beside the state of a run the obstacle stop keeps standing, so a standing mower is never
 * taken for a finished one: the heading, the backend's own sentence, and since when.
 */
export const HOLD_TITLE = 'Standing still, not finished.'
export const holdText = (hold: ObstacleHold) =>
  `${hold.detail} Since ${new Date(hold.since).toLocaleTimeString()}.`
const HOLD_RUN_WORDS: Record<Exclude<ObstacleHold['run'], 'thor_plan'>, string> = {
  mission: 'The mission',
  return_home: 'The Return to Home',
  ai: 'AI driving',
}
/** Which run is held, where the page shows more than one kind of run. */
export const holdRunWords = (hold: ObstacleHold): string =>
  hold.run === 'thor_plan' ? `The ${gpuHostName(hold)}'s plan` : HOLD_RUN_WORDS[hold.run]

/** One sentence under a paused mission or job. */
export const RESUME_NOTE =
  'Resuming drives back to the waypoint it stopped at with the blade off, then carries on. The backend refuses if that line leaves the saved boundary.'
export const RESUME_DONE = 'resumed'

/**
 * Every MissionReason the backend defines (backend/src/models/mission.py), in
 * words. It arrives as `reason` in a 409 body, as `pause_reason` /
 * `failure_reason` in a mission status, and as `last_action.reason` on a
 * planning job. The enum value itself is never shown to the operator.
 */
export const MISSION_REASONS = [
  'estop',
  'operator',
  'engine_not_running',
  'not_authorized',
  'geofence',
  'resume_refused',
  'invalid_state',
  'attestation_required',
  'not_moving',
  'interlock',
  'obstacle_sensor_unavailable',
  'error',
] as const
export type MissionReason = (typeof MISSION_REASONS)[number]

export const MISSION_REASON_WORDS: Record<MissionReason, string> = {
  estop: 'Paused by the E-stop',
  operator: 'Paused by the operator',
  engine_not_running: 'The engine is not running',
  not_authorized: 'The tractor is not authorised',
  geofence: 'Stopped by the boundary check',
  resume_refused: 'The last resume was refused, so the mission stays paused',
  invalid_state: 'Not allowed in this state',
  attestation_required: 'The operator has not attested that the area is clear',
  not_moving: 'The mower did not move when it was told to',
  interlock: 'A safety interlock is active',
  obstacle_sensor_unavailable: 'A distance sensor does not read',
  error: 'An error stopped it',
}

/** A reason this build does not know still reads as words, never as an identifier. */
export const missionReasonWords = (reason: string): string =>
  MISSION_REASON_WORDS[reason as MissionReason] ?? `Stopped (${reason.replace(/_/g, ' ')})`
