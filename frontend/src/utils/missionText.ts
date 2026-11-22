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

/** One sentence under a paused mission or job. */
export const RESUME_NOTE =
  'Resuming drives back to the waypoint it stopped at with the blade off, then carries on. The backend refuses if that line leaves the saved boundary.'
export const RESUME_DONE = 'resumed'
