/**
 * Is tilt protection actually able to act? The safety chain trips the E-stop on
 * a tilt reading, so a reading that is missing or a constant zero means the
 * cutoff can never fire. The IMU driver does not read the sensor yet
 * (01-requirements-register.md IMU-01: a stub that returns constant 0/0/0), so
 * this is the normal state on today's hardware, and it must be said out loud.
 *
 * roll/pitch come from the `telemetry.sensors` topic (useSafetyChain).
 * 'ok' is only "a reading that is not the stub's"; it is not a claim that the
 * mower is level.
 */
export type TiltCheck =
  | { state: 'ok' }
  | { state: 'unavailable'; headline: string; detail: string }
  | { state: 'zero'; headline: string; detail: string }

export function checkTilt(roll: number | null, pitch: number | null): TiltCheck {
  if (roll === null || pitch === null) {
    return {
      state: 'unavailable',
      headline: 'Tilt protection is not active: there is no tilt reading.',
      detail:
        'Roll and pitch are not being reported, so the tilt cutoff cannot trip. The IMU driver does not read the sensor yet on this hardware.',
    }
  }
  if (roll === 0 && pitch === 0) {
    return {
      state: 'zero',
      headline: 'Tilt protection is not active on this hardware.',
      detail:
        'Roll and pitch are both exactly 0.0, which is what the IMU driver returns while it does not read the sensor yet. The tilt cutoff cannot trip. Do not read this as level.',
    }
  }
  return { state: 'ok' }
}
