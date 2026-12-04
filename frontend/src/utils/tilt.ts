/**
 * Is tilt protection actually able to act? The safety chain trips the E-stop on
 * a tilt reading, so a reading that is missing or a constant zero means the
 * cutoff can never fire, and that must be said out loud. The IMU driver
 * returns no reading rather than zeros when it cannot read the sensor
 * (01-requirements-register.md IMU-01).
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
        'Roll and pitch are not being reported, so the tilt cutoff cannot trip. The IMU status on the Telemetry page says why.',
    }
  }
  if (roll === 0 && pitch === 0) {
    return {
      state: 'zero',
      headline: 'Tilt protection is not active on this hardware.',
      detail:
        'Roll and pitch are both exactly 0.0, which is what a stub returns, not a measurement. The tilt cutoff cannot trip. Do not read this as level.',
    }
  }
  return { state: 'ok' }
}
