// The camera picture controls (GET/POST /api/v2/camera/config): the exposure and tone
// settings the sliders edit, plus the camera service's own report of what it applied. The
// settings are the same fields `CameraConfiguration` carries, in its own units: -1..1 for the
// tone controls, EV for the exposure.

export interface CameraPictureControls {
  brightness: number
  contrast: number
  saturation: number
  sharpness: number
  exposure_ev: number
  /** Sensor gain: the USB pair's lever in a dim scene; the CSI camera refuses it (AE owns it). */
  gain: number
  /** Tone curve: lifts the midtones of a dim picture without motion blur. */
  gamma: number
  /** USB stereo pair brightness, both eyes: a second device, independent of PiCam2. */
  stereo_brightness: number
}

/** What the camera service did with the last set: applied values, and why any was refused. */
export interface CameraPictureState {
  applied: Record<string, number>
  refused: Record<string, string>
}

export interface CameraPictureReply {
  status: string
  detail?: string | null
  /** False when the camera service is not running on this host. */
  available: boolean
  controls: Partial<CameraPictureControls>
  picture_controls: Partial<CameraPictureState>
}

export const NEUTRAL_PICTURE: CameraPictureControls = {
  brightness: 0,
  contrast: 0,
  saturation: 0,
  sharpness: 0,
  exposure_ev: 0,
  gain: 0,
  gamma: 0,
  stereo_brightness: 0,
}
