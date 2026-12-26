/**
 * What the dashboard calls the property's GPU machine: GPU_HOST_NAME in
 * /etc/lawnberry/site.env, which the backend sends as `gpu_host_name`.
 */
export const DEFAULT_GPU_HOST_NAME = 'Thor'

/** The name an answer of the backend carries; `current` when it carries none. */
export function gpuHostName(answer: unknown, current: string = DEFAULT_GPU_HOST_NAME): string {
  if (!answer || typeof answer !== 'object' || !('gpu_host_name' in answer)) return current
  const name = answer.gpu_host_name
  return typeof name === 'string' && name ? name : current
}
