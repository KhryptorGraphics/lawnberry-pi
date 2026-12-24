// What the panel calls the Alta NPU's boxes. The Pi names each box from the list of the model
// that made it (GET /api/v2/ai/detectors). The panel keeps no list of its own: a box the Pi has
// no name for shows its class id, never another model's name for that id.
export function npuLabel(detection) {
  return detection.class || `class ${detection.class_id}`;
}

// Which model made the boxes: its id and the list that names them, or "unknown model" from a
// detector that does not say.
export function npuModel(entry) {
  if (!entry.model_id) return "unknown model";
  return entry.class_list ? `${entry.model_id} (${entry.class_list} names)` : `${entry.model_id} (no names)`;
}
