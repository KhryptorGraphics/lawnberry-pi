// What every tab view is made of: a head with the data's age, a place for the panel's
// own errors, and the progress of a background job.

import { freshness, h, icon, liveAge, notice, status } from "./dom.js";

// `every` is the tab's polling interval; the head turns "stale" after three of them.
export function viewShell({ title, lede, every, actions = [] }) {
  const fresh = freshness(every);
  const banner = h("div", { class: "banner", hidden: true });
  const ledeNode = lede ? h("p", { class: "lede", text: lede }) : null;
  const head = h(
    "header",
    { class: "view-head" },
    h("div", null, h("h1", { text: title }), ledeNode),
    h("div", { class: "actions" }, ...actions, fresh),
  );
  const el = h("div", { class: "view" }, head, banner);
  return {
    el,
    fresh,
    lede: ledeNode,
    // Show or clear a failure of the panel itself (the request failed or was refused).
    setError(message) {
      banner.replaceChildren(...(message ? [notice("fault", message)] : []));
      banner.hidden = !message;
    },
  };
}

// A section read from the backend: its failure is shown where its data would be, never
// as an empty panel. Returns a notice, or null when the section is fine.
export function sectionNotice(section, what) {
  if (!section) return notice("warn", `${what}: no data yet.`);
  if (section.ok) return null;
  if (section.status === null || section.status === 0) {
    return notice("fault", section.error || `${what}: the LawnBerry backend does not answer.`);
  }
  return notice("warn", section.error || `${what}: the backend refused the request.`);
}

export function ageTag(section) {
  if (!section || typeof section.age_s !== "number") return null;
  return h("span", { class: "tag", title: "How old the backend's answer was when the panel read it" }, "backend · ", liveAge(section.age_s, " old"));
}

const JOB_LEVEL = { running: "warn", succeeded: "ok", rolled_back: "warn", failed: "fault" };
const JOB_TEXT = { running: "Working", succeeded: "Done", rolled_back: "Rolled back", failed: "Failed" };

// The last background job of a slot: its state, what it did, and what it ended with.
export function jobNode(job) {
  if (!job) return null;
  const level = JOB_LEVEL[job.state] || "unknown";
  return h(
    "div",
    { class: "notice job", "data-level": level, role: "status" },
    icon(level === "ok" ? "ok" : level === "fault" ? "fault" : "warn"),
    h(
      "div",
      { class: "progress-line" },
      h("div", null, status(level, JOB_TEXT[job.state] || job.state), " ", h("strong", { text: job.title })),
      job.message ? h("div", { text: job.message }) : null,
      job.steps && job.steps.length ? h("ol", { class: "steps" }, job.steps.map((step) => h("li", { text: step }))) : null,
    ),
  );
}
