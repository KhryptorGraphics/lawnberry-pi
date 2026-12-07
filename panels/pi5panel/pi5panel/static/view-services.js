// Services: the units this Pi runs for the mower, their state and logs, and the few the
// panel may restart.

import { act, api, actionButton, confirmDialog } from "./api.js";
import { h, panel, status } from "./dom.js";
import { viewShell } from "./view.js";

const UNIT_LEVEL = { active: "ok", activating: "warn", reloading: "warn", deactivating: "warn", failed: "fault", inactive: "absent" };

export function servicesView({ refresh }) {
  const shell = viewShell({ title: "Services", lede: "The systemd units behind the mower, the RTK chain, HaLow and this panel.", every: 5000 });
  const list = h("ul", { class: "list" });
  const holder = h("div", null, list);
  const cards = new Map(); // unit -> { li, state, meta, restart, log, pre }

  shell.el.append(panel("Units", "Installed units are listed first-class; others show as not installed", null, holder));

  async function loadLog(card, unit) {
    try {
      const data = await api(`/api/services/log?unit=${encodeURIComponent(unit)}`);
      card.pre.textContent = data.log.length ? data.log.join("\n") : "No log lines.";
    } catch (err) {
      card.pre.textContent = err.message;
    }
  }

  function createCard(u) {
    const state = h("span");
    const meta = h("div", { class: "meta" });
    const pre = h("pre", { class: "log", tabindex: "0", text: "Loading…" });
    const log = h("details", { class: "unit-log" }, h("summary", { text: "Log" }), pre);
    const card = { state, meta, pre, log };
    card.restart = actionButton("Restart", {
      iconName: "restart",
      kind: "small",
      onclick: async () => {
        const unit = card.unit;
        const interrupts = card.interrupts;
        const go = await confirmDialog({
          title: `Restart ${unit}?`,
          body: [interrupts ? `This briefly takes down ${interrupts}.` : "The unit stops and starts again."],
          confirmLabel: "Restart",
        });
        if (!go) return;
        const reply = await act("/api/services/restart", { unit });
        if (reply) refresh();
      },
    });
    log.addEventListener("toggle", () => {
      if (log.open) loadLog(card, card.unit);
    });
    const logWrap = h("div", { class: "full" }, log);
    card.li = h("li", null, h("div", { class: "grow" }, h("div", { class: "title data" }, (card.name = h("span"))), card.meta), state, card.restart, logWrap);
    return card;
  }

  function update(data) {
    const seen = new Set();
    let previous = null;
    for (const u of data.units) {
      seen.add(u.unit);
      let card = cards.get(u.unit);
      if (!card) {
        card = createCard(u);
        cards.set(u.unit, card);
      }
      card.unit = u.unit;
      card.interrupts = u.interrupts;
      card.name.textContent = u.unit;
      const level = u.installed ? UNIT_LEVEL[u.state] || "warn" : "absent";
      const text = u.installed ? `${u.state}${u.sub_state && u.sub_state !== u.state ? ` (${u.sub_state})` : ""}` : "Not installed";
      const stateKey = `${level}|${text}`;
      if (card.stateKey !== stateKey) {
        card.stateKey = stateKey;
        card.state.replaceWith((card.state = status(level, text)));
      }
      const metaKey = JSON.stringify([u.description, u.enabled, u.restarts, u.result]);
      if (card.metaKey !== metaKey) {
        card.metaKey = metaKey;
        card.meta.replaceChildren(
          [u.description, u.installed && u.enabled ? `enabled: ${u.enabled}` : null, u.restarts ? `${u.restarts} restarts` : null, u.result && u.result !== "success" ? `result: ${u.result}` : null].filter(Boolean).join(" · "),
        );
      }
      card.restart.hidden = !(u.restartable && u.installed);
      card.log.hidden = !u.installed;
      card.li.classList.toggle("dim", !u.installed);
      if (u.installed && card.log.open) loadLog(card, u.unit);
      const wanted = previous ? previous.nextSibling : list.firstChild;
      if (card.li !== wanted) list.insertBefore(card.li, wanted);
      previous = card.li;
    }
    for (const [unit, card] of cards) {
      if (!seen.has(unit)) {
        card.li.remove();
        cards.delete(unit);
      }
    }
  }

  return { ...shell, update };
}
