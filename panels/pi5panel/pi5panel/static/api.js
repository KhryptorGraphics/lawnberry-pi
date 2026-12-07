// The panel's own API: fetch wrapper, the sign-in redirect, and the two dialogs every
// state-changing action goes through (a plain confirmation, and a typed one).

import { h, icon } from "./dom.js";

export class ApiError extends Error {
  constructor(status, message, data) {
    super(message);
    this.status = status;
    this.data = data || {};
  }
}

let onUnauthorized = () => {};
export function setUnauthorizedHandler(handler) {
  onUnauthorized = handler;
}

export async function api(path, { method = "GET", body } = {}) {
  const init = { method, headers: { Accept: "application/json" }, cache: "no-store" };
  if (method === "POST") {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body || {});
  }
  let response;
  try {
    response = await fetch(path, init);
  } catch (err) {
    throw new ApiError(0, "The panel does not answer. The link to this Pi may be down.");
  }
  let data = null;
  try {
    data = await response.json();
  } catch (err) {
    data = null;
  }
  if (response.status === 401 && path !== "/api/login" && path !== "/api/setup") onUnauthorized();
  if (!response.ok) {
    throw new ApiError(response.status, (data && data.error) || `The panel answered ${response.status}.`, data);
  }
  return data;
}

// ---------------------------------------------------------------- dialogs

function openDialog(build) {
  return new Promise((resolve) => {
    const dialog = h("dialog", { "aria-modal": "true" });
    const done = (value) => {
      dialog.close();
      dialog.remove();
      resolve(value);
    };
    dialog.append(build(done));
    dialog.addEventListener("cancel", (event) => {
      event.preventDefault();
      done(false);
    });
    document.body.append(dialog);
    dialog.showModal();
  });
}

// Resolves true when the operator confirms. `typed` (a word) must be typed to enable it.
export function confirmDialog({ title, body, confirmLabel = "Confirm", danger = false, typed = null, notes = [] }) {
  return openDialog((done) => {
    const input = typed
      ? h("input", { type: "text", autocomplete: "off", autocapitalize: "off", spellcheck: "false", "aria-label": `Type ${typed} to confirm` })
      : null;
    const confirm = h("button", { type: "button", class: "btn" + (danger ? " danger solid" : " primary"), text: confirmLabel, onclick: () => done(true) });
    if (input) {
      confirm.disabled = true;
      input.addEventListener("input", () => {
        confirm.disabled = input.value.trim().toLowerCase() !== typed.toLowerCase();
      });
    }
    const form = h(
      "form",
      {
        class: "dialog-body",
        method: "dialog",
        onsubmit: (event) => {
          event.preventDefault();
          if (!confirm.disabled) done(true);
        },
      },
      h("h2", { text: title }),
      ...[].concat(body).map((line) => (typeof line === "string" ? h("p", { text: line }) : line)),
      ...notes.map((note) => h("p", { class: "muted small", text: note })),
      input ? h("div", { class: "field" }, h("label", { text: `Type “${typed}” to confirm` }), input) : null,
      h("div", { class: "actions" }, h("button", { type: "button", class: "btn", text: "Cancel", onclick: () => done(false) }), confirm),
    );
    queueMicrotask(() => (input || confirm).focus());
    return form;
  });
}

// ---------------------------------------------------------------- guarded actions

let toastHandler = () => {};
export function setToastHandler(handler) {
  toastHandler = handler;
}
export function toast(text, level) {
  toastHandler(text, level);
}

// POST an action. When the panel refuses because the action would cut the link this
// browser is using (own_link), ask once, in the panel's own words, and send it again
// with the confirmation. Returns the reply, or null when the operator declined or the
// request failed (the failure is shown as a toast).
export async function act(path, body, { success } = {}) {
  let payload = body || {};
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const reply = await api(path, { method: "POST", body: payload });
      if (success !== false) toast(success || (reply && reply.message) || "Done.", "ok");
      return reply || {};
    } catch (err) {
      if (err instanceof ApiError && err.data && err.data.own_link && attempt === 0) {
        const go = await confirmDialog({
          title: `This will cut your connection`,
          body: [err.message],
          confirmLabel: "Continue anyway",
          danger: true,
        });
        if (!go) return null;
        payload = { ...payload, confirm_own_link: true };
        continue;
      }
      toast(err.message, "fault");
      return null;
    }
  }
  return null;
}

export function busy(button, promise) {
  button.setAttribute("aria-busy", "true");
  button.disabled = true;
  const done = () => {
    button.removeAttribute("aria-busy");
    button.disabled = false;
  };
  return promise.then(
    (value) => {
      done();
      return value;
    },
    (err) => {
      done();
      throw err;
    },
  );
}

export function actionButton(label, { iconName, kind = "", onclick, title } = {}) {
  const button = h("button", { type: "button", class: `btn ${kind}`.trim(), title: title || null }, iconName ? icon(iconName) : null, label);
  button.addEventListener("click", () => {
    if (button.disabled) return;
    const result = onclick(button);
    if (result && typeof result.then === "function") busy(button, result).catch(() => {});
  });
  return button;
}
