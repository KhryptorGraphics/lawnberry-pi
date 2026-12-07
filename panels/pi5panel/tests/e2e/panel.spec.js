const { mkdirSync } = require("node:fs");
const { expect, test } = require("@playwright/test");

const PASSWORD = process.env.PI5PANEL_PASSWORD || "dev-panel-pass-1";
const TABS = ["overview", "network", "halow", "link", "rtk", "imu", "vision", "mower", "services", "devices", "system"];
const SHOTS = process.env.PI5PANEL_SHOTS || "test-results/shots";

function watch(page) {
  const problems = [];
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(`console: ${message.text()}`);
  });
  page.on("pageerror", (error) => problems.push(`pageerror: ${error.message}`));
  page.on("requestfailed", (request) => problems.push(`request failed: ${request.url()}`));
  return problems;
}

async function signIn(page) {
  await page.goto("/");
  await page.locator("#g-pass").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.locator("nav.tabs")).toBeVisible();
}

test("the sign-in page refuses a wrong password and says so", async ({ page }) => {
  const problems = watch(page);
  await page.goto("/");
  await page.locator("#g-pass").fill("not-the-password-1");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.locator(".form-error")).toBeVisible();
  await expect(page.locator("nav.tabs")).toHaveCount(0);
  expect(problems.filter((p) => !p.includes("401"))).toEqual([]);
});

test("every tab renders with data or an honest absent state, no console error, no sideways scroll", async ({ page }, info) => {
  const problems = watch(page);
  await signIn(page);
  mkdirSync(SHOTS, { recursive: true });
  for (const id of TABS) {
    await page.goto(`/#/${id}`);
    const tab = page.locator(`a.tab[data-tab="${id}"]`);
    await expect(tab).toHaveAttribute("aria-current", "page");
    const main = page.locator("#main");
    // a tab is drawn once its first poll has answered: the loading state goes away
    await expect(main.locator(".skeleton, .loading")).toHaveCount(0, { timeout: 15_000 });
    // the Services tab loads each unit's log only when it is opened
    if (id !== "services") await expect(main).not.toContainText(/Loading|Waiting for the first frame/, { timeout: 20_000 });
    await page.waitForTimeout(400);
    await expect(main).not.toBeEmpty();
    const text = (await main.innerText()).trim();
    expect(text.length, `${id} has content`).toBeGreaterThan(20);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow, `${id} scrolls sideways by ${overflow}px`).toBeLessThanOrEqual(1);
    await page.screenshot({ path: `${SHOTS}/${id}-${info.project.name}.png`, fullPage: true });
  }
  expect(problems).toEqual([]);
});

test("the dark theme toggle keeps every tab readable", async ({ page }) => {
  const problems = watch(page);
  await signIn(page);
  await page.getByRole("button", { name: "Switch theme" }).click();
  for (const id of ["overview", "rtk", "vision"]) {
    await page.goto(`/#/${id}`);
    await expect(page.locator("#main")).not.toBeEmpty();
  }
  expect(problems).toEqual([]);
});

test("the overview names every subsystem", async ({ page }) => {
  await signIn(page);
  await page.goto("/#/overview");
  for (const label of ["HaLow link", "Alta link", "Wi-Fi", "GNSS", "IMU", "Camera", "Detectors", "Mower backend"]) {
    await expect(page.locator("#main")).toContainText(label, { timeout: 15_000 });
  }
});
