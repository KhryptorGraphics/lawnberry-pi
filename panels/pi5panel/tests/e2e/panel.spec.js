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

// ---------------------------------------------------------------- the stereo camera on the Vision tab

const VARIANT_PORTS = JSON.parse(process.env.PI5PANEL_VARIANT_PORTS || "{}");

async function openVision(page, variant) {
  if (variant) await page.goto(`http://127.0.0.1:${VARIANT_PORTS[variant]}/`);
  else await page.goto("/");
  await page.locator("#g-pass").fill(PASSWORD);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.locator("nav.tabs")).toBeVisible();
  await page.goto(page.url().replace(/#.*$/, "") + "#/vision");
  await expect(page.locator("#main")).toContainText("USB stereo camera");
  // The depth map is the default picture, so a test about the two eyes has to ask for them first;
  // the pair is a separate element tree, which also keeps the depth image out of the frame count.
  const showEyes = page.getByRole("button", { name: /show the two eyes/i });
  if (await showEyes.count()) await showEyes.click();
  return page.locator(".stereo-pair .stereo-eye");
}

const frames = (eyes) => eyes.locator(".frame img");

test("the stereo camera shows both eyes with their state, age and brightness", async ({ page }) => {
  const problems = watch(page);
  const eyes = await openVision(page);
  await expect(frames(eyes)).toHaveCount(2, { timeout: 15_000 });
  for (const img of await frames(eyes).all()) {
    await expect.poll(() => img.evaluate((node) => node.complete && node.naturalWidth > 0)).toBe(true);
  }
  const section = page.locator("section.panel", { hasText: "USB stereo camera" }).first();
  await expect(section).toContainText("Streaming");
  await expect(section).toContainText("4,821");
  await expect(eyes.nth(0)).toContainText("Left eye");
  await expect(eyes.nth(1)).toContainText("Right eye");
  await expect(eyes.nth(0)).toContainText("Brightness");
  await expect(eyes.nth(0)).toContainText("Frame age");
  await expect(eyes.nth(0)).toContainText("stereo_left_000042");
  await expect(section).not.toContainText("not a camera fault");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(1);
  expect(problems).toEqual([]);
});

test("the Vision tab opens on the depth map, with its key, and the eyes hidden", async ({ page }) => {
  const problems = watch(page);
  await signIn(page);
  await page.goto("/#/vision");
  await expect(page.locator("#main")).toContainText("USB stereo camera");
  const depth = page.locator(".stereo-depth");
  await expect(depth).toBeVisible();
  // The depth picture is the default: one image in its frame, its key readable, the pair hidden.
  // This is the behaviour the toggle and the eye tests depend on, so it is worth pinning directly.
  await expect(depth.locator(".frame img")).toHaveCount(1, { timeout: 15_000 });
  await expect(depth.locator(".depth-key")).toBeVisible();
  await expect(page.locator(".stereo-pair")).toBeHidden();
  expect(problems).toEqual([]);
});


test.describe("the stereo camera's other states", () => {
  test.skip(!!process.env.PI5PANEL_URL, "needs the development servers");

  test("a dark scene is fresh, dark and not called a fault", async ({ page }) => {
    const eyes = await openVision(page, "dark");
    await expect(frames(eyes)).toHaveCount(2, { timeout: 15_000 });
    for (const eye of await eyes.all()) {
      await expect(eye).toContainText("a dark scene reads near 0: not a camera fault");
    }
    await expect(page.locator("section.panel", { hasText: "USB stereo camera" }).first().locator(".notice[data-level=fault]")).toHaveCount(0);
  });

  test("a failed camera says why and draws no picture", async ({ page }) => {
    const eyes = await openVision(page, "failed");
    const section = page.locator("section.panel", { hasText: "USB stereo camera" }).first();
    await expect(section).toContainText("Camera not delivering: /dev/video2 did not open");
    await expect(section).toContainText("Failed");
    await expect(eyes.nth(0)).toContainText("No picture");
    await expect(frames(eyes)).toHaveCount(0);
  });

  test("a disabled camera is not called a failure", async ({ page }) => {
    const eyes = await openVision(page, "disabled");
    const section = page.locator("section.panel", { hasText: "USB stereo camera" }).first();
    await expect(section).toContainText("Disabled");
    await expect(section.locator(".notice[data-level=fault]")).toHaveCount(0);
    await expect(frames(eyes)).toHaveCount(0);
  });

  test("a backend without the stereo routes says so", async ({ page }) => {
    const eyes = await openVision(page, "missing");
    await expect(page.locator("#main")).toContainText("Stereo route not available on this backend");
    await expect(eyes.nth(0)).toContainText("No picture");
    await expect(frames(eyes)).toHaveCount(0);
  });

  test("frames the backend refuses show its reason", async ({ page }) => {
    const eyes = await openVision(page, "refused");
    await expect(eyes.nth(0)).toContainText("newest frame is 3.4 s old", { timeout: 15_000 });
    await expect(frames(eyes)).toHaveCount(0);
  });
});
