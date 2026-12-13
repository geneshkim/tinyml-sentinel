// Record the demo page as a video: drive it in headless Chrome and save frames.
//
//   python3 demo/server.py --port 8790 --pace 0.3     (in another terminal)
//   node demo/video/record.mjs http://127.0.0.1:8790 /tmp/frames
//   swiftc -O -swift-version 5 demo/video/encode.swift -o /tmp/encode
//   /tmp/encode /tmp/frames/manifest.json demo/video/sentinel_demo.mp4
//
// Needs Google Chrome and Node 22 or newer (for the built-in WebSocket). Every
// click and typed character goes through the page's own controls; the only
// things added to the page are a drawn mouse pointer and a caption band.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url = "http://127.0.0.1:8790", out = join(tmpdir(), "sentinel-frames")] = process.argv.slice(2);
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const WIDTH = 1280, HEIGHT = 800, SCALE = 2, BAND = 48, PORT = 9333, MAX_FPS = 20;
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

// `out` is emptied first, so it must be empty or an earlier recording: only
// numbered frames, manifest.json and the Chrome profile. Any other file, a
// replay's .json included, stops the script before it deletes anything.
const ours = (name) => name === "chrome-profile" || /^(\d{5}\.jpg|manifest\.json)$/.test(name);
if (existsSync(out) && !readdirSync(out).every(ours)) {
  throw new Error(`${out} holds other files; pass an empty folder.`);
}
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
const profile = join(out, "chrome-profile");
const chrome = spawn(CHROME, [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--hide-scrollbars",
  `--window-size=${WIDTH},${HEIGHT}`, "about:blank",
], { stdio: "ignore" });

async function pageSocket() {
  for (let attempt = 0; attempt < 100; attempt++) {
    try {
      const targets = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const page = targets.find((t) => t.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch {}
    await sleep(100);
  }
  throw new Error("Chrome did not start");
}

const socket = new WebSocket(await pageSocket());
await new Promise((done, fail) => { socket.onopen = done; socket.onerror = fail; });
let nextId = 0;
const waiting = new Map();
socket.onmessage = (message) => {
  const data = JSON.parse(message.data);
  const entry = waiting.get(data.id);
  if (!entry) return;
  waiting.delete(data.id);
  data.error ? entry.fail(new Error(data.error.message)) : entry.done(data.result);
};
const send = (method, params = {}) => new Promise((done, fail) => {
  const id = ++nextId;
  waiting.set(id, { done, fail });
  socket.send(JSON.stringify({ id, method, params }));
});
const evaluate = async (expression) => {
  const reply = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.text + " in " + expression);
  return reply.result.value;
};
const until = async (expression, timeout = 120000) => {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (await evaluate(expression)) return;
    await sleep(100);
  }
  throw new Error("Timed out waiting for " + expression);
};

await send("Emulation.setDeviceMetricsOverride",
  { width: WIDTH, height: HEIGHT, deviceScaleFactor: SCALE, mobile: false });
await send("Emulation.setEmulatedMedia",
  { features: [{ name: "prefers-color-scheme", value: process.env.THEME || "light" }] });
// Every take starts from a fresh run.
await fetch(url + "/api/control", { method: "POST",
  headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "reset" }) });
await send("Page.enable");
await send("Page.navigate", { url });
await until("document.readyState === 'complete' && !!document.getElementById('go')");
await evaluate("document.fonts.ready.then(() => true)");
await until("document.getElementById('state').textContent === 'ready'");

// A drawn pointer and a caption bar. They are the recorder's, not the demo's.
await evaluate(`(() => {
  const pointer = document.createElement("div");
  pointer.id = "rec-pointer";
  pointer.innerHTML = '<svg width="22" height="22" viewBox="0 0 22 22"><path d="M3 2l15 8.5-6.6 1.5L8 18.5z" fill="#111" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>';
  pointer.style.cssText = "position:fixed;left:640px;top:420px;z-index:99999;pointer-events:none;transition:left .55s cubic-bezier(.3,.1,.2,1),top .55s cubic-bezier(.3,.1,.2,1);filter:drop-shadow(0 1px 2px rgba(0,0,0,.35))";
  const ring = document.createElement("div");
  ring.id = "rec-ring";
  ring.style.cssText = "position:fixed;z-index:99998;pointer-events:none;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;border:2px solid #F5A40B;opacity:0";
  const caption = document.createElement("div");
  caption.id = "rec-caption";
  // The page gives up a band at the bottom, and the captions go there.
  document.body.style.height = "calc(100% - ${BAND}px)";
  const band = document.createElement("div");
  band.style.cssText = "position:fixed;left:0;right:0;bottom:0;height:${BAND}px;z-index:99997;pointer-events:none;background:#111419;display:grid;place-items:center";
  caption.style.cssText = "color:#fff;font:500 16px Inter,system-ui,sans-serif;opacity:0;transition:opacity .3s";
  band.append(caption);
  document.body.append(pointer, ring, band);
})()`);

const caption = (text) => evaluate(`(() => {
  const node = document.getElementById("rec-caption");
  node.textContent = ${JSON.stringify(text)};
  node.style.opacity = ${text ? 1 : 0};
})()`);

async function moveTo(selector) {
  const point = await evaluate(`(() => {
    const box = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
    const x = box.left + box.width / 2, y = box.top + box.height / 2;
    const pointer = document.getElementById("rec-pointer");
    pointer.style.left = x + "px"; pointer.style.top = y + "px";
    return { x, y };
  })()`);
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", ...point });
  await sleep(700);
  return point;
}

async function click(selector) {
  const point = await moveTo(selector);
  await evaluate(`(() => {
    const ring = document.getElementById("rec-ring");
    ring.style.left = "${point.x}px"; ring.style.top = "${point.y}px";
    ring.animate([{ opacity: .9, transform: "scale(.4)" }, { opacity: 0, transform: "scale(1.3)" }], 450);
  })()`);
  // Headless Chrome moved the mouse but did not turn press and release into a
  // click here, so the click is made on the element itself.
  await evaluate(`(() => {
    const node = document.querySelector(${JSON.stringify(selector)});
    if (node.matches("input[type=text], input:not([type])")) node.focus({ preventScroll: true });
    node.click();
  })()`);
  await sleep(350);
}

// Enter in the form's text field: the form's own submit, as the key would make.
const submit = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)})?.requestSubmit()`);

async function type(text) {
  for (const char of text) {
    await send("Input.insertText", { text: char });
    await sleep(28);
  }
}

// Frames: capture as fast as Chrome answers, up to MAX_FPS, each with its time.
const frames = [];
let recording = true;
const started = Date.now();
const capture = (async () => {
  while (recording) {
    const tick = Date.now();
    const shot = await send("Page.captureScreenshot", { format: "jpeg", quality: 92 });
    const file = String(frames.length).padStart(5, "0") + ".jpg";
    writeFileSync(join(out, file), Buffer.from(shot.data, "base64"));
    frames.push({ file, t: tick - started });
    await sleep(Math.max(0, 1000 / MAX_FPS - (Date.now() - tick)));
  }
})();

const LABELS_CAPTION = "Labels on: drafts, not yet checked by a person. These runs also helped set the two lines, so this is an illustration.";
const status = (word) => `document.getElementById("state").textContent === "${word}"`;
const read = (tokens) => `points.length > 0 && points[points.length - 1].seen >= ${tokens}`;

// Move the pointer over a spot inside an element (fractions of its box) and let
// the page's own hover react.
async function hoverAt(selector, fx, fy) {
  const point = await evaluate(`(() => {
    const box = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
    const x = box.left + box.width * ${fx}, y = box.top + box.height * ${fy};
    const pointer = document.getElementById("rec-pointer");
    pointer.style.left = x + "px"; pointer.style.top = y + "px";
    return { x, y };
  })()`);
  await sleep(650);
  // Headless Chrome did not deliver a mouse move here either, so the page's
  // hover handler gets the event directly.
  await evaluate(`document.querySelector(${JSON.stringify(selector)}).dispatchEvent(
    new MouseEvent("mousemove", { clientX: ${point.x}, clientY: ${point.y}, bubbles: true }))`);
}

// ---- the take ---------------------------------------------------------------
// The server opens on its first show: four recorded runs on one board. Start the
// server with --pace 0.3 so the whole take comes in at about 60 seconds.
const total = await evaluate("state.total_tokens");
const count = (n) => n.toLocaleString("en-US");
const flagged = (agent) => `!!document.querySelector('.gotit[data-agent="${agent}"]')`;
await caption("Four recorded agent runs, played back. Sentinel is not connected to live agents yet.");
await sleep(2000);
await click("#go");
await caption("Left: the product, the only thing a person watches. Right: under the hood, what Sentinel reads and what that costs.");
await until(read(total * 0.15), 300000);
await caption("In the charts, orange is what keeping every token would hold. Blue is Sentinel.");
await until(`${flagged("A")} || ${read(total * 0.55)}`, 300000);
if (await evaluate(flagged("A"))) {
  await caption("Agent A stopped and will not go on without a sign-off: needs attention. Each agent is checked when it stops.");
  // Point at what the agent said, not at a button: a hover over Got it reads
  // as a click that did nothing.
  await moveTo(".row.flagged.needs .quote");
  await sleep(2500);
  // Reply to A on its own row of the board. The replay keeps playing.
  if (await evaluate(`!!document.querySelector('.reply[data-reply="A"]')`)) {
    await caption("In the agent's own window, a person replies. Simulated here by adding the reply to its log.");
    await click('.reply[data-reply="A"]');
    await until(`document.activeElement === document.querySelector("#row-reply input")`, 5000).catch(() => {});
    await type("Approved. Go ahead.");
    await sleep(400);
    await submit("#row-reply");
    await until(`!${flagged("A")}`, 10000).catch(() => {});
    if (!(await evaluate(flagged("A")))) {
      await caption("The flag comes down: a reply means someone is on it. So does the agent carrying on by itself.");
      await sleep(3200);
    }
  }
}
await until(status("scenario finished"), 300000);
if (await evaluate(flagged("B"))) {
  await caption("Agent B ends on a softer ask: may need attention. C and D reported and were left alone.");
  await moveTo('.gotit[data-agent="B"]');
  await sleep(2500);
  if (await evaluate(flagged("B"))) {
    await caption("Got it clears a flag by hand.");
    await click('.gotit[data-agent="B"]');
    await until(`!${flagged("B")}`, 10000).catch(() => {});
    await sleep(1800);
  }
} else {
  await sleep(1800);
}
await caption(LABELS_CAPTION);
await click("#key");
await sleep(3000);
const end = await evaluate("points[points.length - 1]");
await caption(`${count(end.seen)} tokens read. Sentinel holds ${count(end.cached)}. Keeping everything would hold ${count(end.kept)}.`);
await sleep(2400);
await caption("");
await sleep(400);
// -----------------------------------------------------------------------------

// Nothing in the take should have scrolled the page or either column.
const scrolled = await evaluate(`window.scrollY + [...document.querySelectorAll(".col")].reduce((sum, col) => sum + col.scrollTop, 0)`);
if (scrolled) console.warn(`Warning: the page was scrolled by ${scrolled}px during the take.`);
recording = false;
await capture;
writeFileSync(join(out, "manifest.json"),
  JSON.stringify({ end: Date.now() - started, frames }));
console.log(`${frames.length} frames, ${((Date.now() - started) / 1000).toFixed(1)} s -> ${out}`);
socket.close();
chrome.kill();
await sleep(500);
try { rmSync(profile, { recursive: true, force: true }); } catch {}
process.exit(0);
