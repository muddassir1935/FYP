import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const script = readFileSync(new URL("../src/frontend/app.js", import.meta.url), "utf8");

function status(state, source_label = "") {
  return { state, source_label, weights_label: "best.pt", elapsed_s: 0, snapshots: 0,
    frames: 0, detections: 0, confirmed: 0, display_fps: 0, detect_fps: 0 };
}

async function consoleFixture() {
  const elements = new Map();
  const requests = [];
  const choice = { value: "video" };
  function element(id) {
    if (!elements.has(id)) {
      elements.set(id, {
        value: "", options: [], listeners: {}, classList: { add() {} },
        addEventListener(event, fn) { this.listeners[event] = fn; },
        appendChild(option) { this.options.push(option); },
        querySelector() { return choice; },
        querySelectorAll() { return []; },
        removeAttribute(name) { delete this[name]; },
      });
    }
    return elements.get(id);
  }
  let booting = true;
  const response = (body, ok = true) => ({ ok, status: ok ? 200 : 500, json: async () => body });
  const context = vm.createContext({
    document: { getElementById: element, querySelectorAll: () => [],
      createElement: () => ({}), addEventListener() {} },
    window: { confirm: () => true },
    fetch: (path, { method = "GET" } = {}) => {
      if (booting) {
        const data = {
          "/api/sources": [], "/api/weights": [{ id: "best.pt" }],
          "/api/snapshots": [], "/api/defaults": {}, "/api/run/status": status("idle"),
        };
        assert.ok(Object.hasOwn(data, path), path);
        return Promise.resolve(response(data[path]));
      }
      return new Promise(resolve => {
        requests.push({ path, method, reply: (body, ok) => resolve(response(body, ok)) });
      });
    },
    setTimeout() {},
    clearTimeout() {},
    setInterval() {},
  });
  vm.runInContext(script, context, { filename: "src/frontend/app.js" });
  await new Promise(resolve => setImmediate(resolve));
  booting = false;
  assert.equal(element("state-pill").textContent, "Idle");
  return {
    context, requests, element,
    start: () => element("run-form").listeners.submit({ preventDefault() {} }),
    stop: () => element("btn-stop").listeners.click(),
    pauseOrResume: () => element("btn-pause").listeners.click(),
    poll: () => vm.runInContext("pollStatus()", context),
  };
}

test("pure ordering rejects older intents, duplicate replies and out-of-order replies", async () => {
  const { context } = await consoleFixture();
  const decide = vm.runInContext("isCurrentStatus", context);
  assert.equal(decide({ intent: 1, sequence: 9 }, 2, 7), false);
  assert.equal(decide({ intent: 2, sequence: 6 }, 2, 7), false);
  assert.equal(decide({ intent: 2, sequence: 7 }, 2, 7), false);
  assert.equal(decide({ intent: 2, sequence: 8 }, 2, 7), true);
});

test("stale stopped poll cannot overwrite optimistic warmup", async () => {
  const ui = await consoleFixture();
  const oldPoll = ui.poll();
  const start = ui.start();
  assert.equal(ui.element("state-pill").textContent, "Warming up");
  assert.equal(ui.element("stream").hidden, true);
  ui.requests[0].reply(status("stopped"));
  await oldPoll;
  assert.equal(ui.element("state-pill").textContent, "Warming up");
  await ui.poll();
  assert.equal(ui.requests.length, 2, "do not poll while a command is pending");
  ui.requests[1].reply(status("running", "new clip"));
  await start;
  assert.equal(ui.element("state-pill").textContent, "Running");
  assert.match(ui.element("run-status-line").textContent, /new clip/);
});

test("stop during warmup cannot be undone by an older start reply", async () => {
  const ui = await consoleFixture();
  const firstStart = ui.start();
  const stop = ui.stop();
  ui.requests[1].reply(status("starting"));
  await stop;
  assert.equal(ui.element("state-pill").textContent, "Stopping");
  assert.equal(ui.element("btn-start").disabled, true);
  const poll = ui.poll();
  ui.requests[2].reply(status("stopped"));
  await poll;
  const nextStart = ui.start();
  ui.requests[3].reply(status("running", "second clip"));
  await nextStart;
  ui.requests[0].reply({ detail: "old start failed" }, false);
  await firstStart;
  assert.match(ui.element("run-status-line").textContent, /second clip/);
  assert.equal(ui.element("error-box").hidden, true);
  assert.equal(ui.element("btn-start").disabled, true);
});

test("pause and resume work, and delayed pause cannot revive a stopped run", async () => {
  const ui = await consoleFixture();
  const start = ui.start();
  ui.requests[0].reply(status("running", "clip"));
  await start;
  const pause = ui.pauseOrResume();
  assert.equal(ui.requests[1].path, "/api/run/pause");
  ui.requests[1].reply(status("paused", "clip"));
  await pause;
  assert.equal(ui.element("btn-pause").textContent, "Resume");
  const resume = ui.pauseOrResume();
  assert.equal(ui.requests[2].path, "/api/run/resume");
  ui.requests[2].reply(status("running", "clip"));
  await resume;
  const oldPause = ui.pauseOrResume();
  const stop = ui.stop();
  ui.requests[4].reply(status("stopped"));
  await stop;
  ui.requests[3].reply(status("paused", "clip"));
  await oldPause;
  assert.equal(ui.element("state-pill").textContent, "Stopped");
  assert.equal(ui.element("stream").hidden, true);
});
