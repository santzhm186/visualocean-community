import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";
import { selectSchedule } from "./run_ft1.mjs";

function reviewPage(answer) {
  const file = readFileSync(new URL("./blind_review/server.py", import.meta.url), "utf8");
  const src = file.split("<script>")[1].split("</script>")[0]
    .replace("__BASE_JSON__", '"/ft1"').replace("__HAS_THUMBS__", "false");
  const elements = {};
  const get = id => elements[id] ??= { classList: { add() {}, remove() {} } };
  const storage = new Map();
  const context = {
    AbortController, setTimeout, clearTimeout,
    crypto: { randomUUID: () => "reviewer" },
    document: { getElementById: get, querySelectorAll: () => [] },
    localStorage: { getItem: key => storage.get(key), setItem: (k, v) => storage.set(k, v) },
    fetch: async (url, opts) => {
      if (url.endsWith("/status")) return { json: async () => ({}) };
      assert.equal(url, "/ft1/api/answer");
      return answer(JSON.parse(opts.body));
    },
  };
  const page = vm.runInNewContext(src + "\n({state, enqueuePersist, showDone})", context);
  page.state.submissionId = "session";
  return { ...page, get, storage };
}

const trial = { trial_id: "PW1", kind: "pairwise" };
const ok = { ok: true, json: async () => ({ ok: true, trial_id: trial.trial_id }) };

test("a failed save is retryable and never marks an unconfirmed trial seen", async () => {
  let attempt = 0;
  const page = reviewPage(() => ++attempt === 1 ? { ok: false, status: 403 } : ok);
  page.enqueuePersist(trial, { q1: "tie" });
  assert.equal(page.state.confirmed.size, 0);
  await page.showDone();
  assert.equal(page.state.confirmed.size, 0);
  assert.equal(page.storage.has("ft1_seen_trials"), false);
  assert.match(page.get("doneInfo").textContent, /未确认保存/);
  assert.equal(page.get("moreBtn").disabled, true);
  await page.get("retryBtn").onclick();
  assert.equal(page.get("moreBtn").disabled, false);
  assert.equal(page.state.confirmed.size, 1);
  assert.deepEqual(JSON.parse(page.storage.get("ft1_seen_trials")), ["PW1"]);
});

test("multiple edits of one answer save serially and count once", async () => {
  const sent = [];
  let release;
  const wait = new Promise(resolve => { release = resolve; });
  const page = reviewPage(async body => {
    sent.push(body.q1);
    if (body.q1 === "left") await wait;
    return ok;
  });
  page.enqueuePersist(trial, { q1: "left" });
  page.enqueuePersist(trial, { q1: "right" });
  await Promise.resolve();
  assert.deepEqual(sent, ["left"]);
  release();
  await page.showDone();
  assert.deepEqual(sent, ["left", "right"]);
  assert.equal(page.state.confirmed.size, 1);
});

test("--only writes separate progress and summary files and rejects missing IDs", () => {
  const rows = [{ run_id: "r001" }, { run_id: "r002" }];
  assert.deepEqual(selectSchedule(rows, false, []), { rows, outputPrefix: "phase2_main" });
  assert.deepEqual(selectSchedule(rows, false, ["--only", "r001"]),
    { rows: [rows[0]], outputPrefix: "phase2_main_r001" });
  assert.throws(() => selectSchedule(rows, false, ["--only"]));
  assert.throws(() => selectSchedule(rows, false, ["--only", "r003"]));
});
