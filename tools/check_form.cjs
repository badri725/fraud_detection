/* Exercise the browser JavaScript with a minimal DOM and the running Flask API. */
"use strict";
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const vm = require("node:vm");

(async () => {
  const nodes = {};
  const ids = ["payload","submit","load-low","load-high","decision","numbers","error","predict-form","score","cutoff"];
  for (const id of ids) nodes[id] = {
    events: {}, value: "", textContent: "", hidden: true, focus() {},
    addEventListener(name, fn) { this.events[name] = fn; },
  };
  const context = vm.createContext({
    document: {getElementById: id => nodes[id]},
    fetch: (url, opts) => fetch("http://127.0.0.1:" + (process.env.PORT || "8000") + url, opts),
  });
  vm.runInContext(readFileSync(join(__dirname, "../static/app.js"), "utf8"), context);
  const submit = () => nodes["predict-form"].events.submit({preventDefault() {}});
  for (const [button, expected] of [["load-low","Not flagged"],["load-high","Flag for review"]]) {
    await nodes[button].events.click();
    assert.equal(Object.keys(JSON.parse(nodes.payload.value)).length, 30);
    await submit();
    assert.equal(nodes.decision.textContent, expected);
    assert.equal(nodes.numbers.hidden, false);
    assert.equal(nodes.error.hidden, true);
    assert.equal(nodes.submit.disabled, false);
  }
  nodes.payload.value = '{"Time": 3}';
  await submit();
  assert.match(nodes.error.textContent, /Missing:/);
  assert.equal(nodes.numbers.hidden, true);
  nodes.payload.value = "{";
  await submit();
  assert.match(nodes.error.textContent, /not valid JSON/);
  console.log("Form JavaScript verified against live API: both examples and error paths.");
})().catch(error => { console.error(error); process.exitCode = 1; });
