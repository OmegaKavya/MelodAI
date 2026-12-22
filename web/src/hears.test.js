import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { barWidth, LEFT_OFF } from "./hears.js";

test("a weak match draws a short bar, however it ranks", () => {
  assert.equal(barWidth(0.03), "3%");
  assert.equal(barWidth(0.5), "50%");
  assert.equal(barWidth(1.2), "100%");
});

test("the page names exactly the classes the server leaves off", () => {
  const source = readFileSync(new URL("../../melodai/runtime.py", import.meta.url), "utf8");
  const block = source.match(/^GENERIC = \{([^}]*)\}/m)[1];
  const server = [...block.matchAll(/"([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual([...LEFT_OFF].sort(), server.sort());
});
