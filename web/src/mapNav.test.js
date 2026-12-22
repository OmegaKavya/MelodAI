import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { keyTarget, nextIndex, pointState, shownIndex } from "./mapNav.js";

test("an arrow prefers the point on its own line over a nearer one off to the side", () => {
  // From the origin, rightwards: [3, 0] is in line, [1, 3] is nearer along x
  // but a row away.
  const xy = [[0, 0], [1, 3], [3, 0]];
  assert.equal(nextIndex(xy, 0, "ArrowRight"), 2);
});

test("ArrowUp looks toward smaller y, as drawn on screen", () => {
  const xy = [[0, 0], [0, -4], [0, 4]];
  assert.equal(nextIndex(xy, 0, "ArrowUp"), 1);
  assert.equal(nextIndex(xy, 0, "ArrowDown"), 2);
});

test("an arrow with nothing beyond stays put, and other keys are ignored", () => {
  const xy = [[0, 0], [5, 0]];
  assert.equal(nextIndex(xy, 1, "ArrowRight"), 1);
  assert.equal(nextIndex(xy, 0, "a"), 0);
});

test("Home and End go to the leftmost and rightmost points", () => {
  const xy = [[2, 0], [-7, 3], [9, -1], [4, 4]];
  assert.equal(nextIndex(xy, 0, "Home"), 1);
  assert.equal(nextIndex(xy, 0, "End"), 2);
});

test("arrows alone can reach every song on the real map", () => {
  const corpus = JSON.parse(readFileSync(new URL("./corpus.json", import.meta.url)));
  const xy = corpus.map((s) => [s.x, -s.y]);
  const seen = new Set([0]);
  const queue = [0];
  while (queue.length) {
    const at = queue.pop();
    for (const key of ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]) {
      const to = nextIndex(xy, at, key);
      if (!seen.has(to)) {
        seen.add(to);
        queue.push(to);
      }
    }
  }
  assert.equal(seen.size, corpus.length);
});

test("a modified arrow is left to the browser", () => {
  const xy = [[0, 0], [5, 0]];
  assert.equal(keyTarget(xy, 1, { key: "ArrowLeft" }), 0);
  for (const modifier of ["altKey", "ctrlKey", "metaKey", "shiftKey"]) {
    assert.equal(keyTarget(xy, 1, { key: "ArrowLeft", [modifier]: true }), null, modifier);
  }
});

test("a movement key at the edge is still handled, any other key is not", () => {
  const xy = [[0, 0], [5, 0]];
  assert.equal(keyTarget(xy, 1, { key: "ArrowRight" }), 1);
  assert.equal(keyTarget(xy, 1, { key: "Tab" }), null);
});

test("the focused song comes back after the pointer crosses the map", () => {
  let state = { hovered: null, focused: null };
  const after = (type, index) => {
    state = pointState(state, { type, index });
    return shownIndex(state);
  };
  assert.equal(after("focus", 0), 0);
  assert.equal(after("enter", 5), 5);
  assert.equal(after("leave"), 0);
  assert.equal(after("enter", 5), 5);
  assert.equal(after("blur"), 5);
  assert.equal(after("leave"), null);
});

test("whichever of pointer and focus moved last is shown", () => {
  const run = (...events) => shownIndex(events.reduce(
    (state, [type, index]) => pointState(state, { type, index }),
    { hovered: null, focused: null },
  ));
  // The pointer is left resting on a dot while the arrows move the focus.
  assert.equal(run(["enter", 2], ["focus", 7]), 7);
  assert.equal(run(["enter", 2], ["focus", 2], ["blur"], ["focus", 3]), 3);
  assert.equal(run(["focus", 7], ["enter", 2]), 2);
  assert.equal(run(["focus", 7], ["enter", 2], ["leave"]), 7);
  assert.equal(run(["enter", 2], ["focus", 7], ["leave"]), 7);
  assert.equal(run(["enter", 2], ["focus", 7], ["blur"]), 2);
});
