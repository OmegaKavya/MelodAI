// Arrow-key movement between scatter points, kept out of the component so it
// can be tested in Node.
//
// A point is a candidate for a direction when it lies strictly ahead of the
// current one on that axis. Among candidates the nearest wins, with sideways
// drift weighted double so the key keeps to the line the user pressed along
// instead of jumping to a closer point in a different row. Screen coordinates:
// y grows downward, so ArrowUp looks at smaller y.
const AHEAD = {
  ArrowRight: ([dx]) => dx,
  ArrowLeft: ([dx]) => -dx,
  ArrowDown: ([, dy]) => dy,
  ArrowUp: ([, dy]) => -dy,
};
const ACROSS = {
  ArrowRight: ([, dy]) => dy,
  ArrowLeft: ([, dy]) => dy,
  ArrowDown: ([dx]) => dx,
  ArrowUp: ([dx]) => dx,
};
const SIDEWAYS_WEIGHT = 2;

// `xy` is an array of [x, y] screen positions. Returns the index to move to,
// or `from` when nothing lies in that direction or the key is not a movement.
export function nextIndex(xy, from, key) {
  if (key === "Home") return extreme(xy, (a, b) => a[0] - b[0]);
  if (key === "End") return extreme(xy, (a, b) => b[0] - a[0]);
  const ahead = AHEAD[key];
  if (!ahead) return from;
  const [x, y] = xy[from];
  let best = from;
  let bestCost = Infinity;
  for (let i = 0; i < xy.length; i += 1) {
    if (i === from) continue;
    const delta = [xy[i][0] - x, xy[i][1] - y];
    const along = ahead(delta);
    if (along <= 0) continue;
    const cost = along + SIDEWAYS_WEIGHT * Math.abs(ACROSS[key](delta));
    if (cost < bestCost) {
      bestCost = cost;
      best = i;
    }
  }
  return best;
}

// The index a key press moves to, or null when the press is not the map's to
// handle. A modified key belongs to the browser: Alt+Left is Back.
export function keyTarget(xy, from, event) {
  const { key, altKey, ctrlKey, metaKey, shiftKey } = event;
  if (altKey || ctrlKey || metaKey || shiftKey) return null;
  if (!(key in AHEAD) && key !== "Home" && key !== "End") return null;
  return nextIndex(xy, from, key);
}

// The pointer and the keyboard focus are tracked separately, and whichever
// moved last is shown. A pointer passing over the map does not discard the
// focused song, and one left resting on a dot does not hide a later arrow move.
export function pointState(state, { type, index }) {
  if (type === "enter") return { ...state, hovered: index, focusIsNewer: false };
  if (type === "leave") return { ...state, hovered: null };
  if (type === "focus") return { ...state, focused: index, focusIsNewer: true };
  if (type === "blur") return { ...state, focused: null };
  return state;
}

export function shownIndex({ hovered, focused, focusIsNewer }) {
  return focusIsNewer ? focused ?? hovered : hovered ?? focused;
}

function extreme(xy, compare) {
  let best = 0;
  for (let i = 1; i < xy.length; i += 1) {
    if (compare(xy[i], xy[best]) < 0) best = i;
  }
  return best;
}
