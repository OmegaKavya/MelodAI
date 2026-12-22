// The classes the server keeps off the list: GENERIC in melodai/runtime.py.
export const LEFT_OFF = [
  "Music", "Speech", "Musical instrument", "Sound effect", "Silence",
  "Inside, small room", "Audio logo",
];

// A score is a probability for that class on its own, so the bar shows it on a
// fixed 0 to 100 scale. Scaling to the strongest entry would draw a 3% match
// as a full bar.
export function barWidth(score) {
  return `${Math.min(1, Math.max(0, score)) * 100}%`;
}
