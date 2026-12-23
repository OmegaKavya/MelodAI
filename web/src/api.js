// One place that knows the server exists.
//
// The client is served from Firebase and the API from a separate free tier
// host, so requests carry an absolute base in production. In development Vite
// proxies /api and the base is empty.
const BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

const UNREACHABLE = "The server did not answer. It sleeps when nobody is using it and can take a minute "
  + "or so to wake, so wait a moment and try again. The worked example needs no server.";

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, options);
  } catch {
    // The browser's own message differs by browser and explains nothing.
    throw new Error(navigator.onLine === false
      ? "You are offline. Connect and try again."
      : UNREACHABLE);
  }
  if (!response.ok) {
    // These come from the host while the server is down or waking.
    let detail = [502, 503, 504].includes(response.status)
      ? UNREACHABLE
      : `The server could not finish that one (error ${response.status}). Try again, or try another file.`;
    try {
      const body = await response.json();
      if (body && body.detail) detail = body.detail;
    } catch {
      // A body that is not JSON means the server fell over rather than
      // refusing politely, so the message above stands.
    }
    throw new Error(detail);
  }
  return response.json();
}

// The corpus ships inside the bundle. The map is the finding, and it should
// not be blank for thirty seconds while a sleeping free instance wakes up.
export { default as corpus } from "./corpus.json";

// Kept for parity with the server, and used by nothing on the happy path.
export const fetchCorpus = () => request("/api/corpus");

export function analyse(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/analyse", { method: "POST", body: form });
}

// The spectrogram arrives as raw RGB bytes rather than a PNG, so the server
// needs no image encoder and the client can draw it at any size.
export function decodePixels(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}
