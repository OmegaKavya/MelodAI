// What the server accepts (ALLOWED and FORMATS in server/main.py), kept out of
// the component so a plain node test can hold the two in step.
//
// Extensions only. A MIME type is broader than the extension it is named for:
// audio/ogg also offers .opus and .oga, and audio/mpeg offers .mp2, all of
// which the server refuses on arrival.
export const ACCEPT = ".mp3,.wav,.flac,.ogg";

// The server's MAX_BYTES.
export const MAX_BYTES = 25 * 1024 * 1024;

// Why the server would refuse this file, or null. Asked first because the
// answer otherwise costs waking the server, and an upload it cuts off part way
// reaches the page as a lost connection rather than as a reason.
export function refusal({ name, size }) {
  const suffix = /\.[^.]*$/.exec(name)?.[0].toLowerCase();
  if (!suffix || !ACCEPT.split(",").includes(suffix)) {
    return `${suffix || "A file with no extension"} is not an audio format this reads. MP3, WAV, FLAC and OGG work.`;
  }
  if (size > MAX_BYTES) return "That file is over the 25 MB limit, which is a full length song at a normal bitrate.";
  if (size === 0) return "That file was empty.";
  return null;
}

export const UPLOAD_PROMPT = "Drop an MP3, WAV, FLAC or OGG, or choose a file.";
