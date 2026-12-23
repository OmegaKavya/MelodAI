// The short video about the site.
//
// The files are served from GitHub Pages, one copy for this site and the
// portfolio. Firebase's free plan allows 10 GB of transfer a month for all the
// sites in a project together and switches them off past it, so plays must not
// count there.
//
// The folder holds wide.mp4 and wide.webp (16:9), phone.mp4 and phone.webp
// (9:16), and must be online before the site is deployed with a length here.
export const VIDEO_BASE = "https://omegakavya.github.io/videos/melodai";

// While `seconds` is 0 the page shows no video and no empty space. `about`
// tells a screen reader what the pictures show: the video has music and no
// speech.
export const siteVideo = {
  seconds: 44,
  about: "131 Hindi film songs stand in one crowd, the high energy ones light up and move to a side of their own, and then the MelodAI site takes an example song, shows its energy, reads it second by second and lists songs like it.",
};
