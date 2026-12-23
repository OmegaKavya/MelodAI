import React from "react";
import Panel from "./Panel.jsx";
import "./Finding.css";

// Why the page claims one thing.
//
// The long version lives in the case study. This is the short one, because
// the hero shows a failure figure and a reader who never clicks through
// deserves to know how it resolved.

// How often a song's closest neighbour carries its label, and how often a
// random song would: that label's share of the corpus. Drawn rather than
// listed, so the gap is the thing you see first.
const PROBE = [
  { label: "Energetic songs", value: 85, chance: 21, tone: "win" },
  { label: "Peaceful songs", value: 45, chance: 36, tone: "fail" },
];

export default function Finding() {
  return (
    <Panel className="finding" aria-labelledby="finding-heading">
      <p className="eyebrow">Why it only reports energy</p>
      <h2 id="finding-heading">A third of the model never worked</h2>

      <div className="finding-grid">
        <div className="finding-text">
          <p>
            The first version sorted songs into three moods and reported 66%
            accuracy. Scored per song rather than per spectrogram image, it
            found <b>none of the nine peaceful tracks</b>. Two classes had been
            carrying a third that never worked at all.
          </p>
          <p>
            That is a property of the audio, not the architecture. Five
            architectures all stopped at about two thirds. Probing the
            embeddings directly says why: energetic songs sit in a region of
            their own, and peaceful and emotional ones lie on top of each other.
          </p>
          <p>
            Energy alone scored <b>26 out of 26</b>, where always answering
            quiet scores 21. That is not a test on fully unseen songs: training
            stopped at the round that did best on those same 26. The model
            running here was then trained on all 131 songs, so it has no
            held-out score of its own.
          </p>
          <p>
            So the page claims the one thing that holds, and shows you the
            evidence behind it rather than asking you to take the number on
            trust.
          </p>
        </div>

        <figure className="finding-chart">
          <figcaption>Closest song has the same label, 131 songs</figcaption>
          <ul>
            {PROBE.map((row) => (
              <li key={row.label}>
                <span className="fc-label">{row.label}</span>
                <span className="fc-track">
                  <span className={`fc-bar ${row.tone}`} style={{ width: `${row.value}%` }} />
                  <span className="fc-chance" style={{ left: `${row.chance}%` }} />
                </span>
                <span className="fc-value">{row.value}%</span>
              </li>
            ))}
          </ul>
          <p className="fc-key">
            <span className="fc-chance-key" aria-hidden="true" />
            Picking a song at random: {PROBE.map((row) => `${row.chance}%`).join(" and ")}
          </p>
        </figure>
      </div>
    </Panel>
  );
}
