import React from "react";
import Panel from "./Panel.jsx";
import { barWidth, LEFT_OFF } from "../hears.js";
import "./Hears.css";

// YAMNet's AudioSet layer, which neither the energy head nor the neighbour
// search reads. Broad labels such as "Music" are filtered server side: every
// song scores high on them, so they carry no information about this song.
export default function Hears({ hears }) {
  return (
    <Panel className="hears" aria-labelledby="hears-heading">
      <h2 id="hears-heading">What the network hears</h2>
      <p className="note">
        These are the general sound classes of a network trained on YouTube
        clips, so weak matches and odd names are common, and neither the
        verdict nor the closest songs are worked out from them.
      </p>
      <p className="note">
        Each score is that class on its own, out of 100%, averaged over every
        window. Left off the list: {LEFT_OFF.join("; ")}.
      </p>

      <ul className="hears-list">
        {hears.map((item) => (
          <li key={item.name}>
            <span className="hears-name">{item.name}</span>
            <span className="hears-track">
              <span className="hears-bar" style={{ width: barWidth(item.score) }} />
            </span>
            <span className="hears-value">{(item.score * 100).toFixed(1)}%</span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}
