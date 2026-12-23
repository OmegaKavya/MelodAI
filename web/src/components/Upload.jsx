import React, { useCallback, useRef, useState } from "react";
import Panel from "./Panel.jsx";
import Progress from "./Progress.jsx";
import { ACCEPT, UPLOAD_PROMPT } from "../formats.js";
import "./Upload.css";

// Styled as a cinema ticket because that is the one object in this visual
// language that means "put this in and something happens".
export default function Upload({ onFile, onSample, status, error, filename, isSample }) {
  const inputRef = useRef(null);
  const [over, setOver] = useState(false);
  const working = status === "working";

  const take = useCallback(
    (file) => {
      if (file) onFile(file);
    },
    [onFile]
  );

  const drop = useCallback(
    (event) => {
      event.preventDefault();
      setOver(false);
      if (!working) take(event.dataTransfer.files?.[0]);
    },
    [take, working]
  );

  return (
    <Panel className="upload" aria-labelledby="upload-heading">
      <h2 id="upload-heading" className="visually-hidden">Upload a song</h2>

      <div
        className={`ticket${over ? " over" : ""}${working ? " working" : ""}`}
        onDragOver={(e) => { e.preventDefault(); if (!working) setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <div className="ticket-stub" aria-hidden="true">
          <span className="deva">सं</span>
        </div>

        <div className="ticket-body">
          <p className="eyebrow">{working ? "Listening" : "Admit one track"}</p>
          <p className="ticket-line">
            {working
              ? "Running YAMNet over every 0.96 second window."
              : filename
              ? filename
              : UPLOAD_PROMPT}
            {isSample && !working && (
              <em className="ticket-tag">prepared example</em>
            )}
          </p>

          <div className="ticket-actions">
            <button
              type="button"
              className="ticket-button"
              onClick={() => inputRef.current?.click()}
              disabled={working}
            >
              {working ? "Working" : filename ? "Choose another" : "Choose a file"}
            </button>

            {/* Most visitors will not have a Hindi film song to hand. Without
                this they never see the page do anything. */}
            <button
              type="button"
              className="ticket-ghost"
              onClick={onSample}
              disabled={working}
            >
              Or see a worked example
            </button>
          </div>

          {/* Opened by the button above, which is what a keyboard or a screen
              reader meets. Shown to neither, or it is a second, nameless stop. */}
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            hidden
            onChange={(e) => { take(e.target.files?.[0]); e.target.value = ""; }}
          />
        </div>
      </div>

      {working && <Progress />}

      {/* Always present: a live region added along with its text is not
          reliably read out. */}
      <p className="visually-hidden" role="status">
        {status === "done" && filename ? `The analysis of ${filename} is shown below.` : ""}
      </p>

      {status === "failed" && (
        <p className="upload-error" role="alert">{error}</p>
      )}

      <p className="upload-small">
        Audio is analysed and discarded. Nothing is stored, and the first ninety
        seconds are all that is read.
      </p>
    </Panel>
  );
}
