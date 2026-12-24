import React, { useCallback, useEffect, useState } from "react";
import { analyse, corpus as bakedCorpus } from "./api";
import { refusal } from "./formats.js";
import Hero from "./components/Hero.jsx";
import Upload from "./components/Upload.jsx";
import Verdict from "./components/Verdict.jsx";
import Timeline from "./components/Timeline.jsx";
import Hears from "./components/Hears.jsx";
import Neighbours from "./components/Neighbours.jsx";
import MoodMap from "./components/MoodMap.jsx";
import Finding from "./components/Finding.jsx";
import Signature from "./components/Signature.jsx";
import SiteVideo from "./components/SiteVideo.jsx";
import "./App.css";

export default function App() {
  // Baked into the bundle at build time by scripts/bake_corpus.py, so the map
  // draws on first paint with no request at all.
  const corpus = bakedCorpus;
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  // The uploaded file, playable in place. It never leaves the browser again:
  // the timeline plays it locally so the cursor can be watched moving across
  // the image the model was shown. Revoked when replaced.
  const [audioUrl, setAudioUrl] = useState(null);
  useEffect(() => () => { if (audioUrl) URL.revokeObjectURL(audioUrl); }, [audioUrl]);

  // Loaded only when asked for, so the 327 kB of precomputed result is not
  // in the path of every visitor who does intend to upload something.
  const showSample = useCallback(async () => {
    setStatus("working");
    setError("");
    try {
      const mod = await import("./sample.json");
      setAudioUrl(null);
      setResult(mod.default);
      setStatus("done");
    } catch {
      setError("The sample could not be loaded.");
      setStatus("failed");
    }
  }, []);

  const run = useCallback(async (file) => {
    const refused = refusal(file);
    if (refused) {
      setError(refused);
      setStatus("failed");
      return;
    }
    setStatus("working");
    setError("");
    try {
      const data = await analyse(file);
      setAudioUrl(URL.createObjectURL(file));
      setResult(data);
      setStatus("done");
    } catch (failure) {
      setError(failure.message);
      setStatus("failed");
    }
  }, []);

  return (
    <>
      <Hero />
      <main className="shell">
        <Upload
          onFile={run}
          onSample={showSample}
          status={status}
          error={error}
          filename={result?.title}
          isSample={result?.sample}
        />

        {result && (
          <div className="results">
            <Verdict
              energy={result.energy}
              windows={result.windows}
              duration={result.duration}
              familiar={result.familiar}
            />
            <Timeline
              energy={result.energy}
              duration={result.duration}
              spectrogram={result.spectrogram}
              window={result.spectrogram_seconds}
              audioUrl={audioUrl}
            />
            <div className="two-up">
              <Hears hears={result.hears} />
              <Neighbours neighbours={result.neighbours} />
            </div>
            <MoodMap corpus={corpus} position={result.position} />
            <Finding />
          </div>
        )}

        {/* Below the upload box, and below the result once there is one. */}
        <SiteVideo />

        {/* Before anything is uploaded the page still has to say what it is
            and how the headline figures resolved. */}
        {!result && <Finding />}
        {!result && <MoodMap corpus={corpus} position={null} />}
      </main>

      <footer className="footer">
        <hr className="rule" />
        <Signature note="Built and measured end to end" />
        <p>
          <a href="https://github.com/OmegaKavya/MelodAI">Source and method</a>
          <span aria-hidden="true"> · </span>
          <a href="https://aggarwalkavya.web.app">More work by Kavya Aggarwal</a>
        </p>
      </footer>
    </>
  );
}
