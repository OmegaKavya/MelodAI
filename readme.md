# MelodAI

**What a neural network can actually tell about a Bollywood track, and what it cannot.**

**[Live](https://melodai.web.app)** · React on Firebase Hosting, FastAPI on Render.

This began as a three-way mood classifier reporting 66% accuracy. It is now
an energy detector that scored 26 of 26, though not on fully unseen songs
([below](#what-26-of-26-is-worth)), plus the measurement explaining why the
other two thirds of the original problem are not solvable with this data.

That change is the project.

---

## The finding

![What the model can and cannot separate](models/embedding_map.png)

One point per song: YAMNet embeddings, projected. `energetic` occupies its own
region. `emotional` and `peaceful` have no boundary between them.

Measured in the full 1024 dimensions, before any projection:

| class | nearest neighbour shares its label | chance | lift |
|---|---|---|---|
| energetic | **85.2%** | 20.6% | **4.13x** |
| emotional | 59.6% | 43.5% | 1.37x |
| peaceful | 44.7% | 35.9% | 1.25x |

Silhouette score across the three: **0.073**, where 1 is well separated.

Mainstream Bollywood sits in a narrow band of tempo, instrumentation and
production. A party track leaves that band; a romantic, sad or calm one does
not. **Arousal is recoverable from this audio. Valence, at 131 songs, is not.**

Five architectures across two representations all stopped at about two thirds.
The ceiling was the data, not the model.

---

## What the app does

Upload a track and it shows the working, not just a label.

- **Energy**, averaged over every 0.96 second window. The one prediction the data supports.
- **Energy through the track**, so a build or a drop is visible rather than averaged away.
- **What the network hears**: the highest-scoring AudioSet classes from YAMNet's final layer, with broad labels such as Music and Speech left off. These are general sound classes and the scores are low: across the 131 corpus songs the strongest listed class has a median of under 4%, so a few odd names are normal. A party track reads *Dance music, Disco, House, Techno*; a ballad reads *Singing, Lullaby, Music of Asia*. Neither the verdict nor the closest songs use these names.
- **Closest songs in the corpus**, by cosine similarity in the embedding space. Not a genre lookup; this is what "sounds alike" means to the model.
- **Where it lands** on the corpus map: the map is a UMAP fitted on the corpus, and an upload is positioned at the similarity-weighted average of its five nearest songs. That agrees with re-running the projection to within about 13% of the map's width, so the star marks a neighbourhood, not an exact point.
- **The project's own spectrogram encoding**: red percussive, green harmonic plus chroma, blue mel plus spectral contrast.

---

## How it got here

| step | result |
|---|---|
| Original CNN, as reported | 66% over three classes |
| Same model, clean song-grouped holdout | 64%, with `peaceful` at **0 of 9** |
| Retrained on fixed data and augmentation | 64%, all three classes working |
| EfficientNet transfer | 60% on reload, overfitting gap closed |
| YAMNet embeddings | 68%, `peaceful` still 1 of 9 |
| Energy only | **26 of 26**, on songs that also decided when training stopped |

### What 26 of 26 is worth

The 26 songs were kept out of the training data, but not out of the training.
`scripts/experiment_taxonomy.py` checks accuracy on them after every round,
stops when it has not improved for 30, and keeps the weights from the round
that did best on them. So the songs being scored also chose the model, and the
figure is not from fully unseen songs. Choosing that way tends to flatter.

Always answering "not high energy" gets 21 of 26. Taking the figure at face
value, 26 songs still only support a 95% interval of 87% to 100%.

The model the app runs is a different one: `scripts/build_app_assets.py` trains
it on all 131 songs for a fixed 40 rounds, so no song is left to score it on.
A fair figure would need a third set of songs that neither trains the model nor
decides when to stop. That has not been measured.

### Three defects

Three defects were found along the way, each by checking rather than assuming:

**Training and serving built different spectrograms.** The app produced a plain
mel at a different hop length, stacked into three identical greyscale channels
and zero-padded into a 224x224 frame, leaving 43% of the image black. Nothing
raised; the probabilities simply sat near a third each.

**The augmentation was photographic.** `rotation_range`, `shear_range`,
`horizontal_flip` and a vertical shift commented as a time shift, applied to a
spectrogram whose vertical axis is frequency and whose green channel is chroma.

**Five songs carried contradictory labels.** The source CSV lists 11 songs under
more than one category; 150 rows resolve to 137 URLs. Identical audio was filed
under two moods, verified by hash.

Full detail in [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
# What the deployed service installs. No TensorFlow.
pip install -r server/requirements.txt
# API (serves the built client too, if web/dist exists)
uvicorn server.main:app --port 8711

# Client, in a second shell: proxies /api to the above
cd web && npm install && npm run dev
```

Deploying the client to Firebase builds it with the API address in
`web/.env.firebase` (`npm run build:firebase`, which `firebase deploy` runs
first). The plain `npm run build` has no API address, which is what the Docker
image wants: one process serves both.

`requirements.txt` is the training and experiments stack, kept apart from the
server's. Its pins are deliberate: TensorFlow 2.16 needs `numpy<2` and
`protobuf<5`, Streamlit from 1.40 needed `protobuf>=5.26`, umap-learn 0.6
needs `numpy>=2`, and umap-learn 0.5 fails on scikit-learn newer than 1.5.
Loosening any one of them installs cleanly and fails at
import.

Tests run against the server's pinned dependencies plus a few more, and on
every push through GitHub Actions:

```bash
pip install -r tests/requirements.txt
pytest tests/
```

One test loads the retired CNN and so needs TensorFlow; it skips where
TensorFlow is not installed and runs in the training environment.

To rebuild from audio:

```bash
python scripts/generate_smart_segments.py     # spectrograms, for the retired CNN path only
python scripts/yamnet_embeddings.py           # embeddings, cached
python scripts/build_app_assets.py            # energy model, corpus, projector
python scripts/evaluate_song_level.py         # honest per-song evaluation
python scripts/experiment_taxonomy.py         # the grouping sweep
pytest tests/                                 # 40 tests, one needing TensorFlow
(cd web && npm test)                          # 17 tests
```

---

## Known limits

- 131 songs after removing contradictory labels. Every figure here carries a
  wide interval.
- The energy model has never been scored on songs that played no part in
  building it.
- The corpus is mainstream Hindi film music. Nothing here is claimed to
  generalise beyond it.
- Upload is the only way in: MP3, WAV, FLAC or OGG. M4A and AAC are refused,
  because an upload is decoded from memory, where neither can be.
- Valence remains unsolved, and solving it needs more data and probably labels
  that are not one category per song.

## License

The code is [MIT](LICENSE). The songs used for training are not in this repository and belong to their owners.
