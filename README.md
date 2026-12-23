# plantlapse

Per-plant timelapses from any RTSP camera, with no setup per plant.

Point it at a camera that sees your plants. Every 15 minutes it takes a frame, finds every plant in it,
works out which plant is which by how it looks, and saves a steady square close-up of each one. Bring in a third
plant and it gets its own timelapse within the hour. Move one, swap two, or let the wind knock a pot over, and
each timelapse follows its own plant.

![Two plants over two days, each in its own steady frame](docs/demo/two-plants.jpg)

[A carnivorous plant over two days (8 s)](docs/demo/carnivorous-plant-timelapse.mp4)

## How it decides which plant is which

- **Finding plants:** [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), open-vocabulary
  detection. Queries are "a potted plant", "a plant in a pot", and so on, with negatives ("a bush", "a hedge",
  "a lawn") so garden shrubs don't count. It runs on tiles plus a close-up around each known plant, four at a time.
- **Telling them apart:** [DINOv2](https://huggingface.co/facebook/dinov2-small) appearance embeddings, matched
  to known plants with a Hungarian assignment over appearance, position and size.
- **New plants:** something that scores as a plant three captures in a row gets its own identity.
- **Scenery:** if the same spot looked the same a day earlier, the thing was already there (a shrub, a planter
  that never moves). It is tracked but hidden, so it never shows up as a "new plant".
- **Moves and swaps:** a plant that is still where it was can't be taken by a look-alike elsewhere. Two plants
  never share a box, so a swap resolves to the right plants.
- **Steady framing:** each plant's crop size follows the upper quartile of its last two days of boxes and eases
  by at most 1% per capture, so a detector that boxes only the pot every late afternoon, or a box that reaches
  into the hedge, can't zoom the timelapse. Moving the plant resets it.
- **Pins:** in a garden full of green, matching by looks can slowly drift onto a shrub. Pin a plant (see Tools) and it is
  held at its place by lining up the background of each frame, to within a couple of pixels, even while something
  stands in front of it. If you carry it somewhere else in view, it is followed there and pinned again by itself.
- **Night:** day and night come from the sun's elevation at your location, not the picture. A camera under a
  porch light shoots in colour all night, and lamplight changes how plants look. At night, frames are saved at
  each plant's last daylight framing and identities never change.

Every rule above has a unit test that fails without it (`tests/`).

## Run it

```bash
cp .env.example .env    # set PLANTLAPSE_STREAM_URL and PLANTLAPSE_TOKEN at least
docker compose up -d --build
curl -s localhost:5056/health
```

It runs on CPU. A daylight capture that the models read takes 2 to 3 minutes on 4 cores, longer with many plants. Night
captures skip the models. Once every plant you haven't hidden is pinned (see Tools), the models read one daylight capture an
hour, and the ones between take a few seconds. A carried or new plant is then picked up within about an hour and a half.
Compose caps it at 4 cores and 4 GB.

| Variable | Default | |
|---|---|---|
| `PLANTLAPSE_STREAM_URL` | — | RTSP (or any ffmpeg input) of the camera. Credentials in the URL are redacted from errors |
| `PLANTLAPSE_SNAPSHOT_URL` | — | optional: the camera's own JPEG snapshot URL, tried first. A camera JPEG keeps leaf detail that a low-bitrate stream keyframe smears. Token-like query values are redacted from errors |
| `PLANTLAPSE_TOKEN` | — | bearer token for every route except `/health` |
| `PLANTLAPSE_CAMERA` | `cam` | name used in storage paths |
| `PLANTLAPSE_LATLON` | — | `"lat,lon"` of the camera. Without it, night is guessed from colour saturation |
| `PLANTLAPSE_INTERVAL_MIN` | `15` | minutes between captures |
| `PLANTLAPSE_LOOK_MIN` | `60` | minutes between daylight captures the models read once every shown plant is pinned. `0` reads all |
| `PLANTLAPSE_BURST` | `3` | keyframes grabbed per capture. The sharpest one is kept (wind blurs leaves) |
| `PLANTLAPSE_CROP_PX` | `768` | side of each plant's saved close-up |
| `PLANTLAPSE_TORCH_THREADS` | `4` | CPU threads for the models |
| `PLANTLAPSE_FRAMES` / `PLANTLAPSE_STATE` / `PLANTLAPSE_HF_CACHE` | | host directories for frames, the SQLite database (keep it on local disk) and model weights |

Storage is about 25 MB a day of raw frames plus about 10 MB a day per plant.

## API

| Route | |
|---|---|
| `GET /health` | public. Liveness and last capture time, no error text |
| `GET /status` | last error in full (redacted) |
| `GET /plants` · `GET /plants/{id}` | plants, with a thumbnail of the newest daylight frame the plant was found in |
| `PATCH /plants/{id}` | `{"name": ..., "hidden": ...}` |
| `POST /plants/{id}/merge` | `{"into": "<id>"}`, for when two identities are one plant |
| `GET /plants/{id}/frames` · `/frames/{stamp}.jpg` | the per-plant close-ups. `located:false` means it wasn't found in that capture |
| `GET /plants/{id}/timelapse.mp4?range=day\|week\|month\|all` | H.264, rendered on demand and cached. The frame rate adapts so short histories still give a clip worth watching |
| `GET /captures/latest.jpg` | the newest whole frame with each plant boxed and named |

## Tools

- `python -m plantlapse.tick process --reset --since <stamp>` rebuilds identities from stored frames.
  Leave a day of frames before `--since` so scenery can be recognised.
- `python -m plantlapse.backfill --recordings <dir> --camera <name> --out <frames dir>` fills past slots
  from [Frigate](https://frigate.video) recordings, if you have them.
- `python -m plantlapse.tick reframe` re-cuts every plant's crops under the current framing rules, keeping identities.
- `python -m plantlapse.tick pin <plant id> <stamp> <x0,y0,x1,y1>` says where a plant stands in one stored frame. Pin it
  again after you re-aim the camera: until then it reads "not seen", and no new plants are founded from the new view.
- `python -m plantlapse.tick recut <plant id> --since <stamp>` re-cuts a pinned plant's stored close-ups from there on.
- `python -m plantlapse.sheet <out dir>` writes a contact sheet per plant, to check identities by eye.

## License

Apache-2.0. The models are Apache-2.0 too (OWLv2, DINOv2).
