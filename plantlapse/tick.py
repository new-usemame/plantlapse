"""One capture slot: grab a frame, find every plant in it, and write one framed picture per plant.

    python -m plantlapse.tick capture            # live: grab now, then process it
    python -m plantlapse.tick process [--reset] [--since STAMP]  # (re)process stored raw frames not yet processed
    python -m plantlapse.tick reframe            # re-cut every plant's crops under the current framing rules
    python -m plantlapse.tick pin PLANT STAMP X0,Y0,X1,Y1   # this plant stands in this box in that stored frame
    python -m plantlapse.tick recut PLANT --since STAMP     # re-cut its pictures from there on, from its pins

Runs as a short-lived process so the models' memory is returned to the host between slots.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import config as config_mod
from . import db as dbm
from . import view
from .storage import crop_path, parse_stamp, raw_path, stamp
from .tracker import (Box, Candidate, Det, Params, Plant, arrival, crop_window, hold, overlaps, part_of,
                      plant_from_candidate, remember, similarity, step, target_size, update_framing)


def log(msg: str) -> None:
    print(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}", flush=True)


def slot_time(now: dt.datetime, interval_min: int) -> dt.datetime:
    u = now.astimezone(dt.timezone.utc)
    m = (u.minute // interval_min) * interval_min
    return u.replace(minute=m, second=0, microsecond=0)


def grab_burst(url: str, n: int, workdir: Path) -> list[Path]:
    args = ["ffmpeg", "-loglevel", "error", "-y"]
    if url.startswith("rtsp"):
        args += ["-rtsp_transport", "tcp"]
    # Keyframes only: a grab that starts between keyframes decodes smeared, half-referenced
    # pictures ("Missing reference picture"). Typical IP cameras send one every 1–4 s.
    args += ["-skip_frame", "nokey", "-i", url, "-frames:v", str(n), "-fps_mode", "passthrough",
             "-q:v", "2", str(workdir / "f%02d.jpg")]
    subprocess.run(args, check=True, capture_output=True, timeout=60)
    return sorted(workdir.glob("f*.jpg"))


def grab_snapshots(url: str, n: int, workdir: Path, gap_s: float = 1.5) -> list[Path]:
    """n stills from a snapshot URL, gap_s apart. Only real JPEGs count: some camera web servers answer
    a wrong path with 200 and an HTML page. Errors never carry the URL, which may hold a token."""
    import urllib.request

    out: list[Path] = []
    for i in range(n):
        if i:
            time.sleep(gap_s)
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                body = r.read(20_000_000)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"snapshot request failed: {type(e).__name__} {getattr(e, 'code', '')}".rstrip()) from None
        if not body.startswith(b"\xff\xd8"):
            raise RuntimeError(f"snapshot is not a JPEG ({len(body)} bytes)")
        f = workdir / f"s{i:02d}.jpg"
        f.write_bytes(body)
        Image.open(f).load()
        out.append(f)
    return out


def capture(cfg: config_mod.Config) -> tuple[dt.datetime, Path, float]:
    from .vision import sharpness

    ts = slot_time(dt.datetime.now(dt.timezone.utc), cfg.interval_min)
    dest = raw_path(cfg.data_dir, cfg.camera, ts)
    with tempfile.TemporaryDirectory() as td:
        frames: list[Path] = []
        if cfg.snapshot_url:
            try:
                frames = grab_snapshots(cfg.snapshot_url, cfg.burst, Path(td))
            except Exception as e:  # noqa: BLE001 — the stream is the fallback
                log(f"snapshot failed, using the stream: {e}")
        last: Exception | None = None
        for attempt in range(0 if frames else 3):
            try:
                frames = grab_burst(cfg.stream_url, cfg.burst, Path(td))
                if frames:
                    break
            except Exception as e:  # noqa: BLE001 — retried, then reported
                last = e
                time.sleep(5)
        if not frames:
            raise RuntimeError(f"no frames from stream after 3 attempts: {last}")
        # Wind blurs leaves; keep the sharpest frame of the burst.
        scored = [(sharpness(Image.open(f)), f) for f in frames]
        best_s, best = max(scored)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        shutil.copyfile(best, tmp)
        os.replace(tmp, dest)
    return ts, dest, best_s


# ---------------------------------------------------------------- persistence


def load_plants(c) -> list[Plant]:
    out = []
    for r in c.execute("SELECT * FROM plants WHERE merged_into IS NULL ORDER BY created_ts"):
        pl = Plant(
            id=r["id"],
            anchor=(r["anchor_x"], r["anchor_y"]) if r["anchor_x"] is not None else None,
            size=r["size"],
            last_box=tuple(json.loads(r["last_box"])) if r["last_box"] else None,
            miss_streak=r["miss_streak"],
            displaced_streak=r["displaced_streak"],
            sizes=json.loads(r["sizes"]),
            score=r["score"],
        )
        pl.protos = [dbm.blob_to_vec(x["vec"]) for x in
                     c.execute("SELECT vec FROM protos WHERE plant_id=? AND mode='day' ORDER BY rowid", (pl.id,))]
        out.append(pl)
    return out


def load_candidates(c) -> list[Candidate]:
    return [Candidate(r["id"], tuple(json.loads(r["box"])), dbm.blob_to_vec(r["vec"]), r["hits"],
                      r["first_ts"], r["last_ts"], r["stale"], [tuple(b) for b in json.loads(r["boxes"])],
                      None, json.loads(r["old_sims"]))
            for r in c.execute("SELECT * FROM candidates ORDER BY id")]


def save_plant(c, pl: Plant, ts: str, located: bool) -> None:
    c.execute(
        """UPDATE plants SET anchor_x=?, anchor_y=?, size=?, last_box=?, miss_streak=?,
           displaced_streak=?, sizes=?, score=?, last_located_ts=COALESCE(?, last_located_ts) WHERE id=?""",
        (pl.anchor[0] if pl.anchor else None, pl.anchor[1] if pl.anchor else None, pl.size,
         dbm.j(list(pl.last_box)) if pl.last_box else None, pl.miss_streak, pl.displaced_streak,
         dbm.j(pl.sizes), pl.score, ts if located else None, pl.id))
    for v in pl.new_protos:
        c.execute("INSERT INTO protos(plant_id, mode, ts, vec) VALUES (?,?,?,?)", (pl.id, "day", ts, dbm.vec_to_blob(v)))
    pl.new_protos = []
    # Mirror the in-memory pruning so the table cannot grow without bound.
    rows = [r[0] for r in c.execute("SELECT rowid FROM protos WHERE plant_id=? AND mode='day' ORDER BY rowid", (pl.id,))]
    if len(rows) > Params().max_protos:
        drop = rows[8:len(rows) - (Params().max_protos - 8)]
        c.executemany("DELETE FROM protos WHERE rowid=?", [(r,) for r in drop])


def new_plant_id(c) -> tuple[str, str]:
    n = c.execute("SELECT COUNT(*) FROM plants").fetchone()[0] + 1
    return "p" + secrets.token_hex(3), f"Plant {n}"


# ---------------------------------------------------------------- processing


def days_before(cfg: config_mod.Config, ts_dt: dt.datetime) -> list[Image.Image]:
    """The stored frames from the same time of day (same light), one to three days earlier, newest first."""
    out = []
    for days in (1, 2, 3):
        for minutes in (0, -15, 15, -30, 30):
            p = raw_path(cfg.data_dir, cfg.camera, ts_dt - dt.timedelta(days=days, minutes=minutes))
            if p.exists():
                try:
                    out.append(Image.open(p).convert("RGB"))
                    break
                except Exception:  # noqa: BLE001 — a damaged old frame just means no comparison
                    continue
    return out


def load_pins(c) -> dict[str, list[tuple[str, Box]]]:
    out: dict[str, list[tuple[str, Box]]] = {}
    for r in c.execute("SELECT * FROM pins ORDER BY ts"):
        out.setdefault(r["plant_id"], []).append((r["ts"], tuple(json.loads(r["box"]))))
    return out


@functools.lru_cache(maxsize=16)
def pin_features(path: Path) -> view.Features | None:
    try:
        with Image.open(path) as img:
            return view.features(img)
    except OSError:
        return None


def place(cfg: config_mod.Config, pins: list[tuple[str, Box]], ts: str, now: view.Features) -> Box | None:
    """A pinned plant's box in the frame `now` taken at `ts`: from its newest pin up to then that shows the same
    view (it may have been carried since an older one), else from the first later one."""
    W, H = now.size
    for t, b in [p for p in reversed(pins) if p[0] <= ts] + [p for p in pins if p[0] > ts]:
        ref = pin_features(raw_path(cfg.data_dir, cfg.camera, parse_stamp(t)))
        h, _ = view.line_up(ref, now) if ref else (None, 0)
        if h is not None:
            box = view.move_box(h, b)
            return box if 0 <= (box[0] + box[2]) / 2 < W and 0 <= (box[1] + box[3]) / 2 < H else None
    return None


def look_due(c, cfg: config_mod.Config, ts_dt: dt.datetime, plants: list[Plant], pins: dict) -> bool:
    """Whether the models read this daylight picture. Pinned plants are placed by the background alone, so for them the
    detector only notices what changed: a plant that was carried, or a new one. Once every plant that is shown has a pin,
    one picture in look_min minutes is enough, and every picture while something is being followed."""
    hidden = {r[0] for r in c.execute("SELECT id FROM plants WHERE hidden=1")}
    if not any(pl.id in pins for pl in plants) or any(pl.id not in pins and pl.id not in hidden for pl in plants):
        return True
    meta = {r["k"]: r["v"] for r in c.execute("SELECT k, v FROM meta")}
    if any(json.loads(meta.get(f"moving:{pl.id}", "[null, 0]"))[1] for pl in plants):
        return True  # one has been seen in a new place
    if c.execute("SELECT 1 FROM candidates WHERE stale=0").fetchone():
        return True  # something that may be a new plant was there at the last look
    last = meta.get("last_look")
    return last is None or not dt.timedelta(0) < ts_dt - parse_stamp(last) < dt.timedelta(minutes=cfg.look_min)


def save_crop(cfg: config_mod.Config, pl: Plant, ts_dt: dt.datetime, img: Image.Image) -> tuple[int, int, int, int]:
    win = crop_window(pl, img.size)
    out = crop_path(cfg.data_dir, pl.id, ts_dt)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    img.convert("RGB").crop(win).resize((cfg.crop_px, cfg.crop_px), Image.LANCZOS).save(tmp, "JPEG", quality=92)
    os.replace(tmp, out)
    return win


def process_frame(c, models, cfg: config_mod.Config, ts_dt: dt.datetime, img: Image.Image,
                  sharp: float | None = None) -> dict:
    from .vision import lighting_mode

    ts = stamp(ts_dt)
    img = img.convert("RGB")
    W, H = img.size
    mode = lighting_mode(img, ts_dt, cfg.latlon)
    plants = load_plants(c)
    focus = [pl.last_box for pl in plants if pl.last_box]
    # Night frames are framed at each plant's last daylight position without running the
    # models: identity is only ever decided in daylight, so detection at night buys nothing.
    pins = load_pins(c)
    look = mode == "day" and look_due(c, cfg, ts_dt, plants, pins)
    found = models.detect(img, focus=focus) if look else []
    vecs = models.embed(img, [b for b, _, _ in found])
    dets = [Det(b, s, v, kind) for (b, s, kind), v in zip(found, vecs)]
    plant_dets = [d for d in dets if d.kind == "plant"]
    pinned = [pl for pl in plants if pl.id in pins]
    here: dict[str, Box] = {}  # pinned plants whose place this frame shows
    spot: dict[str, tuple[np.ndarray, float | None]] = {}  # their look now, and its likeness to the days before
    new_pins: dict[str, Box] = {}
    same_view = True
    if mode == "day":
        now = view.features(img)
        here = {pl.id: b for pl in pinned if (b := place(cfg, pins[pl.id], ts, now))}
    if mode == "day" and not look:
        for pl in pinned:
            if pl.id in here:
                hold(pl, here[pl.id])
            else:
                pl.miss_streak += 1
    if look:
        spots = list(here.items())
        spot = {pid: (v, None) for (pid, _), v in zip(spots, models.embed(img, [b for _, b in spots]))}
        olds = days_before(cfg, ts_dt) if plant_dets or here else []
        same_view = not olds
        for old in olds:
            h, _ = view.line_up(now, view.features(old))
            if h is None:
                continue  # another view: nothing in it can be compared
            same_view = True
            boxes = [view.move_box(h, b) for b in [d.box for d in plant_dets] + [b for _, b in spots]]
            ovs = models.embed(old, [_within(b, old.size) for b in boxes])
            for d, ov in zip(plant_dets, ovs):
                d.old_sim = max(float(d.vec @ ov), d.old_sim if d.old_sim is not None else -1.0)
            for (pid, _), ov in zip(spots, ovs[len(plant_dets):]):
                v, s = spot[pid]
                spot[pid] = (v, max(float(v @ ov), s if s is not None else -1.0))
        away = [d for d in dets if not any(overlaps(d.box, b) or part_of(d.box, b, Params()) for b in here.values())]
        for pl in pinned:
            if pl.id not in here:
                pl.miss_streak += 1
                continue
            v, s = spot[pl.id]
            to = arrival(pl, away, s)
            key = f"moving:{pl.id}"
            was = c.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
            box, hits = json.loads(was["v"]) if was else (None, 0)
            hits = (hits + 1 if box and overlaps(to.box, tuple(box)) else 1) if to else 0
            if to and hits >= Params().promote_hits:
                here[pl.id] = new_pins[pl.id] = to.box
                hits = 0
                log(f"{pl.id} was carried to {[round(x) for x in to.box]}")
            c.execute("INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)",
                      (key, dbm.j([list(to.box) if to else None, hits])))
            hold(pl, here[pl.id])
            if (similarity(v, pl.protos) or 1.0) >= Params().sim_confident:  # not a bin standing in front of it
                remember(pl, v, Params())
        if not same_view:
            log("the camera shows another view than on the days before: no new plants from this frame")
        dets_left = away
    else:
        dets_left = dets
    cands = load_candidates(c)

    # Without a look nothing was searched for, so nothing counts as missed: the rest is held, as at night.
    res = step([pl for pl in plants if pl.id not in pins], cands, dets_left, mode if look else "held", (W, H), ts,
               pinned=pinned, found_new=same_view)

    c.execute("BEGIN")
    try:
        for pid, box in new_pins.items():
            c.execute("INSERT OR REPLACE INTO pins(plant_id, ts, box) VALUES (?,?,?)", (pid, ts, dbm.j(list(box))))
        for pl in plants:
            save_plant(c, pl, ts, pl.id in res.matches or pl.id in here)
        if look:
            c.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('last_look', ?)", (ts,))
        c.execute("DELETE FROM candidates")
        for cd in res.candidates:
            c.execute("INSERT INTO candidates(box, vec, hits, first_ts, last_ts, stale, boxes, old_sims) "
                      "VALUES (?,?,?,?,?,?,?,?)",
                      (dbm.j(list(cd.box)), dbm.vec_to_blob(cd.vec), cd.hits, cd.first_ts, cd.last_ts, cd.stale,
                       dbm.j([list(b) for b in cd.boxes[-10:]]), dbm.j(cd.old_sims[-10:])))
        for cd in res.promoted:
            pid, name = new_plant_id(c)
            pl = plant_from_candidate(pid, cd)
            # Scenery is still tracked, so it keeps claiming its own box and is never founded again,
            # but hidden: the app shows it only under "hidden", where one tap brings it back.
            if cd.scenery:
                name = "Was already there " + name.split()[-1]
            c.execute("INSERT INTO plants(id, name, created_ts, hidden) VALUES (?,?,?,?)",
                      (pid, name, ts, int(cd.scenery)))
            save_plant(c, pl, ts, True)
            plants.append(pl)
            res.matches[pid] = None  # type: ignore[assignment]
            log(f"new {'SCENERY (hidden)' if cd.scenery else 'plant'} {pid} ({name}) at "
                f"{[round(v) for v in cd.box]} after {cd.hits} sightings, day-before likeness {cd.old_sims}")

        for pl in plants:
            if pl.anchor is None or pl.size is None:
                continue
            win = save_crop(cfg, pl, ts_dt, img)
            m = res.matches.get(pl.id)
            located = pl.id in res.matches or pl.id in here
            det = dets_left[m.det] if m is not None else None
            c.execute(
                "INSERT OR REPLACE INTO frames(plant_id, ts, located, mode, box, crop, score, sim) VALUES (?,?,?,?,?,?,?,?)",
                (pl.id, ts, int(located), mode, dbm.j(list(det.box)) if det else (dbm.j(list(pl.last_box)) if located and pl.last_box else None),
                 dbm.j(list(win)), det.score if det else None,
                 m.sim if m is not None else spot[pl.id][1] if pl.id in spot else None))
        c.execute(
            "INSERT OR REPLACE INTO captures(ts, camera, mode, sharpness, dets, processed) VALUES (?,?,?,?,?,1)",
            (ts, cfg.camera, mode, sharp,
             dbm.j([[list(d.box), round(d.score, 3), d.kind] for d in dets]) if look else None))
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise
    return {"ts": ts, "mode": mode, "looked": look, "dets": len(dets), "plants": len(plants),
            "located": sum(1 for pl in plants if pl.id in res.matches or pl.id in here)}


def _within(b: Box, wh: tuple[int, int]) -> Box:
    """The box kept inside the frame and at least 8 px a side, so it can always be cut out."""
    x0, y0 = min(max(0.0, b[0]), wh[0] - 8), min(max(0.0, b[1]), wh[1] - 8)
    return (x0, y0, min(max(x0 + 8, b[2]), wh[0]), min(max(y0 + 8, b[3]), wh[1]))


def cmd_capture(cfg: config_mod.Config) -> int:
    from .vision import Models

    ts, path, sharp = capture(cfg)
    log(f"captured {path} sharpness={sharp:.0f}")
    c = dbm.connect(cfg.db_path)
    models = Models(cfg.torch_threads)
    r = process_frame(c, models, cfg, ts, Image.open(path), sharp)
    log(f"processed {r}")
    c.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('last_ok', ?)", (r["ts"],))
    return 0


def cmd_process(cfg: config_mod.Config, reset: bool, since: str | None = None) -> int:
    from .vision import Models, sharpness

    if reset:
        if cfg.db_path.exists():
            for suffix in ("", "-wal", "-shm"):
                Path(str(cfg.db_path) + suffix).unlink(missing_ok=True)
        shutil.rmtree(cfg.data_dir / "plants", ignore_errors=True)
    c = dbm.connect(cfg.db_path)
    done = {r[0] for r in c.execute("SELECT ts FROM captures WHERE processed=1")}
    raws = sorted((cfg.data_dir / "raw" / cfg.camera).rglob("*.jpg"))
    todo = [p for p in raws if p.stem not in done and not p.name.endswith(".part.jpg")
            and (since is None or p.stem >= since)]
    log(f"{len(todo)} raw frames to process ({len(done)} already done)")
    models = Models(cfg.torch_threads)
    t0 = time.time()
    for i, p in enumerate(todo):
        try:
            img = Image.open(p)
            img.load()
        except Exception as e:  # noqa: BLE001
            log(f"skip unreadable {p}: {e}")
            continue
        r = process_frame(c, models, cfg, parse_stamp(p.stem), img, sharpness(img))
        if i % 25 == 0:
            log(f"[{i + 1}/{len(todo)}] {r} {(time.time() - t0) / (i + 1):.1f}s/frame")
    return 0


def cmd_reframe(cfg: config_mod.Config) -> int:
    """Replay each plant's framing from its stored boxes and re-cut the crops whose window changed.
    Identities, names and IDs are untouched; only framing (anchor, size) and crop files change.

    Unlike a live capture, a replay knows what came after, so each stretch between moves of the plant is
    cut at the size that stretch settled on: the timelapse never zooms while the plant stays put."""
    c = dbm.connect(cfg.db_path)
    p = Params()
    pins = load_pins(c)
    for pl in load_plants(c):
        if pl.id in pins:
            continue  # framed by its pins: see recut
        fresh = Plant(id=pl.id)
        rows = c.execute("SELECT ts, located, mode, box, crop, sim FROM frames WHERE plant_id=? ORDER BY ts",
                         (pl.id,)).fetchall()
        states: list[tuple[int, tuple[float, float]] | None] = []  # (stretch, anchor) per row
        settled: dict[int, float] = {}  # the size each stretch settled on: the target its sightings set
        stretch = 0
        for r in rows:
            if r["located"] and r["mode"] == "day" and r["box"]:
                had = fresh.anchor is not None
                update_framing(fresh, tuple(json.loads(r["box"])), r["sim"], p)
                if had and fresh.sizes == [fresh.size]:  # the plant moved: a new stretch begins
                    stretch += 1
                settled[stretch] = target_size(fresh.sizes, p)
            states.append((stretch, fresh.anchor) if fresh.anchor is not None else None)
        changed = missing = 0
        for r, st in zip(rows, states):
            if st is None:
                continue
            fresh.anchor, fresh.size = st[1], settled[st[0]]
            ts_dt = parse_stamp(r["ts"])
            raw = raw_path(cfg.data_dir, cfg.camera, ts_dt)
            if not raw.exists():
                missing += 1
                continue
            with Image.open(raw) as img:
                win = crop_window(fresh, img.size)
                if list(win) == json.loads(r["crop"]):
                    continue
                save_crop(cfg, fresh, ts_dt, img)
            c.execute("UPDATE frames SET crop=? WHERE plant_id=? AND ts=?", (dbm.j(list(win)), pl.id, r["ts"]))
            changed += 1
        if fresh.anchor is not None:
            fresh.size = settled[stretch]  # live capture carries on at the size the history was cut at
            c.execute("UPDATE plants SET anchor_x=?, anchor_y=?, size=?, sizes=? WHERE id=?",
                      (fresh.anchor[0], fresh.anchor[1], fresh.size, dbm.j(fresh.sizes), pl.id))
        log(f"reframe {pl.id}: {changed} of {len(rows)} crops re-cut, {missing} without a raw frame")
    return 0


def cmd_pin(cfg: config_mod.Config, pid: str, ts: str, box: str) -> int:
    b = [float(v) for v in box.split(",")]
    if len(b) != 4 or b[2] <= b[0] or b[3] <= b[1]:
        raise SystemExit("the box is X0,Y0,X1,Y1 in the stored frame's pixels")
    if pin_features(raw_path(cfg.data_dir, cfg.camera, parse_stamp(ts))) is None:
        raise SystemExit(f"no stored frame {ts}")
    c = dbm.connect(cfg.db_path)
    if c.execute("SELECT 1 FROM plants WHERE id=? AND merged_into IS NULL", (pid,)).fetchone() is None:
        raise SystemExit(f"no plant {pid}")
    c.execute("INSERT OR REPLACE INTO pins(plant_id, ts, box) VALUES (?,?,?)", (pid, ts, dbm.j(b)))
    log(f"{pid} is pinned at {b} in {ts}")
    return 0


def _recut_day(job) -> tuple[str, Box | None, list[int] | None]:
    cfg, pid, pins, ts = job
    path = raw_path(cfg.data_dir, cfg.camera, parse_stamp(ts))
    try:
        with Image.open(path) as img:
            box = place(cfg, pins, ts, view.features(img))
            if box is None:
                return ts, None, None
            pl = Plant(id=pid)
            hold(pl, box)
            return ts, box, list(save_crop(cfg, pl, parse_stamp(ts), img))
    except OSError:
        return ts, None, None


def cmd_recut(cfg: config_mod.Config, pid: str, since: str, workers: int = 4) -> int:
    """Re-cut a pinned plant's stored pictures from its pins, for a stretch in which it was tracked wrongly.
    A night picture uses the place of the daylight one before it. Its memory of its looks is rebuilt too."""
    from concurrent.futures import ProcessPoolExecutor

    from .vision import Models

    c = dbm.connect(cfg.db_path)
    pins = load_pins(c).get(pid)
    if not pins:
        raise SystemExit(f"{pid} has no pin yet")
    rows = c.execute("SELECT ts, mode FROM captures WHERE processed=1 AND ts>=? ORDER BY ts", (since,)).fetchall()
    days = [r["ts"] for r in rows if r["mode"] == "day"]
    with ProcessPoolExecutor(workers, initializer=view.one_thread) as ex:
        found = {ts: (box, win) for ts, box, win in ex.map(_recut_day, [(cfg, pid, pins, t) for t in days], chunksize=8)}
    box, lost, new = None, [], []
    pl = Plant(id=pid)
    for r in rows:
        ts = r["ts"]
        b, win = found.get(ts, (None, None))
        if b is not None:
            box = b
        elif box is None:
            continue  # nothing known yet: leave the old picture
        else:
            if r["mode"] == "day":
                lost.append(ts)
            hold(pl, box)
            try:
                with Image.open(raw_path(cfg.data_dir, cfg.camera, parse_stamp(ts))) as img:
                    win = list(save_crop(cfg, pl, parse_stamp(ts), img))
            except OSError:
                continue
        new.append((pid, ts, int(b is not None), r["mode"], dbm.j(list(b)) if b else None, dbm.j(win)))
    if box is None:
        raise SystemExit("no frame shows a pinned view; nothing changed in the database")
    models = Models(cfg.torch_threads)
    seen = [t for t in days if found[t][0] is not None]
    looks = []
    for ts in seen[::40][-30:]:
        with Image.open(raw_path(cfg.data_dir, cfg.camera, parse_stamp(ts))) as img:
            looks += models.embed(img.convert("RGB"), [_within(found[ts][0], img.size)])
    c.execute("BEGIN IMMEDIATE")  # everything slow is done: a live capture may be waiting for the database
    c.executemany("INSERT OR REPLACE INTO frames(plant_id, ts, located, mode, box, crop) VALUES (?,?,?,?,?,?)", new)
    c.execute("DELETE FROM protos WHERE plant_id=? AND ts>=?", (pid, since))
    pl = next(p for p in load_plants(c) if p.id == pid)
    for v in looks:
        remember(pl, v, Params())
    hold(pl, box)
    save_plant(c, pl, seen[-1], True)
    c.execute("COMMIT")
    log(f"recut {pid}: {len(new)} pictures from {since}, {len(lost)} daylight ones whose view didn't line up {lost[:12]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("capture")
    sub.add_parser("reframe")
    pp = sub.add_parser("process")
    pp.add_argument("--reset", action="store_true")
    pp.add_argument("--since", help="only raws at or after this stamp, e.g. 20261011T000000Z (older ones still "
                                    "serve as the day-before comparison for scenery)")
    pin = sub.add_parser("pin")
    pin.add_argument("plant"), pin.add_argument("stamp"), pin.add_argument("box")
    rc = sub.add_parser("recut")
    rc.add_argument("plant"), rc.add_argument("--since", required=True)
    a = ap.parse_args()
    cfg = config_mod.load()
    if a.cmd == "pin":
        return cmd_pin(cfg, a.plant, a.stamp, a.box)
    if a.cmd == "recut":
        return cmd_recut(cfg, a.plant, a.since)
    if a.cmd == "capture":
        return cmd_capture(cfg)
    if a.cmd == "reframe":
        return cmd_reframe(cfg)
    return cmd_process(cfg, a.reset, a.since)


if __name__ == "__main__":
    sys.exit(main())
