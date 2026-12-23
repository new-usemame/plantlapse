"""A pinned plant is held at its place by the background, and only leaves it when it was really carried."""
import dataclasses
import datetime as dt
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from plantlapse import db as dbm
from plantlapse import tick, view
from plantlapse.config import Config
from plantlapse.storage import crop_path, parse_stamp, raw_path, stamp

SIZE = (960, 540)
NOON = dt.datetime(2026, 7, 10, 16, tzinfo=dt.timezone.utc)
POT, SHRUB, NEW = (300, 300, 380, 400), (700, 120, 780, 220), (560, 330, 640, 430)


def scene(seed=1):
    """A background with plenty of corners to line up."""
    r = np.random.default_rng(seed)
    img = Image.new("RGB", SIZE, (120, 120, 120))
    d = ImageDraw.Draw(img)
    for _ in range(900):
        x, y, w, h = r.integers(0, SIZE[0]), r.integers(0, SIZE[1]), r.integers(6, 40), r.integers(6, 40)
        d.rectangle((x, y, x + w, y + h), fill=tuple(int(v) for v in r.integers(60, 200, 3)))
    return img


def put(img, box, color):
    """A plant: the colour is what the stand-in model recognises it by."""
    d = ImageDraw.Draw(img)
    d.rectangle(box, fill=color)
    for i in range(8):
        d.line((box[0], box[1] + 12 * i, box[2], box[1] + 6 * i), fill=tuple(int(v * 0.7) for v in color), width=3)
    return img


GREEN, BLUE = (20, 230, 20), (20, 20, 240)


class Models:
    """Finds whatever boxes the test lists; looks are the crop's mean colour, relative to grey."""

    def __init__(self):
        self.boxes, self.looks = [], 0

    def detect(self, img, focus=None):
        self.looks += 1
        return [(b, 0.5, "plant") for b in self.boxes]

    def embed(self, img, boxes):
        out = []
        for b in boxes:
            v = np.asarray(img.crop(tuple(int(round(x)) for x in b)), dtype=np.float32).reshape(-1, 3).mean(0) - 128
            out.append((v / (np.linalg.norm(v) + 1e-6)).astype(np.float32))
        return out


@pytest.fixture
def world(tmp_path):
    cfg = Config(stream_url="x", camera="c", snapshot_url=None, data_dir=tmp_path / "d", state_dir=tmp_path / "s",
                 interval_min=15, api_token=None, burst=1, crop_px=96, torch_threads=1, latlon=(40.0, -90.0), look_min=0)  # 0: every picture is read
    c = dbm.connect(cfg.db_path)

    class World:
        models = Models()
        n = 0

        def store(self, when, img):
            p = raw_path(cfg.data_dir, cfg.camera, when)
            p.parent.mkdir(parents=True, exist_ok=True)
            img.save(p, quality=95)

        def shoot(self, img, *boxes):
            when = NOON + dt.timedelta(minutes=15 * self.n)
            self.n += 1
            self.store(when, img)
            self.models.boxes = list(boxes)
            return tick.process_frame(c, self.models, self.cfg, when, img)

        def anchor(self):
            r = c.execute("SELECT anchor_x, anchor_y FROM plants WHERE id='basil'").fetchone()
            return tuple(r)

    w = World()
    w.cfg, w.c = cfg, c
    before = put(put(scene(), POT, GREEN), SHRUB, GREEN)
    for days in (1, 2, 3):
        for q in range(12):
            w.store(NOON - dt.timedelta(days=days) + dt.timedelta(minutes=15 * q), before)
    c.execute("INSERT INTO plants(id, name, created_ts, anchor_x, anchor_y, size, last_box) VALUES "
              "('basil','Basil','20260701T160000Z',340,350,160,?)", (json.dumps(POT),))
    c.execute("INSERT INTO protos(plant_id, mode, ts, vec) VALUES ('basil','day','20260701T160000Z',?)",
              (dbm.vec_to_blob(w.models.embed(before, [POT])[0]),))
    tick.pin_features.cache_clear()
    tick.cmd_pin(cfg, "basil", stamp(NOON - dt.timedelta(days=1)), ",".join(map(str, POT)))
    return w


def centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def near(a, b, px):
    return abs(a[0] - b[0]) <= px and abs(a[1] - b[1]) <= px


def test_a_nudged_camera_is_followed_and_another_view_is_not():
    a = scene()
    b = a.rotate(1.5, translate=(23, -11), resample=Image.BICUBIC)
    h, n = view.line_up(view.features(a), view.features(b))
    m = np.asarray(view.move_box(h, POT))
    t = np.deg2rad(-1.5)
    x, y = centre(POT)[0] - SIZE[0] / 2, centre(POT)[1] - SIZE[1] / 2
    want = (x * np.cos(t) - y * np.sin(t) + SIZE[0] / 2 + 23, x * np.sin(t) + y * np.cos(t) + SIZE[1] / 2 - 11)
    assert n >= view.MIN_INLIERS and near(centre(m), want, 3)
    assert view.line_up(view.features(a), view.features(scene(2)))[0] is None


def test_a_lookalike_shrub_never_takes_a_plant_that_the_detector_misses(world):
    img = put(put(scene(), POT, GREEN), SHRUB, GREEN)
    for _ in range(6):  # only the shrub is found
        world.shoot(img, SHRUB)
    assert near(world.anchor(), centre(POT), 3)
    r = world.c.execute("SELECT COUNT(*) n, SUM(located) l FROM frames WHERE plant_id='basil'").fetchone()
    assert (r["n"], r["l"]) == (6, 6)


def test_a_bin_in_front_neither_moves_the_plant_nor_enters_its_memory(world):
    img = put(put(scene(), POT, BLUE), SHRUB, GREEN)  # the pot's spot changed, and the shrub looks like the plant
    for _ in range(6):
        world.shoot(img, SHRUB)
    assert near(world.anchor(), centre(POT), 3)
    assert world.c.execute("SELECT COUNT(*) FROM protos WHERE plant_id='basil'").fetchone()[0] == 1


def test_a_plant_carried_across_the_porch_is_followed_after_three_sightings_and_stays_there(world):
    img = put(put(scene(), SHRUB, GREEN), NEW, GREEN)
    world.shoot(img, NEW, SHRUB)
    world.shoot(img, NEW, SHRUB)
    assert near(world.anchor(), centre(POT), 3)
    world.shoot(img, NEW, SHRUB)
    assert near(world.anchor(), centre(NEW), 3)
    world.shoot(img, SHRUB)  # not even detected: held by its new pin, not the older one in the same view
    assert near(world.anchor(), centre(NEW), 3)
    assert world.c.execute("SELECT COUNT(*) FROM plants").fetchone()[0] == 1


def test_a_reaimed_camera_founds_no_plants_and_says_the_known_one_is_not_seen(world):
    img = put(scene(2), NEW, BLUE)
    for _ in range(5):
        world.shoot(img, NEW)
    assert [r[0] for r in world.c.execute("SELECT id FROM plants")] == ["basil"]
    assert world.c.execute("SELECT miss_streak FROM plants").fetchone()[0] == 5


def test_a_new_plant_still_gets_its_own_identity(world):
    img = put(put(put(scene(), POT, GREEN), SHRUB, GREEN), NEW, BLUE)
    for _ in range(3):
        world.shoot(img, POT, NEW)
    rows = world.c.execute("SELECT name, hidden FROM plants WHERE id!='basil'").fetchall()
    assert [tuple(r) for r in rows] == [("Plant 2", 0)]


def test_night_keeps_the_last_daylight_place(world):
    img = put(scene(), POT, GREEN).rotate(0, translate=(15, 0))
    world.shoot(img)
    day = world.anchor()
    assert near(day, (centre(POT)[0] + 15, centre(POT)[1]), 3)
    r = tick.process_frame(world.c, world.models, world.cfg, NOON + dt.timedelta(hours=13), Image.new("RGB", SIZE))
    assert r["mode"] != "day" and world.anchor() == day


def test_recut_repairs_a_stretch_that_followed_the_wrong_thing(world, monkeypatch):
    img = put(put(scene(), POT, GREEN), SHRUB, GREEN)
    for _ in range(3):
        world.shoot(img)
    ts = [r[0] for r in world.c.execute("SELECT ts FROM captures ORDER BY ts")]
    wrong = json.dumps([660, 90, 820, 250])
    world.c.execute("UPDATE frames SET crop=?, box=?", (wrong, json.dumps(SHRUB)))
    world.c.execute("INSERT INTO protos(plant_id, mode, ts, vec) VALUES ('basil','day',?,?)",
                    (ts[1], dbm.vec_to_blob(np.float32([0, 0, 1]))))
    from plantlapse import vision
    monkeypatch.setattr(vision, "Models", lambda threads: world.models)
    tick.cmd_recut(world.cfg, "basil", ts[1])
    rows = {r["ts"]: r for r in world.c.execute("SELECT * FROM frames WHERE plant_id='basil'")}
    assert rows[ts[0]]["crop"] == wrong  # before --since: untouched
    for t in ts[1:]:
        assert near(centre(json.loads(rows[t]["crop"])), centre(POT), 3) and rows[t]["located"] == 1
        got = np.asarray(Image.open(crop_path(world.cfg.data_dir, "basil", parse_stamp(t))))[48, 48]
        assert got[1] > 150 > got[2]
    blues = [v for (v,) in world.c.execute("SELECT vec FROM protos") if dbm.blob_to_vec(v)[2] > 0.9]
    assert blues == []


@pytest.fixture
def hourly(world):
    world.cfg = dataclasses.replace(world.cfg, look_min=60)
    return world


def looked(w):
    return [r["dets"] is not None for r in w.c.execute("SELECT dets FROM captures ORDER BY ts")]


def test_with_every_plant_pinned_the_models_read_one_picture_an_hour_and_every_picture_is_still_framed(hourly):
    img = put(put(scene(), POT, GREEN), SHRUB, GREEN)
    nudged = img.rotate(0, translate=(15, 0))
    for i in range(8):
        hourly.shoot(nudged if i >= 6 else img, SHRUB)
        x = centre(POT)[0] + (15 if i >= 6 else 0)  # the camera is nudged between two looks
        assert near(hourly.anchor(), (x, centre(POT)[1]), 3)
    assert looked(hourly) == [True, False, False, False] * 2 and hourly.models.looks == 2
    rows = hourly.c.execute("SELECT ts, located, mode FROM frames WHERE plant_id='basil'").fetchall()
    assert [(r["located"], r["mode"]) for r in rows] == [(1, "day")] * 8
    assert all(crop_path(hourly.cfg.data_dir, "basil", parse_stamp(r["ts"])).exists() for r in rows)


def test_a_carried_plant_is_followed_picture_by_picture_once_a_look_finds_it(hourly):
    hourly.shoot(put(put(scene(), POT, GREEN), SHRUB, GREEN), POT, SHRUB)
    img = put(put(scene(), SHRUB, GREEN), NEW, GREEN)
    for _ in range(6):
        hourly.shoot(img, NEW, SHRUB)
    assert looked(hourly) == [True, False, False, False, True, True, True]
    assert near(hourly.anchor(), centre(NEW), 3)
    hourly.shoot(img, NEW, SHRUB)  # it has arrived: back to one look an hour
    assert looked(hourly)[-1] is False and near(hourly.anchor(), centre(NEW), 3)


def test_a_new_plant_is_followed_until_it_is_one_and_then_read_in_every_picture_until_it_is_pinned(hourly):
    hourly.shoot(put(put(scene(), POT, GREEN), SHRUB, GREEN), POT)
    img = put(put(put(scene(), POT, GREEN), SHRUB, GREEN), NEW, BLUE)
    for _ in range(8):
        hourly.shoot(img, POT, NEW)
    assert looked(hourly) == [True, False, False, False, True, True, True, True, True]
    new = hourly.c.execute("SELECT id, hidden, created_ts FROM plants WHERE id!='basil'").fetchone()
    assert (new["hidden"], new["created_ts"]) == (0, stamp(NOON + dt.timedelta(minutes=90)))
    tick.cmd_pin(hourly.cfg, new["id"], stamp(NOON + dt.timedelta(minutes=120)), ",".join(map(str, NEW)))
    hourly.shoot(img, POT, NEW)
    assert looked(hourly)[-1] is False


def test_a_hidden_bit_of_garden_costs_no_looks_and_is_not_missed_between_them(hourly):
    hourly.c.execute("INSERT INTO plants(id, name, created_ts, hidden, anchor_x, anchor_y, size, last_box, miss_streak) "
                     "VALUES ('shrub','Was already there 2','20260701T160000Z',1,740,170,160,?,0)", (json.dumps(SHRUB),))
    img = put(put(scene(), POT, GREEN), SHRUB, GREEN)
    for _ in range(4):
        hourly.shoot(img)  # the one look doesn't find it
    assert looked(hourly) == [True, False, False, False]
    assert hourly.c.execute("SELECT miss_streak FROM plants WHERE id='shrub'").fetchone()[0] == 1


def test_between_looks_a_reaimed_camera_still_counts_as_not_seeing_the_plant(hourly):
    for _ in range(4):
        hourly.shoot(put(scene(2), NEW, BLUE), NEW)
    assert looked(hourly) == [True, False, False, False]
    assert hourly.c.execute("SELECT miss_streak FROM plants").fetchone()[0] == 4


def test_a_picture_from_before_the_last_look_is_read(hourly):
    img = put(put(scene(), POT, GREEN), SHRUB, GREEN)
    hourly.n = 8
    hourly.shoot(img, POT)
    hourly.n = 7
    hourly.shoot(img, POT)
    assert looked(hourly) == [True, True]


def test_the_models_load_only_when_a_picture_is_read():
    from plantlapse.vision import Models as Real
    m = Real(2)
    assert m.torch is None and m.embed(None, []) == [] and m.torch is None
