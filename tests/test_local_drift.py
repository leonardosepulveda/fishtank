import functools
import itertools

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

from fishtank.correct import local_drift as ld
from fishtank.scripts.decode_psf_script import decode_psf

SHAPE = (40, 384, 384)


def _true_shift(z, y, x):
    """A stretch in z that grows with depth, and a sideways shift that changes over the FOV."""
    u, v = z / SHAPE[0], y / SHAPE[1]
    return np.stack([0.5 + 3 * u**2, -2 + 3 * u + 2 * v, 1.5 * v - x / SHAPE[2]], axis=1)


def _image(p, amp, shape=SHAPE):
    img = np.zeros(shape, np.float32)
    # spread each spot over its neighbours, so its centre is not rounded to a voxel
    for corner in np.ndindex(2, 2, 2):
        q = np.floor(p).astype(int) + corner
        w = np.prod(1 - np.abs(p - q), axis=1)
        ok = ((q >= 0) & (q < shape)).all(axis=1)
        np.add.at(img, tuple(q[ok].T), (amp * w)[ok])
    return (ndi.gaussian_filter(img, (1.2, 2, 2)) * 3000).astype(np.uint16)


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0, SHAPE, (4000, 3))
    d = _true_shift(*p.T)
    ref = _image(p, rng.uniform(1, 3, len(p)))
    some = rng.random(len(p)) < 0.4  # the moving round holds only some of the spots, at other brightness
    amp = rng.uniform(1, 3, some.sum())
    return p, d, ref, _image((p + d)[some], amp), _image(p[some], amp)


def _field(ref, mov):
    shifts = ld.block_shifts(ld.bin_yx(ref), ld.bin_yx(mov), block=(10, 96, 96))
    return shifts, ld.fit_shift_field(shifts, ref.shape)


def test_shift_field_follows_a_known_shift():
    p, d, ref, mov, still = _pair()
    shifts, field = _field(ref, mov)
    assert (shifts.weight > 0).mean() > 0.9
    inside = ((p > 5) & (p < np.array(SHAPE) - 6)).all(axis=1)
    error = np.abs(ld.shift_field(field, *p[inside].T) - d[inside])
    assert np.median(error) < 0.1 and np.quantile(error, 0.95) < 0.4

    warped = ld.apply_shift_field(mov, field)
    assert warped.dtype == mov.dtype and warped.shape == mov.shape
    core = (slice(3, -6), slice(10, -10), slice(10, -10))
    before, after = (np.corrcoef(still[core].ravel(), m[core].ravel())[0, 1] for m in (mov, warped))
    assert before < 0.75 and after > 0.95


def test_shift_field_ignores_wrong_blocks():
    p, d, ref, mov, _ = _pair(1)
    shifts, _ = _field(ref, mov)
    bad = np.random.default_rng(0).random(len(shifts)) < 0.15
    shifts.loc[bad, ["dz", "dy", "dx"]] = [8.0, -15.0, 15.0]
    field = ld.fit_shift_field(shifts, ref.shape)
    inside = ((p > 5) & (p < np.array(SHAPE) - 6)).all(axis=1)
    assert np.quantile(np.abs(ld.shift_field(field, *p[inside].T) - d[inside]), 0.95) < 0.5


def test_no_field_without_matching_blocks():
    rng = np.random.default_rng(0)
    a, b = (_image(rng.uniform(0, SHAPE, (4000, 3)), np.ones(4000)) for _ in range(2))
    shifts, field = _field(a, b)
    assert field is None and (shifts.weight > 0).sum() < 10


def test_zero_field_leaves_the_image():
    ref = _pair(2)[2]
    blocks = pd.DataFrame(np.random.default_rng(0).uniform(0, SHAPE, (50, 3)), columns=list("zyx"))
    field = ld.fit_shift_field(blocks.assign(dz=0.0, dy=0.0, dx=0.0, weight=1.0), ref.shape)
    assert np.array_equal(ld.apply_shift_field(ref, field), ref)


def test_field_stays_within_the_measured_shifts():
    # blocks only in the lower quarter of the stack: a cubic fitted there must not run away above it
    rng = np.random.default_rng(0)
    p = rng.uniform(0, SHAPE, (60, 3)) * [0.25, 1, 1]
    dz = 0.1 * p[:, 0] ** 2 / 10 + rng.normal(0, 0.05, 60)
    blocks = pd.DataFrame(p, columns=list("zyx")).assign(dz=dz, dy=0.0, dx=0.0, weight=1.0)
    top = ld.shift_field(ld.fit_shift_field(blocks, SHAPE), np.full(5, 39.0), np.full(5, 100.0), np.full(5, 100.0))
    assert (top[:, 0] <= dz.max()).all()


def _write_swelling_fov(path, shape=(24, 256, 256)):
    """Four series of 2 bits, the last one from a sample that has swollen; returns the molecules."""
    rng = np.random.default_rng(0)
    grid = np.arange(12, shape[1] - 11, 11)
    mol = pd.DataFrame(itertools.product(grid, grid), columns=["y", "x"]).astype(float)
    mol.insert(0, "z", rng.uniform(2, shape[0] - 6, len(mol)))
    codes = [np.isin(range(6), pair).astype(int) for pair in itertools.combinations(range(6), 2)]
    codebook = pd.DataFrame(codes, index=[f"c{i}" for i in range(15)], columns=[f"r{i}" for i in range(1, 7)])
    mol["code"] = rng.choice(codebook.index, len(mol))
    codebook.to_csv(path / "codebook.csv")
    strategy = {"name": ["intBC"], "method": ["psf_mixture"], "file": [path / "codebook.csv"], "whitelist": [""]}
    pd.DataFrame(strategy).to_csv(path / "strategy.csv", index=False)
    z = 0.5 * np.arange(1, shape[0] + 1)
    pd.DataFrame(itertools.product(z, (488, 560, 650)), columns=["z", "color"]).to_csv(path / "frames.csv")
    bits = {"H0": ("r52", "r53"), "H1": ("r1", "r2"), "H2": ("r3", "r4"), "H3": ("r5", "r6")}
    rows = [(s, path / "frames.csv", *b, "beads") for s, b in bits.items()]
    pd.DataFrame(rows, columns=["series", "frames", "560", "650", "488"]).to_csv(path / "color_usage.csv", index=False)
    beads = np.column_stack([np.full(12, 2.0), rng.uniform(15, shape[1] - 15, (12, 2))])
    for s, pair in bits.items():
        images = [_image(beads, np.full(12, 3.0), shape)]
        for bit in pair:
            on = mol if bit in ("r52", "r53") else mol[mol.code.map(codebook[bit]) == 1]
            p = on[["z", "y", "x"]].values.copy()
            if s == "H3":  # the beads stay, the sample moves more the further it is from them
                u = p[:, :1] / shape[0]
                p += np.hstack([4 * u**2, 5 * u, -3 * u])
            images.append(_image(p, np.full(len(p), 20.0), shape))
        frames = np.stack(images, axis=1).reshape(-1, *shape[1:]) + rng.normal(200, 5, (3 * shape[0], *shape[1:]))
        (path / s).mkdir()
        frames.astype(np.uint16).tofile(path / s / "Conv_zscan_0.dax")
        (path / s / "Conv_zscan_0.xml").write_text(
            "<settings><mosaic><objective>obj</objective><obj>60x,0.1</obj><flip_horizontal>False</flip_horizontal>"
            "<flip_vertical>False</flip_vertical><transpose>False</transpose></mosaic>"
            f"<camera1><x_pixels>{shape[2]}</x_pixels><y_pixels>{shape[1]}</y_pixels></camera1>"
            "<acquisition><stage_position>0,0</stage_position>"
            f"<number_frames>{len(frames)}</number_frames></acquisition>"
            "<focuslock><hardware_z_scan><z_offsets>0</z_offsets></hardware_z_scan></focuslock></settings>"
        )
    return mol


def test_decode_psf_local_drift_finds_molecules_of_a_swollen_sample(tmp_path, monkeypatch):
    mol = _write_swelling_fov(tmp_path)
    monkeypatch.setattr(ld, "block_shifts", functools.partial(ld.block_shifts, block=(8, 64, 64)))
    correct = {}
    for bit in (None, "r53"):
        out = tmp_path / f"out_{bit}"
        decode_psf(
            tmp_path, 0, tmp_path / "strategy.csv", "H0", output=out, decoys=0, tile=128, threads=2, local_drift=bit
        )
        spots = pd.read_csv(out / "spots_0.csv")
        dist, i = cKDTree(spots[["z", "y", "x"]].values).query(mol[["z", "y", "x"]].values)
        correct[bit] = ((dist <= 2) & (spots.intBC.values[i] == mol.code.values)).mean()
    assert correct["r53"] > 0.95 and correct[None] < 0.85
    fitted = pd.read_csv(tmp_path / "out_r53" / "local_drift_0.csv").groupby("bit")[["fit_dz", "fit_dy", "fit_dx"]]
    assert set(fitted.groups) == {"r52", "r1", "r2", "r3", "r4", "r5", "r6"}
    assert fitted.max().loc[["r1", "r2", "r3", "r4"]].abs().values.max() < 0.3
    assert (fitted.max().loc[["r5", "r6"], "fit_dy"] > 2).all()
    assert not (tmp_path / "out_None" / "local_drift_0.csv").exists()
