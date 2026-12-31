import argparse
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import skimage as ski
from scipy.spatial import cKDTree

import fishtank as ft
from fishtank.decode import psf_mixture as pm

from ._utils import parse_bool, parse_int_or_str, parse_list, parse_path
from .detect_spots_script import FOVLoggerAdapter, _remove_hot_pixels


def _parse_floats(value):
    return tuple(float(v) for v in str(value).split(","))


def get_parser():
    """Get parser for decode_psf script"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("-i", "--input", type=parse_path, required=True, help="Image file directory")
    parser.add_argument("-f", "--fov", type=int, required=True, help="Field of view to process")
    parser.add_argument("-s", "--strategy", type=parse_path, required=True, help="Decoding strategy file")
    parser.add_argument("--ref_series", type=parse_int_or_str, required=True, help="Reference series for registration")
    parser.add_argument("-o", "--output", type=parse_path, default="spots", help="Output directory")
    parser.add_argument("--reg_bit", type=str, default="beads", help="Bit used for series registration")
    parser.add_argument(
        "--file_pattern", type=str, default="{series}/Conv_zscan_{fov}.dax", help="Naming pattern for image files"
    )
    parser.add_argument("--color_usage", type=str, default="{input}/color_usage.csv", help="Path to color usage file")
    parser.add_argument(
        "--quant_bits",
        type=parse_list,
        default=None,
        help="Extra bits to quantify at each molecule (default: all bits not excluded)",
    )
    parser.add_argument("--exclude_bits", type=parse_list, default=["DAPI", "empty"], help="Bits never quantified")
    parser.add_argument(
        "--decoys",
        type=int,
        default=64,
        help="Add this many random off-whitelist codewords to estimate false decodes (fewer if fewer are available)",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="Calibration directory from fishtank calibrate-psf (kernel, illumination, ON/OFF levels)",
    )
    parser.add_argument(
        "--illumination",
        type=str,
        default=None,
        help="Directory of per-color gain maps illumination_{color}.npy (image frame); "
        "each image is divided by its map",
    )
    parser.add_argument("--bg_sigma", type=float, default=10, help="Background (unsharp mask) sigma in pixels")
    parser.add_argument(
        "--filter_sigma", type=_parse_floats, default=(0.7, 1.5, 1.5), help="Matched filter sigma z,y,x in pixels"
    )
    parser.add_argument(
        "--kernel_sigma",
        type=_parse_floats,
        default=None,
        help="Response kernel sigma z,y,x in pixels (default: from --calibration, else 1.5,2.7,2.7)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="psf",
        choices=["psf", "pixel"],
        help="Molecule finding: psf (greedy PSF mixture) or pixel (pixel decoding + connected components)",
    )
    parser.add_argument("--pixel_min_magnitude", type=float, default=0.5, help="Pixel method: minimum voxel norm")
    parser.add_argument("--passes", type=int, default=2, help="Number of detect-and-subtract passes")
    parser.add_argument("--cand_threshold", type=float, default=1.0, help="Minimum summed normalized response")
    parser.add_argument(
        "--cand_snr",
        type=float,
        default=5.0,
        help="Candidates must also exceed the background of the summed response by this many noise units",
    )
    parser.add_argument(
        "--merge_radius",
        type=_parse_floats,
        default=(2, 1, 1),
        help="Merge same-codeword molecules within z,y,x pixels (0 disables)",
    )
    parser.add_argument("--fit_max_dist", type=float, default=1.0, help="Maximum distance to accept and subtract")
    parser.add_argument("--min_amplitude", type=float, default=0.1, help="Minimum normalized amplitude to accept")
    parser.add_argument("--max_dist", type=float, default=0.7, help="Maximum final distance written to output")
    parser.add_argument(
        "--model_off",
        type=parse_bool,
        default=True,
        help="Estimate per-bit OFF levels (signal every molecule leaks into bits it does not have)",
    )
    parser.add_argument("--level_iters", type=int, default=3, help="ON/OFF level refinement iterations")
    parser.add_argument(
        "--z_levels",
        type=int,
        default=0,
        help="Let each bit's ON level change with depth: number of knots of its curve over z (0: one level per bit; "
        "default: as the --calibration)",
    )
    parser.add_argument(
        "--z_top",
        type=str,
        default=None,
        help="With --z_levels: map of the z-slice at which the sample ends ('{fov}' in the path is filled in; .npy, "
        "any grid that covers the image). The curves then follow depth below it instead of z",
    )
    parser.add_argument(
        "--common_bits",
        type=parse_list,
        default=None,
        help="Bits every molecule carries (e.g. r52,r53): ON/OFF levels are set only from molecules with this signal",
    )
    parser.add_argument(
        "--min_common", type=float, default=0.1, help="Minimum common-bit signal relative to the barcode amplitude"
    )
    parser.add_argument(
        "--min_level_molecules", type=int, default=200, help="Molecules needed to set levels (adds tiles until reached)"
    )
    parser.add_argument("--tile", type=int, default=576, help="Tile size in pixels")
    parser.add_argument("--threads", type=int, default=4, help="Threads")
    parser.add_argument("--z_drift", type=parse_bool, default=True, help="Do drift correction in z")
    parser.add_argument("--max_z_drift", type=int, default=5, help="Maximum z drift in slices")
    parser.add_argument("--scale_factor", type=float, default=None, help="Microns per pixel (default from metadata)")
    parser.set_defaults(func=decode_psf)
    return parser


def _register(ref, mov, z_drift, max_z_drift, crop=1024):
    """Integer (z, y, x) shift that aligns ``mov`` to ``ref`` (both (Z, Y, X) bead stacks)."""
    ref2, mov2 = _remove_hot_pixels(ref.max(axis=0)), _remove_hot_pixels(mov.max(axis=0))
    dy, dx = ski.registration.phase_cross_correlation(ref2, mov2, normalization=None)[0].astype(int)
    dz = 0
    if z_drift:
        Y, X = ref.shape[1:]
        y0, x0 = max((Y - crop) // 2, 0), max((X - crop) // 2, 0)
        r = ref[:, y0 : y0 + crop, x0 : x0 + crop].astype(np.float32)
        m = np.roll(mov, (dy, dx), axis=(1, 2))[:, y0 : y0 + crop, x0 : x0 + crop].astype(np.float32)
        r, m = r - r.mean(axis=(1, 2), keepdims=True), m - m.mean(axis=(1, 2), keepdims=True)
        best, dz = -np.inf, 0
        for s in range(-max_z_drift, max_z_drift + 1):
            a = r[max(s, 0) : r.shape[0] + min(s, 0)]
            b = m[max(-s, 0) : m.shape[0] + min(-s, 0)]
            c = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
            if c > best:
                best, dz = c, s
    return np.array([dz, dy, dx])


def _shift(img, drift):
    """Shift a (..., Z, Y, X) image by an integer (z, y, x) drift, filling with zeros."""
    out = np.zeros_like(img)
    src, dst = [], []
    for d, n in zip(drift, img.shape[-3:], strict=True):
        d = int(d)
        src.append(slice(max(-d, 0), n - max(d, 0)))
        dst.append(slice(max(d, 0), n - max(-d, 0)))
    out[(..., *dst)] = img[(..., *src)]
    return out


DEFAULT_KERNEL = (1.5, 2.7, 2.7)


def _resolve_kernel(kernel_sigma, calib):
    """Kernel sigma (z, y, x): the one given, else the calibration's, else the default."""
    if kernel_sigma is None:
        kernel_sigma = calib.get("kernel_sigma") if calib is not None else None
    if kernel_sigma is None or not np.all(np.isfinite(np.asarray(kernel_sigma, float))):
        kernel_sigma = DEFAULT_KERNEL
    return tuple(float(s) for s in kernel_sigma)


def _tile_jobs(shape, tile):
    """Top-left corners of the tiles covering a (Y, X) image, nearest the image centre first."""
    Y, X = shape
    jobs = [(y, x) for y in range(0, Y, tile) for x in range(0, X, tile)]
    return sorted(jobs, key=lambda j: (j[0] + tile / 2 - Y / 2) ** 2 + (j[1] + tile / 2 - X / 2) ** 2)


def _load_strategy(strategy, decoys, seed=0):
    strategies = pd.read_csv(strategy, keep_default_na=False)
    codebook, name, lr = None, None, {}
    for _, row in strategies.iterrows():
        file = pd.read_csv(row["file"], index_col=0, keep_default_na=False)
        if row["method"] in ("expectation_maximization", "psf_mixture"):
            if codebook is not None:
                raise ValueError("decode-psf supports a single codebook")
            name, codebook = row["name"], file.astype(float)
            whitelist = row.get("whitelist", "")
            n_full = len(codebook)
            target = codebook.index.values
            if whitelist not in (None, "", " "):
                target = pd.read_csv(whitelist, sep="\t", header=None)[0].values
            rest = np.setdiff1d(codebook.index.values, target)
            n_decoys = min(decoys, len(rest))
            if n_decoys < decoys:
                logging.getLogger("decode_psf").warning(
                    f"Only {len(rest)} off-whitelist codewords are available as decoys (asked for {decoys})"
                )
            decoy = list(np.random.default_rng(seed).choice(rest, n_decoys, replace=False)) if n_decoys else []
            codebook = codebook.loc[list(target) + decoy]
            codebook.attrs["decoys"], codebook.attrs["n_full"] = set(decoy), n_full
        elif row["method"] == "logistic_regression":
            lr[row["name"]] = file
    if codebook is None:
        raise ValueError("The strategy needs one codebook (method expectation_maximization or psf_mixture)")
    return name, codebook, lr


def decode_psf(
    input: str | Path,
    fov: int,
    strategy: str | Path,
    ref_series: str | int,
    output: str | Path = "spots",
    reg_bit: str = "beads",
    file_pattern: str = "{series}/Conv_zscan_{fov}.dax",
    color_usage: str = "{input}/color_usage.csv",
    quant_bits: list[str] | None = None,
    exclude_bits: list[str] = ["DAPI", "empty"],  # noqa: B006
    decoys: int = 64,
    calibration: str | Path | None = None,
    illumination: str | Path | None = None,
    bg_sigma: float = 10,
    filter_sigma: tuple = (0.7, 1.5, 1.5),
    kernel_sigma: tuple | None = None,
    method: str = "psf",
    pixel_min_magnitude: float = 0.5,
    passes: int = 2,
    cand_threshold: float = 1.0,
    cand_snr: float = 5.0,
    merge_radius: tuple = (2, 1, 1),
    fit_max_dist: float = 1.0,
    min_amplitude: float = 0.1,
    max_dist: float = 0.7,
    model_off: bool = True,
    level_iters: int = 3,
    z_levels: int = 0,
    z_top: str | None = None,
    min_level_molecules: int = 200,
    common_bits: list[str] | None = None,
    min_common: float = 0.1,
    tile: int = 576,
    threads: int = 4,
    z_drift: bool = True,
    max_z_drift: int = 5,
    scale_factor: float | None = None,
    **kwargs,
):
    """Detect and decode barcoded molecules by fitting a mixture of point spread functions.

    fishtank decode-psf -i input -f 1 -s strategy.csv --ref_series H0R1 -o spots

    Reads every series once, registers it to ``ref_series`` with the ``reg_bit`` channel, fits molecules to the
    codebook bits with :mod:`fishtank.decode.psf_mixture`, quantifies every other bit at each molecule with joint
    (unmixed) amplitudes, and decodes logistic-regression sites from the strategy file.

    Parameters
    ----------
    input
        Image file directory.
    fov
        Field of view to process.
    strategy
        Decoding strategy CSV (name, method, file, whitelist). One row must hold the barcode codebook
        (method ``expectation_maximization`` or ``psf_mixture``); ``logistic_regression`` rows are decoded too.
    ref_series
        Reference series for registration.
    output
        Output directory. Writes ``spots_{fov}.csv`` and ``channels_{fov}.csv``.
    reg_bit
        Bit used for series registration.
    file_pattern
        Naming pattern for image files.
    color_usage
        Path to color usage file.
    quant_bits
        Extra bits to quantify at each molecule. Default: every bit that is not excluded or used for registration.
    exclude_bits
        Bits never quantified.
    decoys
        Number of random off-whitelist codewords to decode alongside the whitelist (capped at the number available).
        Decoy calls are written with ``decoy`` = True so the false-decode rate can be estimated: false target calls ~
        decoy calls x targets / decoys (``fishtank score-spots`` turns this into q-values). Decoys also keep debris
        out of the ON/OFF level estimates (see :func:`fishtank.decode.psf_mixture.decoy_weights`). The target and decoy
        codewords are written to ``codewords.csv`` in the output directory.
    calibration
        Directory written by ``fishtank calibrate-psf`` from a first decode-psf pass over a few FOVs. Supplies the
        response kernel, the illumination maps and per-bit ON/OFF levels pooled over those FOVs; each FOV then fits
        only its overall brightness and small per-bit deviations. ``kernel_sigma`` and ``illumination`` given
        explicitly take precedence.
    illumination
        Directory with one gain map per color, ``illumination_{color}.npy``, a (Y, X) array in the image frame (as
        returned by :func:`fishtank.io.read_fov`). Each raw image is divided by the map of its color before filtering,
        which corrects uneven illumination (molecules at the image edges can be half as bright as at the centre).
    bg_sigma
        Background (unsharp mask) sigma in pixels.
    filter_sigma
        Matched filter sigma (z, y, x) in pixels.
    kernel_sigma
        Response kernel sigma (z, y, x) in pixels: the width of one molecule after matched filtering. Default: from
        ``calibration``, else (1.5, 2.7, 2.7). The kernel measured on isolated molecules is written to
        ``info_{fov}.json`` (``calibrate-psf`` pools it).
    method
        How molecules are found: ``psf`` fits a mixture of point spread functions by greedy peel-off; ``pixel``
        decodes each voxel and groups connected voxels with the same codeword. Both share registration, filtering,
        unmixing and output.
    pixel_min_magnitude
        Pixel method only: minimum normalized response norm for a voxel to be decoded.
    passes
        Number of detect-and-subtract passes.
    cand_threshold
        Minimum summed normalized response for a candidate.
    cand_snr
        Candidates must also exceed the background level of the summed normalized response by this many noise
        units (robust spread of the background, measured per FOV), so noisy FOVs do not flood the fit with
        candidates. 0 disables.
    merge_radius
        Same-codeword molecules closer than this (z, y, x, pixels) are merged into the brightest one. They are almost
        always one molecule fitted twice (the tail of a molecule left after peel-off). 0 disables.
    fit_max_dist
        Maximum distance for a molecule to be accepted and subtracted during fitting.
    min_amplitude
        Minimum normalized amplitude (1 = a typical molecule) to accept a molecule.
    max_dist
        Maximum final distance (after unmixing) for a molecule to be written.
    model_off
        Estimate a per-bit OFF level: the response every molecule gives in bits it does not have, relative to its ON
        level (e.g. readout signal that accumulates on every amplicon over the rounds). Codewords are
        then matched as templates with 1 in ON bits and the OFF level elsewhere.
    level_iters
        Number of ON/OFF level refinement iterations on the central tiles.
    z_levels
        Number of knots of a level curve over z, for stacks in which the bits do not dim alike with depth (thick
        tissue: in one 55 um sample some rounds brightened 3-fold with depth while the others dimmed 4-fold). 0 keeps
        one ON level per bit for the whole stack. With 2 or more, each bit's ON level is ``on_level`` times a curve
        interpolated (in log) between that many knots, evenly spaced from the first to the last z-slice. The curve is
        fitted in the level iterations from the confident molecules near each knot: the amplitude of all of them, and
        each bit's response in the molecules that have it ON (:func:`fishtank.decode.psf_mixture.fit_z_levels`).
        Knots with few molecules stay close to the starting curve, which is flat, or the pooled curve of the
        ``calibration`` when that was made from runs with ``z_levels``. Curves are kept within 5-fold of their mean,
        and the candidate threshold is then set per z-slice, as dividing by a low level also raises the noise.
        ``on_level`` is the bit's mean level over z, and the knot values are written to ``info_{fov}.json``. A
        calibration with curves turns this on with its number of knots.
    z_top
        Optional, with ``z_levels``. Path of a 2-D ``.npy`` map of the z-slice (of the reference series) at which the
        sample ends, on any regular grid that covers the image; ``{fov}`` in the path is filled in. Probes enter a thick
        sample from its top, and the top can change by tens of um within a FOV and between FOVs. With the map, each
        pixel's curve is shifted along z so that its last knot lies at the local top: the curves then follow depth
        below the top. The knots keep their spacing, and slices above the top take the level of the top. The position on
        the curve is written as ``level_z``. A calibration must come from runs with a map to be used with one.
    common_bits
        Optional. Bits that every real molecule carries (e.g. the common readouts r52, r53). When given, ON/OFF levels
        are estimated only from target-codeword molecules whose common-bit signal (the minimum over ``common_bits``,
        each normalized by its median at bright molecules) is at least ``min_common`` of their barcode amplitude, so
        debris that happens to match a codeword cannot drag the levels. The ratio is written as column ``common``.
    min_common
        Minimum common-bit signal relative to the barcode amplitude for level estimation.
    min_level_molecules
        Bright molecules needed to bootstrap the ON levels. Tiles are added, most central first, until this many are
        found (sparse samples).
    tile
        Tile size in pixels. Tiles are processed in parallel.
    threads
        Number of threads.
    z_drift
        Correct drift in z.
    max_z_drift
        Maximum z drift in slices.
    scale_factor
        Microns per pixel. Default from image metadata.
    """
    logger = FOVLoggerAdapter(logging.getLogger("decode_psf"), {"fov": fov})
    if pm._HAS_TORCH and threads > 1:
        pm.torch.set_num_threads(1)  # parallelism comes from the series / tile threads
    logger.info(f"fishtank version: {ft.__version__}")
    t0 = time.time()
    if "{input}" in color_usage:
        color_usage = color_usage.format(input=input)
    channels = ft.io.read_color_usage(color_usage)
    name, codebook, lr_weights = _load_strategy(strategy, decoys)
    code_bits = list(codebook.columns)
    calib = load_calibration(calibration) if calibration is not None else None
    calib_z = calib.get("z_levels") if calib is not None else None
    if calib_z and z_levels not in (0, calib_z["knots"]):
        raise ValueError(f"--z_levels {z_levels} but the calibration has curves of {calib_z['knots']} knots")
    z_levels = calib_z["knots"] if calib_z else z_levels
    if z_levels == 1 or z_levels < 0:
        raise ValueError("--z_levels needs 0 (off) or at least 2 knots")
    if z_top is not None and not z_levels:
        raise ValueError("--z_top needs --z_levels")
    if calib_z and bool(calib_z.get("top")) != (z_top is not None):
        raise ValueError("Use --z_top either both in the calibration runs and with their calibration, or in neither")
    kernel_sigma = _resolve_kernel(kernel_sigma, calib)
    if illumination is None and calib is not None and calib.get("illumination"):
        illumination = calib["dir"]
    if calib is not None:
        missing = [b for b in code_bits if b not in calib["bits"]]
        if missing:
            raise ValueError(f"Bits {missing} are not in the calibration {calibration}")
        logger.info(f"Calibration from {calibration}: kernel {kernel_sigma}")
        if not calib.get("kernel_sigma"):
            logger.warning(f"The calibration has no kernel: using {kernel_sigma}")
    lr_bits = sorted({b for w in lr_weights.values() for b in w.columns if b != "bias"})
    if quant_bits is None:
        quant_bits = [b for b in channels.bit if b not in exclude_bits and b != reg_bit and b not in code_bits]
    common_bits = list(common_bits or [])
    quant_bits = [b for b in dict.fromkeys(list(quant_bits) + lr_bits + common_bits) if b not in code_bits]
    missing = [b for b in code_bits + quant_bits if b not in set(channels.bit)]
    if missing:
        raise ValueError(f"Bits {missing} are not in the color usage file")
    all_bits = code_bits + quant_bits
    use = channels[channels.bit.isin(all_bits)]
    series_order = [ref_series] + [s for s in dict.fromkeys(use.series) if s != ref_series]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_codewords(codebook, output / "codewords.csv")

    def read(series):
        sc = channels[(channels.series == series) & (channels.bit.isin(all_bits) | (channels.bit == reg_bit))]
        img, attrs = ft.io.read_fov(input, fov, channels=sc, file_pattern=file_pattern)
        if img.ndim == 3:
            img = img[np.newaxis]
        return sc.bit.tolist(), img, attrs

    gains = {}
    if illumination is not None:
        for color in use.color.unique():
            f = Path(illumination) / f"illumination_{int(color)}.npy"
            if not f.exists():
                logger.warning(f"No illumination map for color {int(color)} in {illumination}")
                continue
            g = np.load(f).astype(np.float32)
            gains[color] = np.maximum(g / g.max(), 0.05)
        logger.info(f"Illumination correction for colors {sorted(int(c) for c in gains)} from {illumination}")
    bit_color = dict(zip(channels.bit, channels.color, strict=False))

    ref = {}
    ref_ready = threading.Event()

    def process(series, bits, img):
        if series == ref_series:
            drift = np.zeros(3, int)
        else:
            drift = _register(ref["beads"], img[bits.index(reg_bit)], z_drift, max_z_drift)
        for b, im in zip(bits, img, strict=True):
            if b not in code_bits and b not in quant_bits:
                continue
            if bit_color[b] in gains:
                if gains[bit_color[b]].shape != im.shape[-2:]:
                    raise ValueError(f"Illumination map {gains[bit_color[b]].shape} does not match {im.shape[-2:]}")
                im = im.astype(np.float32) / gains[bit_color[b]]
            hp = np.minimum(pm.highpass(_shift(im, drift), bg_sigma), 65535).astype(np.uint16)
            if b in code_bits:
                ref["code_img"][code_bits.index(b)] = hp
            else:
                hp_quant[b] = hp
        logger.info(f"Series {series} drift (z, y, x): {drift.tolist()} [{time.time() - t0:.0f}s]")
        return series, drift

    def load(series):
        try:
            bits, img, attrs = read(series)
            if series == ref_series:
                ref["beads"], ref["attrs"] = img[bits.index(reg_bit)], attrs
                ref["code_img"] = np.zeros((len(code_bits), *ref["beads"].shape), np.uint16)
        finally:
            if series == ref_series:
                ref_ready.set()
        ref_ready.wait()
        if "beads" not in ref:
            raise RuntimeError(f"Reference series {ref_series} could not be read")
        return process(series, bits, img)

    # Read and register every series once; reads overlap with the reference read
    logger.info(f"Reading {len(series_order)} series")
    hp_quant = {}
    with ThreadPoolExecutor(threads) as ex:
        drifts = dict(ex.map(load, series_order))
    code_img, ref_attrs = ref["code_img"], ref["attrs"]
    info = {
        "fov": fov,
        "image_shape": list(code_img.shape[1:]),
        "kernel_sigma": list(kernel_sigma),
        "illumination": str(illumination) if gains else None,
        "calibration": str(calibration) if calib is not None else None,
    }
    # Per-bit ON levels from the central tiles
    by_center = _tile_jobs(code_img.shape[-2:], tile)
    jobs = sorted(by_center)
    pad = int(np.ceil(3 * max(kernel_sigma[1:]))) + 8
    center = by_center[:4]
    cb = codebook.values
    filt_cache = {}
    # Level curves over z: each bit's ON level is on[bit] x curve[bit, z]. All ones (no effect) without --z_levels.
    n_planes = code_img.shape[1]
    if z_levels and n_planes < 2:
        raise ValueError("--z_levels needs a stack of at least 2 z-slices")
    z_prior = np.ones((len(code_bits), max(z_levels, 2)))
    if calib_z:
        z_prior = np.array([calib_z["on"][b] for b in code_bits], float)
    zlev = {"knots": z_prior.copy(), "curve": pm.z_level_curves(z_prior, n_planes).astype(np.float32)}
    zlev["trust"] = np.zeros_like(z_prior)
    # Slice of the curve that applies at a voxel: its z, or with a map of the top, z shifted to put the top last
    z_shift = None if z_top is None else pm.z_level_shift(np.load(z_top.format(fov=fov)), code_img.shape[-2:], n_planes)

    def level_z(mol):
        z = mol.z.values
        return z if z_shift is None else np.clip(z + z_shift[mol.y.values, mol.x.values], 0, n_planes - 1)

    def update_z_levels(mol, u, k, amp, w):
        """Refit the level curves; returns each bit's change of mean level, which belongs in its ON level."""
        change, trust = pm.fit_z_levels(u, amp, cb[k] > 0, w, level_z(mol), n_planes, z_levels)
        # the measured curve, pulled towards the starting curve where few molecules support it
        knots = z_prior * (zlev["knots"] * change / z_prior) ** trust
        mean = np.exp(np.log(pm.z_level_curves(knots, n_planes)).mean(axis=1))
        zlev["knots"] = np.clip(knots / mean[:, None], 1 / 5, 5)
        zlev["curve"] = pm.z_level_curves(zlev["knots"], n_planes).astype(np.float32)
        zlev["trust"] = trust
        return mean.astype(np.float32)

    def filtered(yx):
        if yx in filt_cache:
            return filt_cache[yx].copy()
        y0, x0 = yx
        ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
        sub = code_img[:, :, ya : y0 + tile + pad, xa : x0 + tile + pad]
        R = np.empty(sub.shape, np.float32)
        for i in range(0, len(sub), 3):
            R[i : i + 3] = pm.matched_filter(sub[i : i + 3].astype(np.float32), filter_sigma)
        if yx in center:
            filt_cache[yx] = R.copy()
        return R

    def fit(yx, on, off=None, **params):
        y0, x0 = yx
        ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
        R = filtered(yx)
        if z_shift is None:
            R /= (on[:, None] * zlev["curve"])[:, :, None, None]
        else:
            planes = np.arange(n_planes)[:, None, None]
            at = np.clip(planes + z_shift[ya : y0 + tile + pad, xa : x0 + tile + pad], 0, n_planes - 1)
            for b in range(len(R)):
                R[b] /= (on[b] * zlev["curve"][b])[at]
            if np.ndim(params["cand_threshold"]) == 2:  # z-slice x slice of the curve
                params["cand_threshold"] = params["cand_threshold"][planes, at]
        if method == "pixel" and not params.get("bootstrap", False):  # the ON-level bootstrap always uses greedy
            mol = pm.pixel_decode(R, cb, min_magnitude=pixel_min_magnitude, max_dist=params["max_dist"], off=off)
        else:
            params.pop("bootstrap", None)
            mol = pm.greedy_decode(R, cb, kernel_sigma=kernel_sigma, passes=passes, off=off, **params)
        mol["y"] += ya
        mol["x"] += xa
        core = mol.y.between(y0, y0 + tile - 1) & mol.x.between(x0, x0 + tile - 1)
        return mol[core.values]

    def code_values(mol, on):
        vals = np.stack(
            [
                pm.sample_matched(code_img[i], mol.z.values, mol.y.values, mol.x.values, filter_sigma)
                for i in range(len(code_bits))
            ],
            axis=1,
        )
        return vals / (on * zlev["curve"][:, level_z(mol)].T)

    is_target = ~codebook.index.isin(list(codebook.attrs["decoys"]))
    n_targets, n_decoys = int(is_target.sum()), int((~is_target).sum())

    def real_weights(dist, amp, k):
        """Probability that each molecule is real, from the decoys at similar distance and amplitude."""
        return pm.decoy_weights(dist, amp, ~is_target[k], n_targets, n_decoys)

    def common_ratio(cv, amp, ref):
        """Scale-free common-bit signal (1 = as much common signal as a typical molecule).

        The minimum over common bits of value / median at ``ref`` molecules, divided by barcode amplitude / median
        amplitude at ``ref`` molecules.
        """
        if ref.sum() < 10:
            ref = np.ones(len(amp), bool)
        med = np.maximum(np.median(cv[ref], axis=0), 1e-6)
        return (cv / med).min(axis=1) / np.maximum(amp / max(np.median(amp[ref]), 1e-6), 1e-6)

    def common_values(mol):
        z, y, x = mol.z.values, mol.y.values, mol.x.values
        return np.stack([pm.sample_matched(hp_quant[b], z, y, x, filter_sigma) for b in common_bits], axis=1)

    colors = np.array([bit_color[b] for b in code_bits])
    fit_params = {
        "cand_threshold": cand_threshold,
        "max_dist": fit_max_dist,
        "min_amplitude": min_amplitude,
        "min_magnitude": 0.3,
    }

    def level_fit(tiles, on, off, ex, min_amp=0.2):
        """Fit the level tiles and return unmixed amplitudes, codewords and level weights."""
        mol = pd.concat(ex.map(lambda j: fit(j, on, off, **fit_params), tiles))
        if len(mol) == 0:
            return mol, None, None, None, None
        u, _ = pm.unmix(code_values(mol, on), mol[["z", "y", "x"]].values.astype(float), kernel_sigma)
        k, dist, amp, _, _ = pm.nearest_codeword(u, cb, off)
        sel = (dist <= 0.5) & (amp >= min_amp)
        w = real_weights(dist, amp, k) * sel
        if common_bits:
            w *= common_ratio(common_values(mol), amp, (w > 0.5) & (amp >= 0.5)) >= min_common
        return mol, u, k, amp, w

    def bit_ratios(u, k, amp, w):
        """Weighted median ON and OFF response per bit relative to molecule amplitude, and the weight behind it."""
        ratio, off_ratio = np.full(len(code_bits), np.nan), np.full(len(code_bits), np.nan)
        n_on = np.zeros(len(code_bits))
        rel = u / np.maximum(amp, 1e-6)[:, None]
        for bi in range(len(code_bits)):
            m = w * (cb[k, bi] > 0)
            n_on[bi] = m.sum()
            if n_on[bi] > 20:
                ratio[bi] = pm.weighted_median(rel[:, bi], m)
            m = w * (cb[k, bi] == 0)
            if m.sum() > 20:
                off_ratio[bi] = pm.weighted_median(rel[:, bi], m)
        return ratio, off_ratio, n_on

    def shrink_to_color(ratio, n_on, n0=200.0):
        """Shrink per-bit level changes towards their color's change; bits with few molecules follow the color."""
        new = np.ones(len(code_bits))
        for c in np.unique(colors):
            sel = colors == c
            rc = np.exp(np.average(np.log(ratio[sel]), weights=n_on[sel] + 1e-9))
            lam = n_on[sel] / (n_on[sel] + n0)
            rb = np.exp(lam * np.log(ratio[sel]) + (1 - lam) * np.log(rc))
            new[sel] = rc * np.clip(rb / rc, 2 / 3, 3 / 2)
        return new

    level_source = "bootstrap"
    with ThreadPoolExecutor(threads) as ex:
        if calib is not None:
            # Pooled levels from the calibration; this FOV fits its overall brightness and shrunk per-bit deviations
            on = np.array([calib["bits"][b]["on"] for b in code_bits], np.float32)
            off = np.array([calib["bits"][b]["off"] for b in code_bits], np.float32) if model_off else None
            off = off if off is not None else np.zeros(len(code_bits), np.float32)
            level_source = "calibration"
            level_tiles = list(center)
            n_level = 0
            on_cal, brightness = on.copy(), 1.0
            for it in range(max(level_iters, 1)):
                # select molecules in calibration units (amplitude x brightness >= 0.2), so lowering the levels does
                # not admit dimmer debris that would lower them further
                mol, u, k, amp, w = level_fit(level_tiles, on, off, ex, 0.2 / brightness)
                while (w is None or w.sum() < min_level_molecules) and len(level_tiles) < len(by_center):
                    level_tiles += by_center[len(level_tiles) : len(level_tiles) + 4]
                    mol, u, k, amp, w = level_fit(level_tiles, on, off, ex, 0.2 / brightness)
                n_level = 0 if w is None else float(w.sum())
                if n_level < 20:
                    logger.warning(f"Only {n_level:.0f} level molecules: using the calibration levels unchanged")
                    level_source = "calibration (unadjusted)"
                    break
                ratio, _, n_on = bit_ratios(u, k, amp, w)
                ratio = np.where(np.isnan(ratio), 1.0, ratio)
                # shrink each bit towards its color: per-bit deviations need many molecules
                new = shrink_to_color(ratio, n_on)
                # overall brightness: the typical confident molecule has the calibration amplitude (bounded: FOVs of
                # one sample differ in brightness about 3-fold)
                scale = pm.weighted_median(amp, w) / calib.get("amp_median", 1.0)
                new_brightness = float(np.clip(brightness * scale, 0.4, 2.5))
                bit = on / (on_cal * brightness) * new
                on = (on_cal * bit * new_brightness).astype(np.float32)
                brightness = new_brightness
                if z_levels:
                    on = on * update_z_levels(mol, u, k, amp, w)
                logger.info(
                    f"Levels iteration {it}: {n_level:.0f} weighted molecules in {len(level_tiles)} tiles, brightness "
                    f"{brightness:.2f}, max bit change {np.abs(new - 1).max():.2f}"
                )
            info["brightness"] = round(brightness, 3)
        else:
            on = np.ones(len(code_bits), np.float32)
            off = np.zeros(len(code_bits), np.float32)
            # Bootstrap on bright molecules. Thresholds are relative to the data: fractions of the mean per-bit
            # 99.9th percentile of the matched-filtered central tiles (calibrated on a cell line with known clones).
            ref = float(
                np.mean([np.percentile(R[:, :, ::2, ::2], 99.9, axis=(1, 2, 3)) for R in ex.map(filtered, center)])
            )

            def boot_fit(j):
                return fit(
                    j,
                    on,
                    cand_threshold=0.95 * ref,
                    max_dist=fit_max_dist,
                    min_amplitude=0.095 * ref,
                    min_magnitude=0.315 * ref,
                    bootstrap=True,
                )

            def boot_weights(boot):
                w = real_weights(boot.dist0.values, boot.amp0.values, boot.k.values) * (boot.dist0.values <= 0.5)
                if common_bits and len(boot):
                    a0 = boot.amp0.values
                    w *= common_ratio(common_values(boot), a0, (w > 0.5) & (a0 >= np.median(a0))) >= min_common
                return w

            # Start with the central tiles; add tiles (most central first) until enough molecules set the levels
            level_tiles = list(center)
            boot = pd.concat(ex.map(boot_fit, level_tiles))
            bw = boot_weights(boot)
            while bw.sum() < min_level_molecules and len(level_tiles) < len(by_center):
                more = by_center[len(level_tiles) : len(level_tiles) + 4]
                level_tiles += more
                boot = pd.concat([boot, *ex.map(boot_fit, more)])
                bw = boot_weights(boot)
            n_level = float(bw.sum())
            logger.info(f"ON level bootstrap: {n_level:.0f} weighted molecules in {len(level_tiles)} tiles")
            if n_level < 20:
                level_source = "none"
            else:
                good_vals = code_values(boot, on)
                for bi in range(len(code_bits)):
                    m = bw * (cb[boot.k.values, bi] > 0)
                    if m.sum() > 0:
                        on[bi] = max(pm.weighted_median(good_vals[:, bi], m), 1.0)
                for it in range(level_iters):
                    mol, u, k, amp, w = level_fit(level_tiles, on, off, ex)
                    if w is None or w.sum() < 20:
                        break
                    ratio, off_ratio, n_on = bit_ratios(u, k, amp, w)
                    ratio = shrink_to_color(np.where(np.isnan(ratio), 1.0, ratio), n_on)
                    new_off = off.copy()
                    if model_off:
                        new_off = np.where(np.isnan(off_ratio), off, np.clip(off_ratio, 0, 0.5))
                    # OFF levels are relative to the old ON levels; express them relative to the new ones
                    off = (new_off / ratio).astype(np.float32)
                    on = (on * ratio).astype(np.float32)
                    if z_levels:
                        on = on * update_z_levels(mol, u, k, amp, w)
                    n_level = float(w.sum())
                    logger.info(
                        f"ON/OFF levels iteration {it}: {n_level:.0f} weighted molecules, max ON change "
                        f"{np.abs(ratio - 1).max():.2f}, OFF levels {np.round(off, 2).tolist()}"
                    )
        info.update(
            {"level_source": level_source, "level_molecules": round(n_level, 1), "level_tiles": len(level_tiles)}
        )
        # Background noise of the summed normalized response sets a floor for candidates
        p50, spread = [], []
        for R in ex.map(filtered, center):
            a, b = pm.background_noise(R, per_plane=bool(z_levels))
            p50.append(a)
            spread.append(b)
        p50, spread = np.median(p50, axis=0), np.median(spread, axis=0)
        if z_levels:
            # one threshold per z-slice: dividing by a low level also raises the noise there
            on_z = on[:, None] * zlev["curve"]
            at = np.arange(n_planes)
            if z_shift is not None:
                # and per slice of the curve, which changes over the image; the per-slice values are for the info file
                noise = (p50[:, :, None] / on_z[:, None]).sum(axis=0)
                noise = noise + cand_snr * np.sqrt(((spread[:, :, None] / on_z[:, None]) ** 2).sum(axis=0))
                at = np.clip(at + int(np.median(z_shift)), 0, n_planes - 1)
                on_z = on_z[:, at]
            noise_z = (p50 / on_z).sum(axis=0) + cand_snr * np.sqrt(((spread / on_z) ** 2).sum(axis=0))
            thr_z = np.maximum(cand_threshold, noise_z) if cand_snr > 0 else np.full(n_planes, cand_threshold)
            cand_thr = thr_z.astype(np.float32)[:, None, None]
            if z_shift is not None and cand_snr > 0:
                cand_thr = np.maximum(cand_threshold, noise).astype(np.float32)
            noise_thr, shown_thr, spread = float(np.median(noise_z)), float(np.median(thr_z)), np.median(spread, axis=1)
            info["z_levels"] = {
                "knots": z_levels,
                "on": {b: [round(float(v), 4) for v in zlev["knots"][i]] for i, b in enumerate(code_bits)},
                "cand_threshold": [round(float(v), 3) for v in thr_z],
            }
            if z_shift is not None:
                info["z_levels"]["top"] = z_top.format(fov=fov)
                info["z_levels"]["trust"] = {
                    b: [round(float(v), 4) for v in zlev["trust"][i]] for i, b in enumerate(code_bits)
                }
        else:
            noise_thr = float((p50 / on).sum() + cand_snr * np.sqrt(((spread / on) ** 2).sum()))
            cand_thr = shown_thr = max(cand_threshold, noise_thr) if cand_snr > 0 else cand_threshold
        info.update({"noise_threshold": round(noise_thr, 3), "cand_threshold": round(shown_thr, 3)})
        filt_cache.clear()
        if level_source == "none":
            logger.warning("Too few molecules to set ON levels and no --calibration: writing no molecules")
            mol = pd.DataFrame(
                {
                    c: pd.Series(dtype=t)
                    for c, t in [
                        ("z", int),
                        ("y", int),
                        ("x", int),
                        ("k", int),
                        ("dist0", float),
                        ("amp0", float),
                        ("pass", int),
                    ]
                }
            )
        else:
            logger.info(
                f"Fitting molecules in {len(jobs)} tiles, candidate threshold {shown_thr:.2f} [{time.time() - t0:.0f}s]"
            )
            params = dict(fit_params, cand_threshold=cand_thr)
            mol = pd.concat(ex.map(lambda j: fit(j, on, off, **params), jobs), ignore_index=True)
    n_fit = len(mol)
    mol = pm.merge_duplicates(mol, merge_radius)
    info.update({"fitted": n_fit, "merged_duplicates": n_fit - len(mol)})
    logger.info(f"Fitted {n_fit} molecules, {n_fit - len(mol)} merged as duplicates [{time.time() - t0:.0f}s]")
    # Measure the response kernel on bright, confident, isolated target molecules
    measured, n_kernel = (np.nan, np.nan, np.nan), 0
    if len(mol) > 50:
        pos = mol[["z", "y", "x"]].values / np.asarray(kernel_sigma)
        nn = cKDTree(pos).query(pos, k=2)[0][:, 1]
        cand = mol[(nn > 3) & (mol.dist0.values <= 0.3) & is_target[mol.k.values]]
        cand = cand[cand.amp0 >= cand.amp0.median()] if len(cand) else cand
        measured, n_kernel = pm.measure_kernel(code_img, cand, cb, filter_sigma)
    info.update(
        {"kernel_measured": [None if np.isnan(v) else round(v, 3) for v in measured], "kernel_molecules": n_kernel}
    )
    logger.info(f"Measured kernel (z, y, x) {np.round(measured, 2).tolist()} from {n_kernel} molecules")
    # Joint amplitudes for every bit
    z, y, x = mol.z.values, mol.y.values, mol.x.values
    vals = np.concatenate(
        [code_values(mol, on)] + [pm.sample_matched(hp_quant[b], z, y, x, filter_sigma)[:, None] for b in quant_bits],
        axis=1,
    )
    hp_quant.clear()
    code_img = None
    u, overlap = pm.unmix(vals, mol[["z", "y", "x"]].values.astype(float), kernel_sigma)
    logger.info(f"Unmixed {len(all_bits)} bits [{time.time() - t0:.0f}s]")
    k, dist, amp, mag, off_excess = pm.nearest_codeword(u[:, : len(code_bits)], cb, off)
    # Output
    scale = scale_factor if scale_factor is not None else ref_attrs["micron_per_pixel"]
    spots = pd.DataFrame({"fov": fov, "x": x, "y": y, "z": z})
    spots["global_x"] = x * scale + ref_attrs["stage_position"][0]
    spots["global_y"] = y * scale + ref_attrs["stage_position"][1]
    spots["global_z"] = np.asarray(ref_attrs["z_offsets"])[z]
    intens = u.copy()
    intens[:, : len(code_bits)] *= on * zlev["curve"][:, level_z(mol)].T  # back to filtered image units
    intens = pd.DataFrame(intens, columns=all_bits)
    spots = pd.concat([spots, intens], axis=1)
    spots[name] = codebook.index.values[k]
    spots[f"{name}_dist"] = dist
    spots[f"{name}_intensity"] = amp
    spots[f"{name}_snr"] = 1 / np.maximum(off_excess, 1e-3)
    spots[f"{name}_margin"] = pm.codeword_margin(u[:, : len(code_bits)], cb, off)
    if z_shift is not None:
        spots["level_z"] = level_z(mol)
    spots["overlap"] = overlap
    spots["merged"] = mol["merged"].values
    if common_bits:
        ref = is_target[k] & (dist <= 0.4) & (amp >= 0.5)
        spots["common"] = common_ratio(u[:, [all_bits.index(b) for b in common_bits]], amp, ref)
    spots["pass"] = mol["pass"].values
    if "n_pix" in mol.columns:
        spots["n_pix"] = mol["n_pix"].values
    spots["decoy"] = spots[name].isin(codebook.attrs["decoys"])
    spots = spots[spots[f"{name}_dist"] <= max_dist].reset_index(drop=True)
    if lr_weights and len(spots):
        lr_ch = channels[channels.bit.isin(lr_bits)].drop_duplicates("bit")
        norm = pd.DataFrame(
            ft.correct.color_normalization(spots[lr_ch.bit].clip(lower=0), lr_ch.color),
            columns=lr_ch.bit.values,
            index=spots.index,
        )
        for site, weights in lr_weights.items():
            decoded, _ = ft.decode.logistic_regression(norm, weights)
            spots[[site, f"{site}_prob", f"{site}_intensity", f"{site}_snr"]] = decoded.values
    spots.insert(1, "spot", np.arange(len(spots)))
    channels_out = channels[channels.bit.isin(all_bits + [reg_bit])].copy()
    for axis, i in (("z_drift", 0), ("y_drift", 1), ("x_drift", 2)):
        channels_out[axis] = channels_out.series.map({s: d[i] for s, d in drifts.items()})
    channels_out["on_level"] = channels_out.bit.map(dict(zip(code_bits, on, strict=True)))
    channels_out["off_level"] = channels_out.bit.map(dict(zip(code_bits, off * on, strict=True)))
    channels_out["noise"] = channels_out.bit.map(dict(zip(code_bits, spread, strict=True)))
    channels_out["fov"] = fov
    info["molecules"] = len(spots)
    info["targets_written"] = int((~spots.decoy).sum())
    info["decoys_written"] = int(spots.decoy.sum())
    spots.to_csv(output / f"spots_{fov}.csv", index=False)
    channels_out.to_csv(output / f"channels_{fov}.csv", index=False)
    with open(output / f"info_{fov}.json", "w") as f:
        json.dump(info, f, indent=1)
    logger.info(f"Saved {len(spots)} molecules to {output} [{time.time() - t0:.0f}s]")


def _write_codewords(codebook: pd.DataFrame, path: Path):
    """Write the decoded codewords (targets and decoys) once; parallel FOV jobs write the same file atomically."""
    out = codebook.astype(int).copy()
    out["decoy"] = out.index.isin(list(codebook.attrs["decoys"]))
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}")
    out.to_csv(tmp)
    os.replace(tmp, path)


def load_calibration(path: str | Path) -> dict:
    """Read a calibration directory written by ``fishtank calibrate-psf``."""
    path = Path(path)
    with open(path / "calibration.json") as f:
        calib = json.load(f)
    calib["dir"] = str(path)
    return calib
