"""
Four-panel per-order inspection of FIRE echelle reduction.

  Panel 1 — tilt image + fitted arc traces (cyan=accepted, red=rejected)
  Panel 2 — processed science frame
  Panel 3 — sky model
  Panel 4 — sky-subtracted (science − sky)

All panels share axes: zooming or panning on any one panel syncs all others.
Colour scale for each panel is computed from in-slit pixels only.

Usage
-----
    python order_inspection.py
    python order_inspection.py --order 20 --target "HD18571 A"
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from pypeit.slittrace import SlitTraceSet
from pypeit.wavetilts import WaveTilts

# ── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT   = Path('/Users/tino/repos/PypeIt')
# CALIB_DIR   = REPO_ROOT / 'FIRE/redux0.1/magellan_fire_A/Calibrations'
# SCIENCE_DIR = REPO_ROOT / 'FIRE/redux0.1/magellan_fire_A/Science'

# SPEC2D_FILES = {
#     'J0220-0929 A': SCIENCE_DIR / 'spec2d_fire_0023-J0220-0929A_FIRE_85931231T131907.000.fits',
#     'J0220-0929 B': SCIENCE_DIR / 'spec2d_fire_0024-J0220-0929B_FIRE_85931231T133737.000.fits',
#     'HD18571 A':    SCIENCE_DIR / 'spec2d_fire_0021-HD18571A_FIRE_85931231T130451.000.fits',
#     'HD18571 B':    SCIENCE_DIR / 'spec2d_fire_0022-HD18571B_FIRE_85931231T130718.000.fits',
# }

NSPEC = NSPAT = 2040


def load_calibrations(CALIB_DIR):
    """Load slit traces, tilt solution, and tilt image from disk."""
    slits     = SlitTraceSet.from_file(str(CALIB_DIR / 'Slits_A_0_DET01.fits.gz'))
    wavetilts = WaveTilts.from_file(str(CALIB_DIR / 'Tilts_A_0_DET01.fits'))
    with fits.open(CALIB_DIR / 'Tiltimg_A_0_DET01.fits') as h:
        tilt_img = h['TILT_IMAGE'].data.astype(float)
    return slits, wavetilts, tilt_img


def load_spec2d(SPEC2D_FILES, target):
    """Load and sky-subtract one spec2d file."""
    with fits.open(SPEC2D_FILES[target]) as h:
        sci_img   = h['DET01-SCIIMG'].data.astype(float)
        sky_model = h['DET01-SKYMODEL'].data.astype(float)
        bpm       = (h['DET01-BPMMASK'].data & 1).astype(bool)
    sky_sub = sci_img - sky_model
    for img in (sci_img, sky_model, sky_sub):
        img[bpm] = np.nan
    return sci_img, sky_model, sky_sub


def plot_order(ech_order, slits, tilt_img, wavetilts,
               sci_img, sky_model, sky_sub, target='', pad=5, pad_alt=-7):
    """
    Build a 4-panel figure for one echelle order.

    Parameters
    ----------
    ech_order : int
        Echelle order number (11–31 for FIRE).
    slits : SlitTraceSet
    tilt_img : ndarray
    wavetilts : WaveTilts
    sci_img, sky_model, sky_sub : ndarray
        Full-detector images (BPM pixels already set to NaN).
    target : str
        Label shown in the figure title.
    pad : int
        Extra spatial pixels of padding around the slit edges.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    # Locate order
    idx_arr = np.where(slits.ech_order == ech_order)[0]
    if len(idx_arr) == 0:
        raise ValueError(
            f'Order {ech_order} not found. Available: {sorted(slits.ech_order)}'
        )
    idx = idx_arr[0]
    sid = int(slits.spat_id[idx])

    # Spectral and spatial extents
    spec_lo  = max(0,     int(slits.specmin[idx]))
    spec_hi  = min(NSPEC, int(slits.specmax[idx]))
    left_tr  = slits.left_init[spec_lo:spec_hi, idx]
    right_tr = slits.right_init[spec_lo:spec_hi, idx]
    spat_lo  = max(0,     int(left_tr.min()) - pad)
    spat_hi  = min(NSPAT, int(right_tr.max()) + pad)
    spec_px  = np.arange(spec_lo, spec_hi)
    extent   = [spat_lo, spat_hi, spec_lo, spec_hi]

    # Crops
    sl        = np.s_[spec_lo:spec_hi, spat_lo:spat_hi]
    tilt_crop = tilt_img [sl].copy()
    sci_crop  = sci_img  [sl].copy()
    sky_crop  = sky_model[sl].copy()
    res_crop  = sky_sub  [sl].copy()

    # Slit boundary mask (expanded by slits.pad to match PypeIt's slit_img convention)
    slit_pad    = slits.pad
    spat_coords = np.arange(spat_lo, spat_hi, dtype=float)
    outside = (
        spat_coords[np.newaxis, :] < (left_tr[:, np.newaxis]  )
    ) | (
        spat_coords[np.newaxis, :] > (right_tr[:, np.newaxis] )
    )
    outside_alt = (
        spat_coords[np.newaxis, :] < (left_tr[:, np.newaxis]  - pad_alt)
    ) | (
        spat_coords[np.newaxis, :] > (right_tr[:, np.newaxis] + pad_alt)
    )
    for crop in (tilt_crop, sci_crop, sky_crop, res_crop):
        crop[outside] = np.nan

    res_crop_alt = res_crop.copy()
    res_crop_alt[outside_alt] = np.nan

    # Colour scales from in-slit pixels only
    tilt_vmin, tilt_vmax = np.nanpercentile(tilt_crop[np.isfinite(tilt_crop)], [2, 98])
    sci_vmin,  sci_vmax  = np.nanpercentile(sci_crop [np.isfinite(sci_crop)],  [2, 98])
    sky_vmin,  sky_vmax  = np.nanpercentile(sky_crop [np.isfinite(sky_crop)],  [2, 98])
    res_vmax = float(np.percentile(np.abs(res_crop_alt[np.isfinite(res_crop_alt)]), 95))
    res_vmin = -res_vmax

    # Arc traces for this order
    tt         = wavetilts.tilt_traces
    g2d_spat   = tt['good2dfit_spat'][0]
    g2d_tilt   = tt['good2dfit_tilt'][0]
    g2d_lid    = tt['good2dfit_lid'][0]
    b2d_spat   = tt['bad2dfit_spat'][0]
    b2d_tilt   = tt['bad2dfit_tilt'][0]
    b2d_lid    = tt['bad2dfit_lid'][0]
    prefix     = f'{sid}_'
    g_mask     = np.array([l.startswith(prefix) for l in g2d_lid])
    b_mask     = np.array([l.startswith(prefix) for l in b2d_lid])
    n_good     = len(np.unique(g2d_lid[g_mask]))
    n_bad      = len(np.unique(b2d_lid[b_mask]))

    # ── Figure ────────────────────────────────────────────────────────────
    gray_cmap = plt.cm.gray.copy()
    gray_cmap.set_bad('0.12')

    fig, axes = plt.subplots(
        1, 4,
        figsize=(22, 9),
        sharex=True, sharey=True,
        gridspec_kw={'wspace': 0.06},
    )

    # Panel 0 — Tilt image + arc traces
    ax = axes[0]
    im = ax.imshow(tilt_crop, origin='lower', cmap=gray_cmap,
                   vmin=tilt_vmin, vmax=tilt_vmax, aspect='auto',
                   interpolation='none', extent=extent)
    plt.colorbar(im, ax=ax, label='Counts', fraction=0.04, pad=0.01)

    ax.plot(left_tr,  spec_px, 'b-', lw=1.0, alpha=0.6, label='Slit edges')
    ax.plot(right_tr, spec_px, 'b-', lw=1.0, alpha=0.6)

    first_g = True
    for lid_val in np.unique(g2d_lid[g_mask]):
        lm  = g2d_lid == lid_val
        srt = np.argsort(g2d_spat[lm])
        kw  = dict(color='cyan', lw=1.0, alpha=0.85)
        if first_g:
            kw['label'] = f'Accepted ({n_good})'
            first_g = False
        ax.plot(g2d_spat[lm][srt], g2d_tilt[lm][srt], **kw)

    first_b = True
    for lid_val in np.unique(b2d_lid[b_mask]):
        lm  = b2d_lid == lid_val
        srt = np.argsort(b2d_spat[lm])
        kw  = dict(color='red', ls='--', lw=0.8, alpha=0.6)
        if first_b:
            kw['label'] = f'Rejected ({n_bad})'
            first_b = False
        ax.plot(b2d_spat[lm][srt], b2d_tilt[lm][srt], **kw)

    ax.set_title(f'Tilts  ({n_good} accepted / {n_bad} rejected)', fontsize=10)
    ax.legend(fontsize=8, loc='upper right')

    # Panels 1–3 — Sky panels
    for ax, (label, img, cmap, vmin, vmax) in zip(axes[1:], [
        ('Science',        sci_crop, gray_cmap, sci_vmin, sci_vmax),
        ('Sky model',      sky_crop, gray_cmap, sky_vmin, sky_vmax),
        ('Sky-subtracted', res_crop, 'RdBu_r',  res_vmin, res_vmax),
    ]):
        im = ax.imshow(img, origin='lower', cmap=cmap,
                       vmin=vmin, vmax=vmax, aspect='auto',
                       interpolation='none', extent=extent)
        plt.colorbar(im, ax=ax, label='Counts', fraction=0.04, pad=0.01)
        ax.plot(left_tr,  spec_px, 'b-', lw=1.0, alpha=0.5)
        ax.plot(right_tr, spec_px, 'b-', lw=1.0, alpha=0.5)
        ax.set_title(label, fontsize=10)

    for ax in axes:
        ax.set_xlim(spat_lo, spat_hi)
        ax.set_ylim(spec_lo, spec_hi)
        ax.set_xlabel('Spatial [px]', fontsize=10)

    axes[0].set_ylabel('Spectral [px]', fontsize=10)
    for ax in axes[1:]:
        ax.set_yticklabels([])

    title = f'Order {ech_order}  (spat_id={sid})'
    if target:
        title = f'{target}  —  ' + title
    title += f'\nspec {spec_lo}–{spec_hi} px   spat {spat_lo}–{spat_hi} px'
    fig.suptitle(title, fontsize=11)

    plt.tight_layout()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--order', type=int, default=26,
        help='Echelle order number (11–31, default: 26)',
    )
    parser.add_argument(
        '--target', type=str, default='J0220-0929 A',
        choices=['J0220-0929 A', 'J0220-0929 B', 'HD18571 A', 'HD18571 B'], #  list(SPEC2D_FILES),
        help='Science exposure (default: "J0220-0929 A")',
    )
    parser.add_argument(
        '--pad', type=int, default=5,
        help='Spatial padding around slit edges in pixels (default: 5)',
    )
    parser.add_argument(
        '--redux', type=int, default=1,
        help='Folder for the reduction',
    )
    args = parser.parse_args()

    CALIB_DIR   = REPO_ROOT / f'FIRE/redux0.{args.redux}/magellan_fire_A/Calibrations'
    SCIENCE_DIR = REPO_ROOT / f'FIRE/redux0.{args.redux}/magellan_fire_A/Science'

    SPEC2D_FILES = {
        'J0220-0929 A': SCIENCE_DIR / 'spec2d_fire_0023-J0220-0929A_FIRE_85931231T131907.000.fits',
        'J0220-0929 B': SCIENCE_DIR / 'spec2d_fire_0024-J0220-0929B_FIRE_85931231T133737.000.fits',
        'HD18571 A':    SCIENCE_DIR / 'spec2d_fire_0021-HD18571A_FIRE_85931231T130451.000.fits',
        'HD18571 B':    SCIENCE_DIR / 'spec2d_fire_0022-HD18571B_FIRE_85931231T130718.000.fits',
    }

    print('Loading calibrations ...')
    slits, wavetilts, tilt_img = load_calibrations(CALIB_DIR)
    print(f'Loading spec2d: {args.target} ...')
    sci_img, sky_model, sky_sub = load_spec2d(SPEC2D_FILES, args.target)

    plot_order(
        args.order, slits, tilt_img, wavetilts,
        sci_img, sky_model, sky_sub,
        target=args.target, pad=args.pad,
    )
    plt.show()
