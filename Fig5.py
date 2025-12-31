#!/usr/bin/env python3
"""
wi-final_temp.py
Willmott index for Temperature - FINAL VERSION (Fig5)
- ZERO gaps and spacing EXACTLY matching rainfall Fig6
- Colorbar closer to plots
- Tight top/bottom margins
- Clean black-bordered labels
"""
import os
import glob
import re
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import geopandas as gpd
import cmocean

# ---------- Parameters ----------
OUTFIG = "Fig5.png"
NROWS = 5
NCOLS = 6
FIGSIZE = (NCOLS * 3.0, NROWS * 2.8)
VMIN = 0.0
VMAX = 1.0

# ---------- Helper functions ----------
def short_model_name(filename):
    base = os.path.basename(filename)
    m = re.search(r'^tas_Amon_(.+?)_ssp', base)
    if m:
        return m.group(1)
    return base

def open_first_var(path):
    ds = xr.open_dataset(path, decode_times=True, mask_and_scale=True)
    var = list(ds.data_vars.keys())[0]
    return ds[var]

def decorate_panel(ax, idx, model_name, ncols):
    """Clean black borders + well-spaced labels with black-bordered boxes"""
    ax.set_frame_on(True)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.2)

    row = idx // ncols
    col = idx % ncols
    panel = f"{chr(97 + row)}{col + 1}"

    ax.text(0.03, 0.95, panel, transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", ha="left", va="top",
            bbox=dict(facecolor="white", edgecolor="black", linewidth=1.6,
                      boxstyle="square,pad=0.25"))

    ax.text(0.97, 0.95, model_name, transform=ax.transAxes,
            fontsize=9, fontweight="bold", ha="right", va="top",
            bbox=dict(facecolor="white", edgecolor="black", linewidth=1.6,
                      boxstyle="square,pad=0.3"))

# ---------- Main ----------
def main():
    indir = os.getcwd()
    print("Working directory:", indir)

    obs_files = glob.glob(os.path.join(indir, "IMD_MeanT_2014-2024*.nc"))
    if not obs_files:
        raise FileNotFoundError("IMD temperature file not found!")
    obs_file = obs_files[0]
    print("Loading IMD observations:", obs_file)
    obs = open_first_var(obs_file)
    obs_mon = obs.resample(time="1MS").mean(dim="time", skipna=True)

    model_files = sorted(glob.glob(os.path.join(indir, "tas_Amon_*_ssp*_cal.nc")))
    model_files = [m for m in model_files if os.path.basename(m) != os.path.basename(obs_file)]
    print(f"Found {len(model_files)} model files.")

    shp_file = glob.glob(os.path.join(indir, "India_Boundary.shp"))
    if not shp_file:
        raise FileNotFoundError("India shapefile not found!")
    india = gpd.read_file(shp_file[0])

    fig, axes = plt.subplots(NROWS, NCOLS, figsize=FIGSIZE)
    axes = axes.flatten()

    # EXACT spacing match with rainfall Fig6: ZERO gaps + tight margins
    fig.subplots_adjust(left=0.0, right=0.7, top=0.89, bottom=0.01,
                        wspace=0.0, hspace=0.0)

    cmap = cmocean.cm.thermal
    im = None

    for idx, model_path in enumerate(model_files):
        if idx >= NROWS * NCOLS:
            break
        ax = axes[idx]
        model_short = short_model_name(model_path)
        print(f"[{idx+1}/{len(model_files)}] Processing {model_short}")

        mod = open_first_var(model_path)
        mod_mon = mod.resample(time="1MS").mean(dim="time", skipna=True)

        common_times = np.intersect1d(obs_mon.time.values, mod_mon.time.values)
        if common_times.size == 0:
            print(f" WARNING: No overlapping times for {model_short}")
            ax.set_visible(False)
            continue

        obs_sel = obs_mon.sel(time=common_times)
        mod_sel = mod_mon.sel(time=common_times)

        Omean = obs_sel.mean(dim="time", skipna=True)
        numerator = ((mod_sel - obs_sel) ** 2).sum(dim="time", skipna=True)
        denominator = ((np.abs(mod_sel - Omean) + np.abs(obs_sel - Omean)) ** 2).sum(dim="time", skipna=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            d = 1.0 - numerator / denominator
        d = d.where(denominator != 0)
        if 'time' in d.dims:
            d = d.mean(dim='time')

        lons = d.lon.values
        lats = d.lat.values
        data = d.values

        if np.all(np.diff(lons) < 0):
            lons = lons[::-1]
            data = data[:, ::-1]

        extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]

        im = ax.imshow(data, origin='lower', extent=extent, aspect='auto',
                       vmin=VMIN, vmax=VMAX, cmap=cmap)
        india.plot(ax=ax, facecolor='none', edgecolor='k', linewidth=1)

        decorate_panel(ax, idx, model_short, NCOLS)

        ax.set_xticks([])
        ax.set_yticks([])

    for j in range(len(model_files), NROWS * NCOLS):
        axes[j].set_visible(False)

    # Colorbar: same position and style as rainfall Fig6
    cbar_ax = fig.add_axes([0.71, 0.15, 0.015, 0.7])
    if im is not None:
        cbar = fig.colorbar(im, cax=cbar_ax, orientation='vertical')
        cbar.set_label("Willmott index (d)", rotation=90, fontsize=10, fontweight='bold')
        cbar.ax.tick_params(labelsize=9, width=1.5, length=4)
        for label in cbar.ax.get_yticklabels():
            label.set_fontweight('bold')
            label.set_fontsize(9)

     # Title: bold, positioned at x=0.20
    fig.suptitle("Willmott index for Temperature (model vs IMD) 2014-2024",
                 fontsize=14, fontweight='bold', x=0.37, y=0.91)

    fig.savefig(os.path.join(indir, OUTFIG), dpi=300, bbox_inches='tight', facecolor='white')
    print("Saved figure as:", OUTFIG)
    plt.close(fig)

if __name__ == "__main__":
    main()