#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spatial Willmott Index for 30 Rainfall Models vs IMD (2015–2024)
5x6 grid, no IMD panel
Model name on top-right, panel label (a1, a2, ..., e6) on top-left
Black border around each panel, ZERO gaps between plots
Black-bordered white boxes for panel labels and model names
All text bold, including colorbar tick numbers
"""
import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.feature import ShapelyFeature
from cartopy.io.shapereader import Reader

# ------------------------- Paths & Settings -------------------------
work_dir = '/ClimateData/CMIP6-Validation-2025/28Dec2025/Fig6'
obs_file = os.path.join(work_dir, 'IMD_RF_2015-2024_monmean.nc')
obs_var = 'rf'
model_pattern = 'pr_Amon_*_ssp245_*.nc'
output_fig = os.path.join(work_dir, 'Fig6.png')
xmin, xmax = 67.5, 97.5
ymin, ymax = 7.5, 37.5
shp_file = os.path.join(work_dir, 'India_Boundary.shp')
shape_feature = ShapelyFeature(Reader(shp_file).geometries(),
                               ccrs.PlateCarree(), edgecolor='black', linewidth=1.2, facecolor='none')

# ------------------------- Load IMD -------------------------
print("Loading IMD observation...")
ds_obs = xr.open_dataset(obs_file)
obs_da = ds_obs[obs_var]
obs_da = obs_da.isel(time=(obs_da.time.dt.year >= 2015) & (obs_da.time.dt.year <= 2024))

# ------------------------- Models -------------------------
model_files = sorted(glob.glob(os.path.join(work_dir, model_pattern)))
n_models = len(model_files)
print(f"Found {n_models} models.\n")

# ------------------------- Figure Setup: 5x6 grid -------------------------
n_rows = 5
n_cols = 6
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 15),
                         subplot_kw={'projection': ccrs.PlateCarree()})

# ZERO gaps between plots
fig.subplots_adjust(left=0.0, right=0.88, bottom=0.01, top=0.89, wspace=0.0, hspace=0.0)

clevs_wi = np.linspace(0.0, 1.0, 21)
cmap_wi = 'viridis_r'
cs = None

for i, filepath in enumerate(model_files):
    row = i // n_cols
    col = i % n_cols
    ax = axes[row, col]
    model_name = os.path.basename(filepath).split('_')[2]
    print(f"Processing [{i+1}/{n_models}]: {model_name}")

    ds = xr.open_dataset(filepath)
    model_da = ds['pr']
    model_da = model_da.isel(time=(model_da.time.dt.year >= 2015) & (model_da.time.dt.year <= 2024))

    # Align time
    min_time = max(obs_da.time.min(), model_da.time.min())
    max_time = min(obs_da.time.max(), model_da.time.max())
    obs_aligned = obs_da.sel(time=slice(min_time, max_time))
    model_aligned = model_da.sel(time=slice(min_time, max_time))

    # Willmott Index
    O = obs_aligned
    M = model_aligned
    O_mean = O.mean(dim='time')
    numerator = ((M - O) ** 2).sum(dim='time')
    denominator = ((np.abs(M - O_mean) + np.abs(O - O_mean)) ** 2).sum(dim='time')
    willmott = 1 - numerator / denominator
    willmott = willmott.where(denominator != 0, np.nan)
    ds.close()

    # Plot
    ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
    cs = willmott.plot.pcolormesh(ax=ax, transform=ccrs.PlateCarree(),
                                  cmap=cmap_wi, levels=clevs_wi,
                                  add_colorbar=False)
    ax.add_feature(shape_feature)
    ax.coastlines(resolution='50m', linewidth=0.5)

    # Black border around panel
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.0)

    # Panel label (a1, a2, ...) - BOLD + BLACK-BORDERED BOX
    panel_label = f"{chr(97 + row)}{col + 1}"
    ax.text(0.02, 0.95, panel_label, transform=ax.transAxes,
            fontsize=10, fontweight='bold', ha='left', va='top',
            bbox=dict(facecolor='white', edgecolor='black', linewidth=1.6,
                      boxstyle="square,pad=0.3"))

    # Model name - BOLD + BLACK-BORDERED BOX
    ax.text(0.98, 0.95, model_name, transform=ax.transAxes,
            fontsize=9, fontweight='bold', ha='right', va='top',
            bbox=dict(facecolor='white', edgecolor='black', linewidth=1.6,
                      boxstyle="square,pad=0.3"))

# Single colorbar on the right
cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.7])
cbar = plt.colorbar(cs, cax=cbar_ax, orientation='vertical')
cbar.set_label('Willmott Index (d)\n(1 = perfect agreement)', fontsize=14, fontweight='bold')
cbar.ax.tick_params(labelsize=10)

# Make colorbar tick numbers BOLD
for label in cbar.ax.get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(12)  # Slightly larger for emphasis

# Main title - BOLD
fig.suptitle('Spatial Willmott Index of Agreement for Monthly Rainfall\n'
             'CMIP6 SSP245 Models vs IMD (2015–2024)',
             fontsize=16, fontweight='bold', y=0.93)

# Save
plt.savefig(output_fig, dpi=300, bbox_inches='tight', pad_inches=0.1)
print(f"\nFigure saved: {output_fig}")
plt.close(fig)