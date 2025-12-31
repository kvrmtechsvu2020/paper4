#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 14:16:11 2025

@author: venkat
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final script for multi-model CWD plot
- Panel a1: IMD
- Panel a2: M3 (from MME file)
- Remaining models: alphabetical order
- All models including UKESM1-0-LL are properly displayed
"""
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import glob
import os
import numpy as np

# ===============================
# USER INPUTS
# ===============================
directory = "/ClimateData/CMIP6-Validation-2025/28Dec2025/Fig8"
shapefile_path = os.path.join(directory, "India_Boundary.shp")
imd_file = os.path.join(directory, "cwd-SP2NA_IMD.nc")
mme_file = os.path.join(directory, "cwd-SP2NA_MME.nc")
var_name = "number_of_cwd_periods_with_more_than_3days_per_time_period"
output_file = os.path.join(directory, "Fig8.png")

# ===============================
# LOAD FILES
# ===============================
nc_files = sorted(glob.glob(os.path.join(directory, "cwd-SP2NA_*.nc")))

# Add reference files if they exist
if os.path.exists(imd_file) and imd_file not in nc_files:
    nc_files.append(imd_file)
if os.path.exists(mme_file) and mme_file not in nc_files:
    nc_files.append(mme_file)

n_files = len(nc_files)
print(f"Found {n_files} NetCDF files.")

if n_files > 30:
    print(f"Warning: Limiting to 30 subplots.")
    nc_files = nc_files[:30]
    n_files = 30
elif n_files < 30:
    print(f"Warning: Using {n_files} subplots with {30 - n_files} empty panels.")

# ===============================
# LOAD DATA AND EXTRACT DISPLAY NAMES
# ===============================
data_arrays = []
raw_models = []
display_models = []  # Names shown on plots

for nc_file in nc_files:
    try:
        raw_name = os.path.basename(nc_file).replace("cwd-SP2NA_", "").replace(".nc", "")
        
        # Special display name handling
        if raw_name == "IMD":
            display_name = "IMD"
        elif raw_name == "MME":
            display_name = "M3"  # <<<--- MME shown as M3 in plot (a2)
        else:
            display_name = raw_name  # e.g., UKESM1-0-LL, ACCESS-CM2, etc.
        
        ds = xr.open_dataset(nc_file)
        data = ds[var_name].isel(time=0)
        
        data_arrays.append(data)
        raw_models.append(raw_name)
        display_models.append(display_name)
        
        ds.close()
        print(f"Loaded {display_name} (file: {raw_name})")
        
    except Exception as e:
        print(f"Error reading {nc_file}: {e}")

if not data_arrays:
    raise RuntimeError("No valid data loaded.")

vmin = 0
vmax = 15

# ===============================
# DEFINE PLOT ORDER
# ===============================
plot_order_display = []
plot_order_data = []

# 1. IMD first
if "IMD" in display_models:
    idx = display_models.index("IMD")
    plot_order_display.append("IMD")
    plot_order_data.append(data_arrays[idx])

# 2. M3 (from MME) second
if "M3" in display_models:
    idx = display_models.index("M3")
    plot_order_display.append("M3")
    plot_order_data.append(data_arrays[idx])

# 3. Remaining models - alphabetical order
remaining_indices = [i for i, m in enumerate(display_models) if m not in ["IMD", "M3"]]
remaining_display = [display_models[i] for i in remaining_indices]
remaining_data = [data_arrays[i] for i in remaining_indices]

# Sort remaining alphabetically
sorted_remaining = sorted(zip(remaining_display, remaining_data))
for disp, dat in sorted_remaining:
    plot_order_display.append(disp)
    plot_order_data.append(dat)

print(f"Final plot order ({len(plot_order_display)} panels): {plot_order_display}")

# ===============================
# PLOT SETUP
# ===============================
nrows, ncols = 6, 5
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, 24),
                         subplot_kw={"projection": ccrs.PlateCarree()})
axes = axes.flatten()

# Load India shapefile
india_shapes = None
if os.path.exists(shapefile_path):
    try:
        shp_reader = shpreader.Reader(shapefile_path)
        india_shapes = list(shp_reader.geometries())
    except Exception as e:
        print(f"Warning: Could not read shapefile: {e}")
else:
    print(f"Warning: Shapefile not found: {shapefile_path}")

# ===============================
# PLOTTING
# ===============================
contourfs = []  # To share colorbar

for idx, (data, model_name) in enumerate(zip(plot_order_data, plot_order_display)):
    ax = axes[idx]
    
    plot = ax.pcolormesh(data["lon"], data["lat"], data,
                         transform=ccrs.PlateCarree(),
                         cmap="Spectral_r", vmin=vmin, vmax=vmax, shading="auto")
    contourfs.append(plot)
    
    if india_shapes:
        ax.add_geometries(india_shapes, ccrs.PlateCarree(),
                          edgecolor="black", facecolor="none", linewidth=1.5)
    
    # Model name (top-right)
    ax.text(0.95, 0.95, model_name, transform=ax.transAxes,
            fontsize=16, fontweight="bold", ha="right", va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey", boxstyle="square,pad=0.3"))
    
    # Subplot label (a1, a2, ...)
    row = idx // ncols
    col = idx % ncols
    label = f"{chr(97 + row)}{col + 1}"
    ax.text(0.05, 0.95, label, transform=ax.transAxes,
            fontsize=18, fontweight="bold", ha="left", va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey", boxstyle="square,pad=0.3"))
    
    ax.set_extent([67.5, 97.5, 7.5, 37.5], crs=ccrs.PlateCarree())
    ax.set_xticks([])
    ax.set_yticks([])

# Hide empty subplots
for idx in range(len(plot_order_data), len(axes)):
    axes[idx].set_visible(False)

# ===============================
# COLORBAR
# ===============================
cbar_ax = fig.add_axes([0.25, 0.07, 0.5, 0.02])
cbar = fig.colorbar(contourfs[0], cax=cbar_ax, orientation="horizontal")
cbar.set_label("Consecutive Wet Days (CWD > 3 days)", fontsize=16, fontweight="bold")
cbar.set_ticks(np.arange(vmin, vmax + 3, 3))
cbar.ax.tick_params(labelsize=16)
for label in cbar.ax.get_xticklabels():
    label.set_fontweight("bold")

# Layout adjustments
plt.subplots_adjust(left=0.05, right=0.9, top=0.95, bottom=0.10, wspace=0.0, hspace=0.0)

# Save
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Plot saved as {output_file}")