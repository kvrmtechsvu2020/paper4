#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Updated: Second panel (a2) displays "M3" instead of "MME"
Order: 1. IMD → 2. M3 (formerly MME) → 3. other M3* → alphabetical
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
directory = "/ClimateData/CMIP6-Validation-2025/23Aug2025_CMIP6_daily/CMIP6_pr/CMIP_SSP245_pr_2015-2024/Remap2/CDD_All_models"
shapefile_path = os.path.join(directory, "India_Boundary.shp")
imd_file = os.path.join(directory, "cdd-SP2NA_IMD2.nc")
nmme_file = os.path.join(directory, "cdd-SP2NA_NMME.nc")
var_name = "number_of_cdd_periods_with_more_than_3days_per_time_period"

output_file = "Fig9-cdd.png"

# ===============================
# LOAD FILES
# ===============================
nc_files = sorted(glob.glob(os.path.join(directory, "cdd-SP2NA_*.nc")))

if os.path.exists(imd_file) and imd_file not in nc_files:
    nc_files.append(imd_file)
if os.path.exists(nmme_file) and nmme_file not in nc_files:
    nc_files.append(nmme_file)

n_files = len(nc_files)
print(f"Found {n_files} NetCDF files.")

if n_files > 30:
    print(f"Warning: Found {n_files} files, limiting to 30 subplots.")
    nc_files = nc_files[:30]
    n_files = 30
elif n_files < 30:
    print(f"Warning: Found {n_files} files, using {n_files} subplots with empty panels.")

# ===============================
# LOAD DATA AND EXTRACT CLEAN MODEL NAMES
# ===============================
data_arrays = []
raw_models = []
display_models = []

for nc_file in nc_files:
    try:
        raw_name = os.path.basename(nc_file).replace("cdd-SP2NA_", "").replace(".nc", "")
        
        # Clean display name with special handling
        if raw_name == "IMD2":
            display_name = "IMD"
        elif raw_name.startswith("MME"):  # This is your multi-model ensemble file
            display_name = "M3"  # <<<--- CHANGED: Display as "M3" in the plot (a2 panel)
        elif raw_name == "NMME":
            display_name = "NMME"
        else:
            display_name = raw_name
        
        ds = xr.open_dataset(nc_file)
        data = ds[var_name].isel(time=0)
        
        data_arrays.append(data)
        raw_models.append(raw_name)
        display_models.append(display_name)
        
        ds.close()
        print(f"Loaded {display_name} (from file: {raw_name})")
        
    except Exception as e:
        print(f"Error reading {nc_file}: {e}")

if not data_arrays:
    raise RuntimeError("No valid data loaded.")

vmin = 3
vmax = 18

# ===============================
# DEFINE PLOT ORDER: IMD → M3 (ex-MME) → other M3* → alphabetical
# ===============================
plot_order_display = []
plot_order_data = []

def find_index(name):
    return next((i for i, m in enumerate(display_models) if m == name), None)

def find_startswith(prefix):
    return next((i for i, m in enumerate(display_models) if m.startswith(prefix)), None)

# 1. IMD first
imd_idx = find_index("IMD")
if imd_idx is not None:
    plot_order_display.append("IMD")
    plot_order_data.append(data_arrays[imd_idx])

# 2. M3 (which is the renamed MME) second
m3_from_mme_idx = find_index("M3")  # This will catch the one we renamed above
if m3_from_mme_idx is not None and (imd_idx is None or m3_from_mme_idx != imd_idx):
    plot_order_display.append("M3")
    plot_order_data.append(data_arrays[m3_from_mme_idx])

# 3. Any other model starting with M3 (e.g., M3NA, M3something) third
other_m3_idx = find_startswith("M3")
if other_m3_idx is not None and other_m3_idx != m3_from_mme_idx and other_m3_idx != imd_idx:
    plot_order_display.append(display_models[other_m3_idx])
    plot_order_data.append(data_arrays[other_m3_idx])

# Remaining models
added_indices = {imd_idx, m3_from_mme_idx, other_m3_idx}
remaining_indices = [i for i in range(len(display_models)) if i not in added_indices or added_indices == {None}]

remaining_display = [display_models[i] for i in remaining_indices if i < len(display_models)]
remaining_data = [data_arrays[i] for i in remaining_indices if i < len(data_arrays)]

sorted_remaining = sorted(zip(remaining_display, remaining_data))
for disp, dat in sorted_remaining:
    plot_order_display.append(disp)
    plot_order_data.append(dat)

print(f"Final plot order: {plot_order_display}")

# ===============================
# PLOT SETUP & PLOTTING
# ===============================
nrows, ncols = 6, 5
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, 24),
                         subplot_kw={"projection": ccrs.PlateCarree()})
axes = axes.flatten()

india_shapes = None
if os.path.exists(shapefile_path):
    try:
        shp_reader = shpreader.Reader(shapefile_path)
        india_shapes = list(shp_reader.geometries())
    except Exception as e:
        print(f"Warning: Could not read shapefile: {e}")

levels = np.linspace(vmin, vmax, 16)
contourfs = []

for idx, (data, model_name) in enumerate(zip(plot_order_data, plot_order_display)):
    ax = axes[idx]
    
    plot = ax.contourf(data["lon"], data["lat"], data,
                       levels=levels, cmap="Spectral_r", extend='both',
                       transform=ccrs.PlateCarree())
    contourfs.append(plot)
    
    if india_shapes:
        ax.add_geometries(india_shapes, ccrs.PlateCarree(),
                          edgecolor="black", facecolor="none", linewidth=1.5)
    
    # Model name in top-right — this is where "M3" will appear in a2
    ax.text(0.95, 0.95, model_name, transform=ax.transAxes,
            fontsize=16, fontweight="bold", ha="right", va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey", boxstyle="square,pad=0.3"))
    
    # Subplot label: a1, a2, a3, ..., f5
    row = idx // ncols
    col = idx % ncols
    label = f"{chr(97 + row)}{col + 1}"
    ax.text(0.05, 0.95, label, transform=ax.transAxes,
            fontsize=18, fontweight="bold", ha="left", va="top",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="grey", boxstyle="square,pad=0.3"))
    
    ax.set_extent([67.5, 97.5, 7.5, 37.5], crs=ccrs.PlateCarree())
    ax.set_xticks([])
    ax.set_yticks([])

# Hide unused panels
for idx in range(len(plot_order_data), len(axes)):
    axes[idx].set_visible(False)

# Colorbar
cbar_ax = fig.add_axes([0.15, 0.03, 0.7, 0.02])
cbar = fig.colorbar(contourfs[0], cax=cbar_ax, orientation="horizontal")
cbar.set_label("Consecutive Dry Days (CDD > 3 days)", fontsize=16, fontweight="bold")
cbar.set_ticks(np.arange(vmin, vmax + 3, 3))
for label in cbar.ax.get_xticklabels():
    label.set_fontsize(16)
    label.set_fontweight("bold")

plt.subplots_adjust(left=0.05, right=0.93, top=0.95, bottom=0.08, wspace=0.0, hspace=0.0)

plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Plot saved as {output_file}")