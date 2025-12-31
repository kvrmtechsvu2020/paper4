#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rainfall Trends (Sen's Slope) - IMD, MME + CMIP6 models
Zero gaps, bold labels at top, bold colorbar ticks, black borders
Watermelon colormap (red-white-green)
"""
import numpy as np
from scipy.io import netcdf
import matplotlib.pyplot as plt
from scipy.stats import norm
import geopandas as gpd
import glob
from matplotlib.colors import LinearSegmentedColormap
from multiprocessing import Pool
# ------------------------- Functions -------------------------
def mann_kendall(data):
    n = len(data)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(data[j] - data[i])
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if var_s == 0: return 1.0
    z = (s - 1)/np.sqrt(var_s) if s > 0 else (s + 1)/np.sqrt(var_s) if s < 0 else 0
    p = 2 * norm.sf(abs(z))
    return p
def sens_slope(data):
    n = len(data)
    slopes = [(data[j]-data[i])/(j-i) for i in range(n) for j in range(i+1,n)]
    return np.nan if not slopes else np.median(slopes)
def compute_grid_point(args):
    i, j, data_annual = args
    series = data_annual[:, i, j]
    if np.ma.is_masked(series) or np.any(np.isnan(series)):
        return i, j, np.nan, np.nan
    return i, j, sens_slope(series), mann_kendall(series)
def compute_trends(file_path, var_name):
    nc_file = netcdf.netcdf_file(file_path)
    var = nc_file.variables[var_name]
    data = var[:]
    fill_value = getattr(var, '_FillValue', np.nan)
    data = np.ma.masked_values(data, fill_value) if not np.isnan(fill_value) else np.ma.masked_invalid(data)
   
    lons = nc_file.variables['lon'][:]
    lats = nc_file.variables['lat'][:]
   
    n_years = data.shape[0] // 12
    data_annual = data[:n_years*12].reshape(n_years, 12, len(lats), len(lons)).sum(axis=1) # Total annual rain
   
    slopes = np.full((len(lats), len(lons)), np.nan)
    pvalues = np.full((len(lats), len(lons)), np.nan)
   
    tasks = [(i, j, data_annual) for i in range(len(lats)) for j in range(len(lons))]
    with Pool(processes=8) as pool:
        results = pool.map(compute_grid_point, tasks)
   
    for i, j, slope, pval in results:
        slopes[i, j] = slope
        pvalues[i, j] = pval
   
    nc_file.close()
    return lats, lons, slopes, pvalues
# ------------------------- Setup -------------------------
shapefile_path = 'India_Boundary.shp'
india_boundary = gpd.read_file(shapefile_path)
selected_models = [
    "ACCESS-CM2", "AWI-CM-1-1-MR", "BCC-CSM2-MR", "CAMS-CSM1-0", "CanESM5-CanOE",
    "CMCC-CM2-SR5", "CMCC-ESM2", "CNRM-CM6-1", "CNRM-CM6-1-HR", "CNRM-ESM2-1",
    "EC-Earth3-CC", "FGOALS-f3-L", "FGOALS-g3", "FIO-ESM-2-0", "GFDL-ESM4",
    "HadGEM3-GC31-LL", "IITM-ESM", "INM-CM4-8", "INM-CM5-0", "IPSL-CM6A-LR",
    "KACE-1-0-G", "MCM-UA-1-0", "MIROC6", "MIROC-ES2L", "MPI-ESM1-2-LR",
    "MRI-ESM2-0", "NESM3", "NorESM2-MM", "TaiESM1", "UKESM1-0-LL"
]
# Watermelon colormap: Red → White → Green
colors = ['#FF0000', '#FFFFFF', '#008000']
cmap = LinearSegmentedColormap.from_list('watermelon', colors)
# Figure setup: ZERO spacing
nrows, ncols = 6, 6
fig, axs = plt.subplots(nrows, ncols, figsize=(28, 30),
                        gridspec_kw={'wspace': 0, 'hspace': 0})
axs = axs.flatten()
vmin, vmax = -2.5, 2.5
levels = np.linspace(vmin, vmax, 21)
# ------------------------- Styling Function (Bold + Boxes) -------------------------
def add_labels_and_border(ax, idx, model_name):
    # Black border around each panel
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2.0)
    # Panel label: a1, a2, b1... (top-left)
    row = idx // ncols
    col = idx % ncols
    label = f"{chr(97 + row)}{col + 1}"
    ax.text(0.05, 0.95, label, transform=ax.transAxes,
            fontsize=20, fontweight='bold', ha='left', va='top',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='square,pad=0.5'))
    # Model name (top-right)
    ax.text(0.95, 0.95, model_name, transform=ax.transAxes,
            fontsize=16, fontweight='bold', ha='right', va='top',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='square,pad=0.5'))
# ------------------------- Plotting -------------------------
# IMD
lats, lons, slopes, pvalues = compute_trends('IMD_RF_2015-2024_monmean.nc', 'rf')
lon2d, lat2d = np.meshgrid(lons, lats)
ax = axs[0]
pc = ax.contourf(lon2d, lat2d, slopes, levels=levels, cmap=cmap, extend='both')
india_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2)
sig_i, sig_j = np.where(pvalues < 0.1)
ax.scatter(lons[sig_j], lats[sig_i], s=7, color='black', marker='.', alpha=0.9)
add_labels_and_border(ax, 0, "IMD")
ax.set_xlim(66.5, 100); ax.set_ylim(6.5, 38.5)
ax.set_xticks([]); ax.set_yticks([])
# MME → changed to M3 in the label (second panel, a2)
lats, lons, slopes, pvalues = compute_trends('MME.nc', 'pr')
lon2d, lat2d = np.meshgrid(lons, lats)
ax = axs[1]
pc = ax.contourf(lon2d, lat2d, slopes, levels=levels, cmap=cmap, extend='both')
india_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2)
sig_i, sig_j = np.where(pvalues < 0.1)
ax.scatter(lons[sig_j], lats[sig_i], s=7, color='black', marker='.', alpha=0.9)
add_labels_and_border(ax, 1, "M3")  # ← Changed from "MME" to "M3"
ax.set_xlim(66.5, 100); ax.set_ylim(6.5, 38.5)
ax.set_xticks([]); ax.set_yticks([])
# CMIP6 Models
for idx, model_name in enumerate(selected_models):
    subplot_idx = idx + 2
    if subplot_idx >= len(axs): break
   
    file_pattern = f"maskpr_Amon_{model_name}_*.nc"
    file_list = glob.glob(file_pattern)
    if not file_list:
        print(f"File not found: {model_name}")
        continue
   
    file_path = file_list[0]
    lats, lons, slopes, pvalues = compute_trends(file_path, 'pr')
    lon2d, lat2d = np.meshgrid(lons, lats)
   
    ax = axs[subplot_idx]
    ax.contourf(lon2d, lat2d, slopes, levels=levels, cmap=cmap, extend='both')
    india_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2)
    sig_i, sig_j = np.where(pvalues < 0.1)
    ax.scatter(lons[sig_j], lats[sig_i], s=7, color='black', marker='.', alpha=0.9)
    add_labels_and_border(ax, subplot_idx, model_name)
    ax.set_xlim(66.5, 100); ax.set_ylim(6.5, 38.5)
    ax.set_xticks([]); ax.set_yticks([])
# Remove unused subplots
for j in range(len(selected_models) + 2, len(axs)):
    fig.delaxes(axs[j])
# ------------------------- Colorbar with BOLD ticks -------------------------
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
cbar = fig.colorbar(pc, cax=cbar_ax, extend='both')
cbar.set_label("Sen's Slope (mm/year)", fontsize=18, fontweight='bold')
cbar.ax.tick_params(labelsize=16, width=2, length=8)
for label in cbar.ax.get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(16)
for spine in cbar_ax.spines.values():
    spine.set_linewidth(1.8)
# ------------------------- Save -------------------------
plt.savefig('Fig13.png',
            dpi=300, bbox_inches='tight', facecolor='white')
plt.show()
print("Rainfall trend figure saved successfully with zero gaps and bold text!")