#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 26 18:10:39 2025

@author: venkat
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UPDATED FINAL CODE: Temperature trends (Sen's Slope)
- Robust black box around EACH subplot (frame forced ON)
- Removes empty subplots automatically
- Top panel labels (a1, a2, ...)
- Matches reference box style exactly
@author: venkat
"""
# =================== FIX PROJ DATABASE ISSUE ===================
import os, sys
prefix = os.environ.get("CONDA_PREFIX", sys.prefix)
proj_path = os.path.join(prefix, "share", "proj")
os.environ["PROJ_DATA"] = proj_path
os.environ["PROJ_LIB"] = proj_path
os.environ["PROJ_NETWORK"] = "OFF"
try:
    from pyproj.datadir import set_data_dir
    set_data_dir(proj_path)
except Exception:
    pass
# ==============================================================
import numpy as np
from scipy.io import netcdf_file
import matplotlib.pyplot as plt
from scipy.stats import norm
import geopandas as gpd
import glob
# ===================== FUNCTIONS =====================
def mann_kendall(data):
    n = len(data)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(data[j] - data[i])
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if var_s == 0:
        return 1.0
    z = (s - 1) / np.sqrt(var_s) if s > 0 else (s + 1) / np.sqrt(var_s) if s < 0 else 0
    return 2 * norm.sf(abs(z))
def sens_slope(data):
    n = len(data)
    slopes = [(data[j] - data[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    return np.nan if not slopes else np.median(slopes)
def compute_trends(file_path, var_name):
    nc = netcdf_file(file_path, mmap=False)
    var = nc.variables[var_name]
    data = var[:].copy()
    fill = getattr(var, '_FillValue', np.nan)
    data = np.ma.masked_values(data, fill) if not np.isnan(fill) else np.ma.masked_invalid(data)
    lons = nc.variables['lon'][:].copy()
    lats = nc.variables['lat'][:].copy()
    n_years = data.shape[0] // 12
    data = data[:n_years * 12].reshape(n_years, 12, len(lats), len(lons)).mean(axis=1)
    slopes = np.full((len(lats), len(lons)), np.nan)
    pvals = np.full((len(lats), len(lons)), np.nan)
    for i in range(len(lats)):
        for j in range(len(lons)):
            ts = data[:, i, j]
            if np.ma.is_masked(ts) or np.any(np.isnan(ts)):
                continue
            slopes[i, j] = sens_slope(ts)
            pvals[i, j] = mann_kendall(ts)
    nc.close()
    return lats, lons, slopes, pvals
# ===================== SETUP =====================
india = gpd.read_file('India_Boundary.shp')
models = [
    "ACCESS-CM2", "AWI-CM-1-1-MR", "BCC-CSM2-MR", "CAMS-CSM1-0",
    "CanESM5-CanOE", "CMCC-CM2-SR5", "CMCC-ESM2", "CNRM-CM6-1",
    "CNRM-CM6-1-HR", "CNRM-ESM2-1", "EC-Earth3-CC", "FGOALS-f3-L",
    "FGOALS-g3", "FIO-ESM-2-0", "GFDL-ESM4", "HadGEM3-GC31-LL",
    "IITM-ESM", "INM-CM4-8", "INM-CM5-0", "IPSL-CM6A-LR",
    "KACE-1-0-G", "MCM-UA-1-0", "MIROC6", "MIROC-ES2L",
    "MPI-ESM1-2-LR", "MRI-ESM2-0", "NESM3", "NorESM2-MM",
    "TaiESM1", "UKESM1-0-LL"
]
nrows, ncols = 6, 6
fig, axs = plt.subplots(nrows, ncols, figsize=(26, 27), gridspec_kw={'wspace': 0, 'hspace': 0})
axs = axs.flatten()
cmap = 'Spectral_r'
levels = np.linspace(-0.05, 0.05, 21)
# ===================== PANEL DECORATOR =====================
def decorate(ax, idx, name):
    ax.set_frame_on(True)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(1.8)
        s.set_color('black')
    r, c = divmod(idx, ncols)
    ax.text(0.05, 0.95, f"{chr(97+r)}{c+1}", transform=ax.transAxes,
            fontsize=18, fontweight='bold', ha='left', va='top',
            bbox=dict(fc='white', ec='black', pad=4))
    ax.text(0.95, 0.95, name, transform=ax.transAxes,
            fontsize=15, fontweight='bold', ha='right', va='top',
            bbox=dict(fc='white', ec='black', pad=4))
    ax.set_xticks([]); ax.set_yticks([])
# ===================== PLOTTING =====================
# IMD
lats, lons, s, p = compute_trends('IMD_MeanT_2014-2024-mon.nc', 't')
X, Y = np.meshgrid(lons, lats)
ax = axs[0]
pc = ax.contourf(X, Y, s, levels=levels, cmap=cmap, extend='both')
india.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2)
i, j = np.where(p < 0.1)
ax.scatter(lons[j], lats[i], s=6, c='black', marker='.', alpha=0.8)
decorate(ax, 0, 'IMD')
ax.set_xlim(66.5, 100); ax.set_ylim(6.5, 38.5)
# MME → changed to M3
lats, lons, s, p = compute_trends('tas_Amon_MME.nc', 'tas')
X, Y = np.meshgrid(lons, lats)
ax = axs[1]
ax.contourf(X, Y, s, levels=levels, cmap=cmap, extend='both')
india.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2)
i, j = np.where(p < 0.1)
ax.scatter(lons[j], lats[i], s=6, c='black', marker='.', alpha=0.8)
decorate(ax, 1, 'M3')  # ← Changed from 'MME' to 'M3'
ax.set_xlim(66.5, 100); ax.set_ylim(6.5, 38.5)
# MODELS
for k, m in enumerate(models):
    idx = k + 2
    if idx >= len(axs): break
    files = glob.glob(f"tas_Amon_{m}_*.nc")
    if not files:
        fig.delaxes(axs[idx]); continue
    lats, lons, s, p = compute_trends(files[0], 'tas')
    X, Y = np.meshgrid(lons, lats)
    ax = axs[idx]
    ax.contourf(X, Y, s, levels=levels, cmap=cmap, extend='both')
    india.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2)
    i, j = np.where(p < 0.1)
    ax.scatter(lons[j], lats[i], s=6, c='black', marker='.', alpha=0.8)
    decorate(ax, idx, m)
    ax.set_xlim(66.5, 100); ax.set_ylim(6.5, 38.5)
# ===================== CLEAN EMPTY AXES =====================
for ax in axs:
    if not ax.collections:
        fig.delaxes(ax)
# ===================== COLORBAR =====================
cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
cbar = fig.colorbar(pc, cax=cax, extend='both')
cbar.set_label("Sen's Slope (°C/year)", fontsize=16, fontweight='bold')
cbar.ax.tick_params(labelsize=15, width=2, length=8)
for t in cbar.ax.get_yticklabels(): t.set_fontweight('bold')
# ===================== SAVE =====================
plt.savefig('Fig12.png', dpi=300, bbox_inches='tight')
plt.show()
print('UPDATED Fig10.png saved successfully')