#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 16:03:22 2025

@author: venkat
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Precipitation Bias Multi-Model Plot - SMOOTH VERSION with cmocean.balance_r
Smooth contourf plots + modern diverging colormap
"""
import os
import glob
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
# import cmocean  # Uncomment if switching to cmocean.cm.balance_r

# List of model files
model_files = [
    "Bias_Pr_anomaly_ACCESS-CM2.nc",
    "Bias_Pr_anomaly_HadGEM3-GC31-LL.nc",
    "Bias_Pr_anomaly_AWI-CM-1-1-MR.nc",
    "Bias_Pr_anomaly_BCC-CSM2-MR.nc",
    "Bias_Pr_anomaly_CAMS-CSM1-0.nc",
    "Bias_Pr_anomaly_CanESM5-CanOE.nc",
    "Bias_Pr_anomaly_CMCC-CM2-SR5.nc",
    "Bias_Pr_anomaly_CMCC-ESM2.nc",
    "Bias_Pr_anomaly_CNRM-CM6-1-HR.nc",
    "Bias_Pr_anomaly_CNRM-CM6-1.nc",
    "Bias_Pr_anomaly_CNRM-ESM2-1.nc",
    "Bias_Pr_anomaly_EC-Earth3-CC.nc",
    "Bias_Pr_anomaly_FGOALS-f3-L.nc",
    "Bias_Pr_anomaly_FGOALS-g3.nc",
    "Bias_Pr_anomaly_FIO-ESM-2-0.nc",
    "Bias_Pr_anomaly_GFDL-ESM4.nc",
    "Bias_Pr_anomaly_IITM-ESM.nc",
    "Bias_Pr_anomaly_INM-CM4-8.nc",
    "Bias_Pr_anomaly_INM-CM5-0.nc",
    "Bias_Pr_anomaly_IPSL-CM6A-LR.nc",
    "Bias_Pr_anomaly_KACE-1-0-G.nc",
    "Bias_Pr_anomaly_MCM-UA-1-0.nc",
    "Bias_Pr_anomaly_MIROC6.nc",
    "Bias_Pr_anomaly_MIROC-ES2L.nc",
    "Bias_Pr_anomaly_MPI-ESM1-2-LR.nc",
    "Bias_Pr_anomaly_MRI-ESM2-0.nc",
    "Bias_Pr_anomaly_NESM3.nc",
    "Bias_Pr_anomaly_NorESM2-MM.nc",
    "Bias_Pr_anomaly_TaiESM1.nc",
    "Bias_Pr_anomaly_UKESM1-0-LL.nc"
]

# Load India boundary
india_boundary = gpd.read_file("India_Boundary.shp")

# Figure setup
n_rows = 5
n_cols = 6
fig, axes = plt.subplots(n_rows, n_cols, figsize=(24, 21),
                         subplot_kw={'projection': ccrs.PlateCarree()})
axes = axes.flatten()

# Indian region bounds
lat_bounds = [7, 38]
lon_bounds = [66, 98]

# Colormap: bwr (blue-white-red diverging)
cmap = "bwr"  # If you prefer cmocean: cmap = cmocean.cm.balance_r
vmin, vmax = -2, 2
levels = np.linspace(-2, 2, 51)  # Smooth fill, adjusted to new scale

cs = None

for idx, file in enumerate(model_files):
    ds = xr.open_dataset(file)
    data = ds['pr']
    # Reduce to 2D
    if 'time' in data.dims:
        data = data.mean(dim='time', skipna=True)
    data = data.squeeze()
    data_india = data.sel(lat=slice(*lat_bounds), lon=slice(*lon_bounds))
    
    ax = axes[idx]
    model_name = file.split('_')[-1].split('.')[0]
    
    # Smooth filled contours
    cs_temp = ax.contourf(data_india.lon, data_india.lat, data_india,
                          levels=levels, cmap=cmap, vmin=vmin, vmax=vmax,
                          extend='both', transform=ccrs.PlateCarree())
    if cs is None:
        cs = cs_temp
    
    # Optional thin contour lines
    ax.contour(data_india.lon, data_india.lat, data_india,
               levels=levels[::10], colors='k', linewidths=0.3, alpha=0.5,
               transform=ccrs.PlateCarree())
    
    # India boundary and coastlines
    india_boundary.plot(ax=ax, facecolor='none', edgecolor='black', linewidth=0.5)
    ax.coastlines()
    
    # Model name top-right
    ax.text(0.98, 0.98, model_name, transform=ax.transAxes,
            ha='right', va='top', fontsize=10, fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    ax.set_extent([lon_bounds[0], lon_bounds[1], lat_bounds[0], lat_bounds[1]])

# Remove unused subplots
for idx in range(len(model_files), len(axes)):
    fig.delaxes(axes[idx])

# Zero gaps
plt.subplots_adjust(wspace=0, hspace=0)

# Colorbar
cbar = plt.colorbar(cs, ax=axes, orientation='vertical', pad=0.02, fraction=0.03,
                    extend='both')
cbar.set_label('Precipitation Bias (mm/day)', fontsize=14, fontweight='bold')
cbar.set_ticks(np.arange(-2, 3, 1))  # Ticks at -2, -1, 0, 1, 2
cbar.ax.tick_params(labelsize=12)

# Bold tick labels
for label in cbar.ax.get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(12)

# Title
fig.suptitle('Precipitation anomalies differences (2015-2024)',
             fontsize=20, fontweight='bold', y=0.92)

# Save
plt.savefig('Fig4.png', dpi=300, bbox_inches='tight')
plt.show()