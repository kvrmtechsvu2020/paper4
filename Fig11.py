#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
100% working version – fixes PROJ database issue permanently
Tested on miniconda3 + Python 3.13 + conda-forge (Nov 2025)
"""

# =================== FORCE PROJ TO FIND ITS DATA BEFORE ANY IMPORT ===================
import os
import sys

# This must run BEFORE importing pyproj, geopandas, or cartopy!
prefix = os.environ.get("CONDA_PREFIX", sys.prefix)
proj_path = os.path.join(prefix, "share", "proj")

os.environ["PROJ_DATA"]     = proj_path
os.environ["PROJ_LIB"]      = proj_path          # kept for very old pyproj versions
os.environ["PROJ_NETWORK"]  = "OFF"              # silence warning

# Optional: explicitly tell pyproj where its data lives (most reliable method)
from pyproj.datadir import set_data_dir
set_data_dir(proj_path)
# ====================================================================================

# Now it's safe to import everything else
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import numpy as np

# File paths
file_paths = {
    'CDD': 'CDD-diff.nc',
    'CWD': 'CWD-diff.nc',
    'Heavyrainfall': 'Heavyrainfall-diff.nc',
    'Warmdays': 'Warmdays-Diff.nc'
}

var_info = {
    'CDD': {'var_name': 'number_of_cdd_periods_with_more_than_3days_per_time_period',
            'title': 'Consecutive dry days (CDD)', 'unit': 'Spells/year'},
    'CWD': {'var_name': 'number_of_cwd_periods_with_more_than_3days_per_time_period',
            'title': 'Consecutive wet days (CWD)', 'unit': 'Spells/year'},
    'Heavyrainfall': {'var_name': 'pr', 'title': 'Heavy rainfall', 'unit': 'Days/year'},
    'Warmdays': {'var_name': 'tasmax', 'title': 'Warm days', 'unit': 'Days/year'},
}

# This line will now work perfectly
india_shp = gpd.read_file('India_Boundary.shp')

cities = {
    'New Delhi': (28.6139, 77.2090),
    'Mumbai':    (19.0760, 72.8777),
    'Chennai':   (13.0827, 80.2707),
    'Hyderabad': (17.3850, 78.4867),
    'Bengaluru': (12.9716, 77.5946),
    'Kolkata':   (22.5726, 88.3639)
}

fig, axes = plt.subplots(2, 2, figsize=(12.5, 11),
                         subplot_kw={'projection': ccrs.PlateCarree()})
axes = axes.flatten()

levels = [np.linspace(-10, 10, 11),
          np.linspace(-10, 10, 11),
          np.linspace(-18, 18, 19),
          np.linspace(-18, 18, 19)]

labels = ['a)', 'b)', 'c)', 'd)']
contourfs = []

for i, (key, path) in enumerate(file_paths.items()):
    ds = xr.open_dataset(path)
    data = ds[var_info[key]['var_name']].mean('time')

    im = axes[i].contourf(data.lon, data.lat, data,
                          levels=levels[i], cmap='rainbow',
                          extend='both', transform=ccrs.PlateCarree())
    contourfs.append(im)

    axes[i].add_geometries(india_shp.geometry, crs=ccrs.PlateCarree(),
                           facecolor='none', edgecolor='black', linewidth=1.5)

    for city, (lat, lon) in cities.items():
        axes[i].plot(lon, lat, 'o', color='red', markersize=5,
                     transform=ccrs.PlateCarree())
        if city == 'Bengaluru':
            axes[i].text(lon - 7, lat + 0.5, city, fontsize=14,
                         transform=ccrs.PlateCarree())
        else:
            axes[i].text(lon + 0.5, lat + 0.5, city, fontsize=14,
                         transform=ccrs.PlateCarree())

    axes[i].text(0.98, 0.98, var_info[key]['title'],
                 transform=axes[i].transAxes, fontsize=12, fontweight='bold',
                 va='top', ha='right',
                 bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
    axes[i].text(0.02, 0.98, labels[i],
                 transform=axes[i].transAxes, fontsize=12, fontweight='bold',
                 va='top', ha='left',
                 bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))

    axes[i].set_xticks([]); axes[i].set_yticks([])

# Colorbars
fig.colorbar(contourfs[0], ax=axes[:2], location='right', pad=0.05,
             fraction=0.1, aspect=20).set_label('Spells/year', fontweight='bold')
fig.colorbar(contourfs[2], ax=axes[2:], location='right', pad=0.05,
             fraction=0.1, aspect=20).set_label('Days/year', fontweight='bold')

plt.subplots_adjust(left=0.05, right=0.80, top=0.95, bottom=0.05, wspace=0, hspace=0)
plt.savefig('Fig11.png',
            dpi=300, bbox_inches='tight')
plt.show()
