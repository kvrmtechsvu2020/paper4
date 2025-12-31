#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 27 16:05:51 2025

@author: venkat
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
import pandas as pd
import pymannkendall as mk
from matplotlib.gridspec import GridSpec

# Plot settings
plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.close('all') # Close any previous plots

# Load shapefile for India's boundary
shapefile_path = 'India_Boundary.shp'
gdf = gpd.read_file(shapefile_path)

# Load datasets (using dummy data for demonstration if files are not available)
try:
    era5_ds = xr.open_dataset('ERA5-Anom-Tmean.nc')
    era5_data = era5_ds['t2m']
except FileNotFoundError:
    print("ERA5-Anom-Tmean.nc not found, creating dummy data.")
    era5_data = xr.DataArray(np.random.rand(1, 10, 20) * 4 - 2,
                             coords={'time': pd.to_datetime(['2025-01-01']),
                                     'lat': np.linspace(5, 35, 10),
                                     'lon': np.linspace(65, 100, 20)},
                             dims=['time', 'lat', 'lon'])
    era5_data = era5_data.isel(time=0) # Select a single time slice for plotting

try:
    imd_ds = xr.open_dataset('Anom-Tmean.nc')
    imd_data = imd_ds['t'].isel(time=0) # Single time slice for IMD map
except FileNotFoundError:
    print("Anom-Tmean.nc not found, creating dummy data.")
    imd_data = xr.DataArray(np.random.rand(10, 20) * 4 - 2,
                            coords={'lat': np.linspace(5, 35, 10),
                                    'lon': np.linspace(65, 100, 20)},
                            dims=['lat', 'lon'])

try:
    era5_reg_ds = xr.open_dataset('ERA5-Anom-Tmean-reg.nc')
    era5_reg = era5_reg_ds['t2m']
except FileNotFoundError:
    print("ERA5-Anom-Tmean-reg.nc not found, creating dummy data.")
    era5_reg = xr.DataArray(np.random.rand(5, 10, 20) * 4 - 2,
                            coords={'time': pd.to_datetime(['2020-01-01', '2021-01-01', '2022-01-01', '2023-01-01', '2024-01-01']),
                                    'lat': np.linspace(5, 35, 10),
                                    'lon': np.linspace(65, 100, 20)},
                            dims=['time', 'lat', 'lon'])

# Align datasets for bias calculation
imd_full = imd_ds['t'] if 'imd_ds' in locals() else xr.DataArray(np.random.rand(5, 10, 20),
                                                                 coords={'time': pd.to_datetime(['2020-01-01', '2021-01-01', '2022-01-01', '2023-01-01', '2024-01-01']),
                                                                         'lat': np.linspace(5, 35, 10),
                                                                         'lon': np.linspace(65, 100, 20)},
                                                                 dims=['time', 'lat', 'lon'])

era5_reg, imd_full = xr.align(era5_reg, imd_full)
era5_masked = era5_reg.where(~np.isnan(imd_full))
bias = (era5_masked - imd_full).mean(dim='time', skipna=True)

# Prepare coordinate grid for pcolormesh
lon = bias['lon'].values
lat = bias['lat'].values
lon2d, lat2d = np.meshgrid(lon, lat)
bias_vals = np.squeeze(bias.values) # Ensure shape is (lat, lon)
imd_temp = imd_data.values
lon_imd = imd_data['lon'].values
lat_imd = imd_data['lat'].values
lon2d_imd, lat2d_imd = np.meshgrid(lon_imd, lat_imd)

# Load time series Excel data (using dummy data if file not available)
try:
    df = pd.read_excel("IMD-ERA5-Ano.xlsx")
except FileNotFoundError:
    print("IMD-ERA5-Ano.xlsx not found, creating dummy data.")
    years = np.arange(1980, 2025)
    df = pd.DataFrame({
        'Year': years,
        'ERA5': np.random.rand(len(years)) * 0.5 - 0.25 + np.linspace(-0.1, 0.3, len(years)),
        'IMD': np.random.rand(len(years)) * 0.5 - 0.25 + np.linspace(0, 0.4, len(years))
    })

df['Year'] = pd.to_datetime(df['Year'], format='%Y')
df['Year_Num'] = df['Year'].dt.year

# Trend analysis
era5_mk = mk.original_test(df['ERA5'])
imd_mk = mk.original_test(df['IMD'])
era5_slope_result = mk.sens_slope(df['ERA5'])
imd_slope_result = mk.sens_slope(df['IMD'])
era5_slope_decade = era5_slope_result.slope * 10
imd_slope_decade = imd_slope_result.slope * 10
x = df['Year_Num']
era5_trend = era5_slope_result.intercept + era5_slope_result.slope * x
imd_trend = imd_slope_result.intercept + imd_slope_result.slope * x

# Binomial filter smoothing
binomial_weights = np.array([1, 8, 28, 56, 70, 56, 28, 8, 1], dtype=float)
binomial_weights /= binomial_weights.sum()
df['ERA5_Smooth'] = np.convolve(df['ERA5'], binomial_weights, mode='same')
df['IMD_Smooth'] = np.convolve(df['IMD'], binomial_weights, mode='same')

# Create combined figure
# Modified width_ratios to control plot widths: ERA5 (2), IMD (1), Bias (1) - making ERA5 wider
# Adjusted height_ratios to ensure balanced height for first row
fig = plt.figure(figsize=(18, 12), constrained_layout=True)
gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.2], width_ratios=[2, 1, 1], wspace=0.0, hspace=0.15)

# -------- Top Row: Spatial Maps --------
# ERA5 map
ax1 = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
p1 = era5_data.plot(ax=ax1, transform=ccrs.PlateCarree(), cmap='coolwarm', add_colorbar=False, vmin=-2, vmax=2)
india_shape = ShapelyFeature(Reader(shapefile_path).geometries(), ccrs.PlateCarree(), edgecolor='black', facecolor='none', linewidth=1.5)
ax1.add_feature(india_shape)
ax1.coastlines()
ax1.add_feature(cfeature.BORDERS, linestyle=':')
ax1.set_title('ERA5 Temperature Anomaly', fontsize=14, fontweight='bold')
ax1.set_xlabel('Longitude (°E)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Latitude (°N)', fontsize=12, fontweight='bold')
gl = ax1.gridlines(draw_labels=True, linestyle='--', color='gray', alpha=0.5)
gl.top_labels = False
gl.right_labels = False
gl.xlabel_style = {'size': 10, 'weight': 'bold'}
gl.ylabel_style = {'size': 10, 'weight': 'bold'}
ax1.text(0.01, 0.99, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

# IMD map
ax2 = fig.add_subplot(gs[0, 1])
c = ax2.pcolormesh(lon2d_imd, lat2d_imd, imd_temp, cmap='coolwarm', shading='auto', vmin=-2, vmax=2)
gdf.boundary.plot(ax=ax2, edgecolor='black', linewidth=1.5)
ax2.set_title('IMD Temperature Anomaly', fontsize=14, fontweight='bold')
ax2.set_xlabel('Longitude (°E)', fontsize=12, fontweight='bold')
ax2.grid(True, linestyle='--', color='gray', alpha=0.5)
ax2.set_xticks(np.arange(np.floor(lon_imd.min()), np.ceil(lon_imd.max()) + 1, 5))
ax2.set_yticks(np.arange(np.floor(lat_imd.min()), np.ceil(lat_imd.max()) + 1, 5))
ax2.tick_params(axis='both', labelsize=10)
for label in ax2.get_xticklabels() + ax2.get_yticklabels():
    label.set_fontweight('bold')
ax2.set_aspect(1) # Adjusted to maintain consistent proportions
ax2.text(0.01, 0.99, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

# Bias map
ax3 = fig.add_subplot(gs[0, 2])
pcm = ax3.pcolormesh(lon2d, lat2d, bias_vals, cmap='coolwarm', vmin=-2, vmax=2, shading='auto')
gdf.boundary.plot(ax=ax3, edgecolor='black', linewidth=1.5)
ax3.set_title('Mean Bias (ERA5 - IMD)', fontsize=14, fontweight='bold')
ax3.set_xlabel('Longitude (°E)', fontsize=12, fontweight='bold')
ax3.grid(True, linestyle='--', color='gray', alpha=0.5)
ax3.set_xticks(np.arange(np.floor(lon.min()), np.ceil(lon.max()) + 1, 5))
ax3.set_yticks(np.arange(np.floor(lat.min()), np.ceil(lat.max()) + 1, 5))
ax3.tick_params(axis='both', labelsize=10)
for label in ax3.get_xticklabels() + ax3.get_yticklabels():
    label.set_fontweight('bold')
ax3.set_aspect(1) # Adjusted to match ax2 for consistency
ax3.text(0.01, 0.99, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

# Common Vertical Colorbar for all three top maps
cbar_common = fig.colorbar(p1, ax=[ax1, ax2, ax3], orientation='vertical', pad=0.02, fraction=0.04)
cbar_common.set_label('Temperature Anomaly / Bias (°C)', fontsize=12, fontweight='bold')
cbar_common.ax.tick_params(labelsize=10)
for label in cbar_common.ax.get_yticklabels():
    label.set_fontweight('bold')

# Bottom Row: Time Series
ax4 = fig.add_subplot(gs[1, :])
ax4.bar(df['Year'], df['ERA5'], color='red', width=200, alpha=0.8, label='ERA5')
ax4.plot(df['Year'], era5_trend, color='red', linewidth=2, label=f'Trend: {era5_slope_decade:.2f} °C/dec (p={era5_mk.p:.3f})')
ax4.plot(df['Year'], df['ERA5_Smooth'], color='red', linewidth=2, linestyle='solid')
ax4.bar(df['Year'], df['IMD'], color='black', width=100, label='IMD')
ax4.plot(df['Year'], imd_trend, color='black', linewidth=2, label=f'Trend: {imd_slope_decade:.2f} °C/dec (p={imd_mk.p:.3f})')
ax4.plot(df['Year'], df['IMD_Smooth'], color='black', linewidth=2, linestyle='solid')
ax4.set_xlabel('Year', fontsize=12, fontweight='bold')
ax4.set_ylabel('Anomaly (°C)', fontsize=12, fontweight='bold')
ax4.set_ylim(-1, 1)
ax4.grid(True, linestyle='--', alpha=0.5)
leg = ax4.legend(loc='upper center', fontsize='medium', frameon=False, ncol=2)
for text in leg.get_texts():
    text.set_fontweight('bold')
ax4.tick_params(axis='both', labelsize=10)
for label in ax4.get_xticklabels() + ax4.get_yticklabels():
    label.set_fontweight('bold')
ax4.text(0.01, 0.98, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

# Save the plot
plt.savefig("Fig1-final.png", dpi=400, bbox_inches='tight')