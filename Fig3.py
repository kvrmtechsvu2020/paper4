#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep  8 23:54:48 2025

@author: venkat
"""

import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import numpy as np
import matplotlib.gridspec as gridspec

# Input files
model_files = [
    "Bias_Temp_Temp_anomaly_ACCESS-CM2.nc",
    "Bias_Temp_Temp_anomaly_AWI-CM-1-1-MR.nc",
    "Bias_Temp_Temp_anomaly_BCC-CSM2-MR.nc",
    "Bias_Temp_Temp_anomaly_CAMS-CSM1-0.nc",
    "Bias_Temp_Temp_anomaly_CanESM5-CanOE.nc",
    "Bias_Temp_Temp_anomaly_CMCC-CM2-SR5.nc",
    "Bias_Temp_Temp_anomaly_CMCC-ESM2.nc",
    "Bias_Temp_Temp_anomaly_CNRM-CM6-1.nc",
    "Bias_Temp_Temp_anomaly_CNRM-CM6-1-HR.nc",
    "Bias_Temp_Temp_anomaly_CNRM-ESM2-1.nc",
    "Bias_Temp_Temp_anomaly_EC-Earth3-CC.nc",
    "Bias_Temp_Temp_anomaly_FGOALS-f3-L.nc",
    "Bias_Temp_Temp_anomaly_FGOALS-g3.nc",
    "Bias_Temp_Temp_anomaly_FIO-ESM-2-0.nc",
    "Bias_Temp_Temp_anomaly_GFDL-ESM4.nc",
    "Bias_Temp_Temp_anomaly_HadGEM3-GC31-LL.nc",
    "Bias_Temp_Temp_anomaly_IITM-ESM.nc",
    "Bias_Temp_Temp_anomaly_INM-CM4-8.nc",
    "Bias_Temp_Temp_anomaly_INM-CM5-0.nc",
    "Bias_Temp_Temp_anomaly_IPSL-CM6A-LR.nc",
    "Bias_Temp_Temp_anomaly_KACE-1-0-G.nc",
    "Bias_Temp_Temp_anomaly_MCM-UA-1-0.nc",
    "Bias_Temp_Temp_anomaly_MIROC6.nc",
    "Bias_Temp_Temp_anomaly_MIROC-ES2L.nc",
    "Bias_Temp_Temp_anomaly_MPI-ESM1-2-LR.nc",
    "Bias_Temp_Temp_anomaly_MRI-ESM2-0.nc",
    "Bias_Temp_Temp_anomaly_NESM3.nc",
    "Bias_Temp_Temp_anomaly_NorESM2-MM.nc",
    "Bias_Temp_Temp_anomaly_TaiESM1.nc",
    "Bias_Temp_Temp_anomaly_UKESM1-0-LL.nc",
]

# India shapefile
india_shp = gpd.read_file("India_Boundary.shp")

# Domain limits
min_lat, max_lat = 5, 40
min_lon, max_lon = 65, 100

# Subplot grid (30 models → 5x6 grid)
rows, cols = 5, 6
total_plots = rows * cols

# Figure setup using GridSpec (no gaps between plots)
fig = plt.figure(figsize=(20, 18))
gs = gridspec.GridSpec(rows, cols, figure=fig, wspace=0.0, hspace=0.0)
axes = [fig.add_subplot(gs[i], projection=ccrs.PlateCarree()) for i in range(total_plots)]

contourfs = []

# Font sizes
subplot_id_font = 14
model_name_font = 12
cbar_label_font = 14
cbar_tick_font = 12

# Loop through models
for idx, model_file in enumerate(model_files[:total_plots]):
    try:
        ds = xr.open_dataset(model_file)
        model_clim = ds["tas"].mean(dim="time") if "time" in ds["tas"].dims else ds["tas"]

        # Bias (already computed in input files)
        bias = model_clim

        ax = axes[idx]
        im = ax.contourf(
            bias.lon, bias.lat, bias,
            levels=np.arange(-2, 2.1, 0.5),  # -2 to 2 with 0.5 increment
            cmap="bwr", extend="both", transform=ccrs.PlateCarree()
        )
        contourfs.append(im)

        # India shapefile only
        india_shp.boundary.plot(ax=ax, color="black", linewidth=0.5,
                                transform=ccrs.PlateCarree())

        # Subplot ID
        row_letter = chr(97 + idx // cols)
        col_number = (idx % cols) + 1
        subplot_id = f"{row_letter}{col_number}"
        ax.text(0.02, 0.98, subplot_id, transform=ax.transAxes,
                fontsize=subplot_id_font, fontweight="bold", va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.3"))

        # Model name (extracted after "anomaly")
        model_name = model_file.split("anomaly_")[1].replace(".nc", "")
        ax.text(0.98, 0.98, model_name, transform=ax.transAxes,
                fontsize=model_name_font, fontweight="bold", va="top", ha="right",
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.3"))

        # Formatting
        ax.set_extent([min_lon, max_lon, min_lat, max_lat], crs=ccrs.PlateCarree())
        ax.set_xticks([])
        ax.set_yticks([])

        ds.close()

    except Exception as e:
        print(f"Error processing {model_file}: {e}")
        continue

# Remove extra empty subplots if any
for i in range(len(model_files), total_plots):
    fig.delaxes(axes[i])

# Common colorbar (shrink to 80%), only if contourfs is not empty
if contourfs:
    cbar = fig.colorbar(
        contourfs[0], ax=axes, orientation="vertical",
        fraction=0.02, pad=0.01, aspect=40, shrink=0.8,
        ticks=np.arange(-2, 2.1, 0.5)  # -2 to 2 with 0.5 increment
    )
    cbar.set_label("Temperature Bias (°C)", fontsize=cbar_label_font, fontweight="bold")
    cbar.ax.tick_params(labelsize=cbar_tick_font)
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x) if x.is_integer() else x:.1f}"))  # Remove decimals for integer values
else:
    print("No contour plots generated; skipping colorbar.")

# Save figure with lower DPI and explicit close
plt.savefig("Fig3.png", dpi=300, bbox_inches="tight")
plt.close(fig)  # Explicitly close the figure to free memory