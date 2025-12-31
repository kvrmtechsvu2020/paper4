#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 29 09:52:28 2025

@author: venkat
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import xarray as xr
import numpy as np
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import os
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# -------------------------------------------------------------
# 1. Statistical Function (unchanged)
# -------------------------------------------------------------
def compute_all_stats(obs, sim, is_rainfall=False):
    if np.all(np.isnan(obs)) or np.all(np.isnan(sim)):
        return (np.nan,) * 6
    mu_obs, mu_sim = np.mean(obs), np.mean(sim)
    sigma_obs, sigma_sim = np.std(obs), np.std(sim)
    if sigma_obs > 0 and sigma_sim > 0:
        r, _ = pearsonr(obs, sim)
    else:
        r = np.nan
    if mu_obs == 0 or sigma_obs == 0 or np.isnan(r):
        kge = np.nan
    else:
        alpha = sigma_sim / sigma_obs
        beta = mu_sim / mu_obs
        kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    rmse = np.sqrt(np.mean((sim - obs)**2))
    scatter_index = rmse / mu_obs if mu_obs != 0 else np.nan
    sd_diff = sigma_sim - sigma_obs
    cv_obs = sigma_obs / mu_obs if abs(mu_obs) > 1e-6 else np.nan
    cv_sim = sigma_sim / mu_sim if abs(mu_sim) > 1e-6 else np.nan
    if is_rainfall:
        cv_obs *= 100
        cv_sim *= 100
    cv_diff = cv_sim - cv_obs
    return kge, rmse, scatter_index, r, sd_diff, cv_diff

# -------------------------------------------------------------
# 2. Grid Loop (unchanged)
# -------------------------------------------------------------
def calculate_grids(obs_data, sim_data, is_rainfall=False):
    nlat, nlon = obs_data.shape[1], obs_data.shape[2]
    stats_arr = [np.full((nlat, nlon), np.nan) for _ in range(6)]
    for i in range(nlat):
        for j in range(nlon):
            stats = compute_all_stats(obs_data[:, i, j], sim_data[:, i, j], is_rainfall)
            for k in range(6):
                stats_arr[k][i, j] = stats[k]
    return stats_arr

# -------------------------------------------------------------
# 3-4. Load data and compute stats
# -------------------------------------------------------------
base_dir = os.getcwd()
shapefile_path = os.path.join(base_dir, 'India_Boundary.shp')
temp_model_file = os.path.join(base_dir, 'Fig5_stat_MeanT_SSP245_2015_2024_monmean.nc')
temp_obs_file = os.path.join(base_dir, 'IMD_MeanT_2015-2024_monman.nc')
rain_model_file = os.path.join(base_dir, 'Pr_SSP245_2015_2024_ensmean_monthly.nc')
rain_obs_file = os.path.join(base_dir, 'IMD_RF_2015-2024_monmean_reg.nc')

print("--- Loading Data ---")
india_boundary = gpd.read_file(shapefile_path)
temp_model_ds = xr.open_dataset(temp_model_file)
temp_obs_ds = xr.open_dataset(temp_obs_file)
rain_model_ds = xr.open_dataset(rain_model_file)
rain_obs_ds = xr.open_dataset(rain_obs_file)

print("\n--- Processing Temperature ---")
temp_stats = calculate_grids(temp_obs_ds["t"].values,
                             temp_model_ds["tas"].values,
                             is_rainfall=False)

print("\n--- Processing Rainfall ---")
rain_stats = calculate_grids(rain_obs_ds["rf"].values,
                             rain_model_ds["pr"].values,
                             is_rainfall=True)

# -------------------------------------------------------------
# 5. PLOTTING
# -------------------------------------------------------------
print("\n--- Generating Plots ---")
fig, axes = plt.subplots(nrows=2, ncols=6, figsize=(36, 12),
                         subplot_kw={"projection": ccrs.PlateCarree()})

plot_titles = ["KGE", "RMSE", "Scatter Index", "Correlation", "SD Difference", "CV Difference"]
all_stats = [temp_stats, rain_stats]

title_font = 18
var_name_font = 22
cbar_label_font = 18
cbar_tick_font = 16
subplot_id_font = 18

# -------------------------------------------------------------
# Temperature settings
# -------------------------------------------------------------
temperature_ticks = {
    "KGE": np.array([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]),
    "RMSE": np.array([0, 2, 4, 6]),
    "Scatter Index": np.array([0.0, 0.5, 1.0, 1.5, 2.0]),
    "Correlation": np.array([0.80, 0.85, 0.90, 0.95, 1.00]),
    "SD Difference": np.array([-1, 0, 1, 2, 3]),
    "CV Difference": np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
}

temperature_ranges = {
    "KGE": (-0.4, 1.2),
    "RMSE": (0, 6),
    "Scatter Index": (0, 2),
    "Correlation": (0.8, 1.0),
    "SD Difference": (-1, 3),
    "CV Difference": (-0.3, 0.3)
}

# -------------------------------------------------------------
# Rainfall settings
# -------------------------------------------------------------
rainfall_ticks = {
    "KGE": np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    "RMSE": np.arange(0, 8, 1),
    "Scatter Index": np.arange(0, 4, 0.5),
    "Correlation": np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    "SD Difference": np.array([-3, -2, -1, 0, 1]),
    "CV Difference": np.arange(-100, 51, 25)
}

rainfall_ranges = {
    "KGE": (0, 1),
    "RMSE": (0, 7),
    "Scatter Index": (0, 3),
    "Correlation": (0.0, 1.0),
    "SD Difference": (-3, 1),
    "CV Difference": (-100, 50)
}

cmaps = ["jet"] * 6

# -------------------------------------------------------------
# LOOP THROUGH SUBPLOTS
# -------------------------------------------------------------
for i, varname in enumerate(["Temperature", "Rainfall"]):
    for j in range(6):
        ax = axes[i, j]
        data = all_stats[i][j]
        title = plot_titles[j]
       
        # Select range and ticks
        if varname == "Temperature":
            vmin, vmax = temperature_ranges[title]
            ticks = temperature_ticks[title]
        else:
            vmin, vmax = rainfall_ranges[title]
            ticks = rainfall_ticks[title]
       
        # Extend settings:
        # - a4 (Temperature Correlation): no arrows
        # - b4 (Rainfall Correlation): only downward arrow
        # - all others: both arrows
        if title == "Correlation":
            if varname == "Temperature":
                extend = "neither"      # a4: no arrows
            else:
                extend = "min"          # b4: only downward arrow
        else:
            extend = "both"
       
        # Coordinates
        lons = temp_model_ds.lon.values if varname == "Temperature" else rain_model_ds.lon.values
        lats = temp_model_ds.lat.values if varname == "Temperature" else rain_model_ds.lat.values
       
        # Plot
        mesh = ax.contourf(
            lons, lats, data,
            levels=np.linspace(vmin, vmax, 31),
            cmap=cmaps[j],
            extend=extend,
            transform=ccrs.PlateCarree()
        )
       
        india_boundary.plot(ax=ax, edgecolor="black", facecolor="none", linewidth=1.2)
        ax.gridlines(draw_labels=False, linewidth=0)
       
        # Subplot label
        ax.text(0.02, 0.98, f"{chr(97+i)}{j+1}",
                transform=ax.transAxes,
                fontsize=subplot_id_font, fontweight="bold",
                va="top", ha="left",
                bbox=dict(facecolor="white", edgecolor="black"))
       
        # Panel title
        ax.text(0.98, 0.98, title,
                transform=ax.transAxes,
                fontsize=title_font, fontweight="bold",
                va="top", ha="right",
                bbox=dict(facecolor="white", edgecolor="black"))
       
        # Row label
        if j == 0:
            ax.text(-0.15, 0.5, varname, transform=ax.transAxes,
                    rotation="vertical", fontsize=var_name_font,
                    fontweight="bold", va="center")
       
        # Colorbar
        cbar = plt.colorbar(mesh, ax=ax, pad=0.05, shrink=0.8, ticks=ticks)
        cbar.set_label(title, fontsize=cbar_label_font, fontweight="bold")
        cbar.ax.tick_params(labelsize=cbar_tick_font)
       
        # Custom tick formatting
        if title == "KGE":
            cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
        elif title in ["Scatter Index", "Correlation", "CV Difference"]:
            cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.2f}"))
        elif varname == "Rainfall" and title == "Correlation":
            cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}"))
        else:
            cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}" if x.is_integer() else f"{x:.1f}"))
       
        # Bold ticks
        for lbl in cbar.ax.get_yticklabels():
            lbl.set_fontweight("bold")

# -------------------------------------------------------------
# FINAL TOUCHES
# -------------------------------------------------------------
fig.suptitle("Spatial Statistics for Temperature and Rainfall (Model vs. IMD)",
             fontsize=26, fontweight="bold", y=0.96)
plt.tight_layout(rect=[0.03, 0, 1, 0.94])
plt.savefig("Fig7.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n--- SUCCESS: Fig7.png generated — b4 (Rainfall Correlation) now shows only downward extend arrow —")