# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 11:21:19 2025

@author: K.Venkatramana
"""

# -*- coding: utf-8 -*-
"""
Created on Sun Dec 28 2025
@author: K.Venkatramana
Modified for correct saving and M3 labeling
"""

import netCDF4 as nc
import matplotlib.pyplot as plt
import numpy as np
import os

# ====== Rainfall data directories ======
rain_JJAS_dir = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_pr\Fig2_anomalies_line\Pr_fldmean"
rain_OND_dir = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_pr\Fig2_anomalies_line\Pr_fldmean_OND"

# ====== Temperature data directories ======
temp_JJAS_dir = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_temp\Fig2_anomalies_line_JJAS\Tas_fldmean_JJAS"
temp_MAM_dir = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_temp\Fig2_anomalies_line_MAM\Tas_fldmean_MAM"

# ====== IMD Temperature files ======
imd_JJAS_file = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_temp\Fig2_anomalies_line_JJAS\Tas_fldmean_JJAS\fld_Tas_anomaly_IMD_JJAS.nc"
imd_MAM_file = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_temp\Fig2_anomalies_line_MAM\Tas_fldmean_MAM\fld_Tas_anomaly_IMD_MAM.nc"

# ====== IMD Rainfall files ======
imd_JJAS_rain_file = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_pr\IMD_JJAS.nc"
imd_OND_rain_file = r"E:\CMIP6_validation_13july\Fig2_anomalies_line_pr\IMD_OND.nc"

# ====== Selected models ======
selected_models = [
    "ACCESS-CM2", "AWI-CM-1-1-MR", "BCC-CSM2-MR", "CAMS-CSM1-0", "CanESM5",
    "CMCC-CM2-SR5", "CMCC-ESM2", "CNRM-CM6-1", "CNRM-CM6-1-HR", "CNRM-ESM2-1",
    "EC-Earth3-CC", "FGOALS-f3-L", "FGOALS-g3", "FIO-ESM-2-0", "GFDL-ESM4",
    "HadGEM3-GC31-L", "IITM-ESM", "INM-CM4-8", "INM-CM5-0", "IPSL-CM6A-LR",
    "KACE-1-0-G", "MCM-UA-1-0", "MIROC6", "MIROC-ES2L", "MPI-ESM1-2-LR_",
    "MRI-ESM2-0", "NESM3", "NorESM2-MM", "TaiESM1", "UKESM1-0-LL"
]

alias_to_canonical = {
    "CanESM5-CanOE": "CanESM5",
    "HadGEM3-GC31-LL": "HadGEM3-GC31-L",
    "MPI-ESM1-2-LR": "MPI-ESM1-2-LR_"
}

# ====== Helper functions ======
def load_rain_anomalies(data_dir):
    anomalies = {}
    for filename in os.listdir(data_dir):
        if filename.endswith(".nc"):
            model_name = filename.replace("fld_Pr_anomaly_", "").replace(".nc", "")
            model_name = alias_to_canonical.get(model_name, model_name)
            if model_name in selected_models:
                ds = nc.Dataset(os.path.join(data_dir, filename), 'r')
                pr = ds.variables['pr'][:].squeeze()
                ds.close()
                if pr.size == 10:
                    anomalies[model_name] = pr
    return anomalies

def load_temp_anomalies(data_dir):
    anomalies = {}
    for filename in os.listdir(data_dir):
        if filename.endswith(".nc") and "IMD" not in filename:
            model_name = filename.replace("fld_Tas_anomaly_", "").replace(".nc", "")
            model_name = alias_to_canonical.get(model_name, model_name)
            if model_name in selected_models:
                ds = nc.Dataset(os.path.join(data_dir, filename), 'r')
                if "tas" in ds.variables:
                    tas = ds.variables['tas'][:].squeeze()
                elif "t" in ds.variables:
                    tas = ds.variables['t'][:].squeeze()
                else:
                    ds.close()
                    continue
                ds.close()
                if tas.size == 10:
                    anomalies[model_name] = tas
    return anomalies

def load_imd_temp(file_path):
    ds = nc.Dataset(file_path, 'r')
    if "tas" in ds.variables:
        arr = ds.variables["tas"][:].squeeze()
    elif "t" in ds.variables:
        arr = ds.variables["t"][:].squeeze()
    else:
        ds.close()
        return None
    ds.close()
    return arr

def load_imd_rain(file_path):
    ds = nc.Dataset(file_path, 'r')
    if "pr" in ds.variables:
        arr = ds.variables["pr"][:].squeeze()
    elif "rf" in ds.variables:
        arr = ds.variables["rf"][:].squeeze()
    else:
        print(f"IMD file {file_path} has no 'pr' or 'rf' variable.")
        ds.close()
        return None
    ds.close()
    return arr

# ====== Load all datasets ======
rain_JJAS = load_rain_anomalies(rain_JJAS_dir)
rain_OND = load_rain_anomalies(rain_OND_dir)
temp_JJAS = load_temp_anomalies(temp_JJAS_dir)
temp_MAM = load_temp_anomalies(temp_MAM_dir)

imd_JJAS_temp = load_imd_temp(imd_JJAS_file)
imd_MAM_temp = load_imd_temp(imd_MAM_file)
imd_JJAS_rain = load_imd_rain(imd_JJAS_rain_file)
imd_OND_rain = load_imd_rain(imd_OND_rain_file)

years = list(range(2015, 2025))

# ====== Plotting ======
font = {'weight': 'bold', 'size': 10}
plt.rc('font', **font)

fig, axs = plt.subplots(2, 2, figsize=(12, 8))
axs = axs.flatten()

# Add subplot panel labels: (a), (b), (c), (d)
panel_labels = ['(a)', '(b)', '(c)', '(d)']
for i, ax in enumerate(axs):
    ax.text(0.02, 0.92, panel_labels[i], transform=ax.transAxes,
            fontsize=14, fontweight='bold', va='top', ha='left')

model_colors = {}

# JJAS Rain (subplot 0)
for model in selected_models:
    if model in rain_JJAS:
        line, = axs[0].plot(years, rain_JJAS[model])
        model_colors[model] = line.get_color()

if rain_JJAS:
    axs[0].plot(years, np.mean(np.stack(list(rain_JJAS.values())), axis=0),
                color='red', lw=2.5, label='M3')

if imd_JJAS_rain is not None:
    axs[0].bar(years, imd_JJAS_rain, color='black', alpha=0.3, zorder=1)
    axs[0].plot(years, imd_JJAS_rain, color='black', lw=2, linestyle='-', zorder=2)

axs[0].set_title("JJAS Rainfall", fontweight='bold')
axs[0].set_ylabel("Rainfall anomaly (mm)", fontweight='bold')
axs[0].grid(True)

# OND Rain (subplot 1)
for model in selected_models:
    if model in rain_OND:
        axs[1].plot(years, rain_OND[model], color=model_colors.get(model))

if rain_OND:
    axs[1].plot(years, np.mean(np.stack(list(rain_OND.values())), axis=0),
                color='red', lw=2.5, label='M3')

if imd_OND_rain is not None:
    axs[1].bar(years, imd_OND_rain, color='black', alpha=0.3, zorder=1)
    axs[1].plot(years, imd_OND_rain, color='black', lw=2, linestyle='-', zorder=2)

axs[1].set_title("OND Rainfall", fontweight='bold')
axs[1].grid(True)

# Hide x-tick labels on top row
axs[0].set_xticklabels([])
axs[1].set_xticklabels([])

# JJAS Temp (subplot 2)
for model in selected_models:
    if model in temp_JJAS:
        axs[2].plot(years, temp_JJAS[model], color=model_colors.get(model))

if temp_JJAS:
    axs[2].plot(years, np.mean(np.stack(list(temp_JJAS.values())), axis=0),
                color='red', lw=2.5, label='M3')

if imd_JJAS_temp is not None:
    axs[2].plot(years, imd_JJAS_temp, color='black', lw=2, label='IMD')

axs[2].set_title("JJAS Temperature", fontweight='bold')
axs[2].set_ylabel("Temperature anomaly (°C)", fontweight='bold')
axs[2].grid(True)

# MAM Temp (subplot 3)
for model in selected_models:
    if model in temp_MAM:
        axs[3].plot(years, temp_MAM[model], color=model_colors.get(model))

if temp_MAM:
    axs[3].plot(years, np.mean(np.stack(list(temp_MAM.values())), axis=0),
                color='red', lw=2.5, label='M3')

if imd_MAM_temp is not None:
    axs[3].plot(years, imd_MAM_temp, color='black', lw=2, label='IMD')

axs[3].set_title("MAM Temperature", fontweight='bold')
axs[3].grid(True)

# Bold tick labels
for ax in axs:
    ax.tick_params(axis='both', which='major', labelsize=10, width=1.5)
    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontweight('bold')

# Set axis limits
for ax in axs[0:2]:  # Rainfall
    ax.set_ylim(-3, 4)
    ax.set_xlim(2015, 2024)
for ax in axs[2:4]:  # Temperature
    ax.set_ylim(-2, 3)
    ax.set_xlim(2015, 2024)

# ======= Shared Legend at the Bottom =======
handles, labels = [], []
for model in selected_models:
    if model in model_colors:
        line = plt.Line2D([0], [0], color=model_colors[model], lw=2)
        handles.append(line)
        labels.append(model)

handles.append(plt.Line2D([0], [0], color='red', lw=2.5))
labels.append('M3')

handles.append(plt.Line2D([0], [0], color='black', lw=2, linestyle='-'))
labels.append('IMD')

fig.legend(handles, labels,
           loc='lower center',
           bbox_to_anchor=(0.5, -0.03),
           ncol=6,
           prop={'weight': 'bold', 'size': 10},
           frameon=False)

# Layout adjustments
plt.tight_layout()
plt.subplots_adjust(left=0.10, right=0.95, top=0.90, bottom=0.18)

# ====== SAVE FIGURE BEFORE SHOWING ======
save_path = "Fig2_combined_rain_temp_Final.png"
plt.savefig(save_path, dpi=600, bbox_inches='tight')
print(f"Figure successfully saved as '{save_path}'")

# ====== DISPLAY PLOT ======
plt.show()