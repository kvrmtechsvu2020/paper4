import os
import numpy as np
import xarray as xr
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Directory containing NetCDF files
data_dir = "/ClimateData/CMIP6-Validation-2025/Data_plots/Fig8/Fig8b"

# Collect all NetCDF files starting with "cwd-SP2NA_"
nc_files = [f for f in os.listdir(data_dir) if f.startswith("cwd-SP2NA_") and f.endswith(".nc")]

# Initialize lists
model_names = []
years = np.arange(2015, 2025)  # 2015–2024
cwd_data = []

for file in nc_files:
    file_path = os.path.join(data_dir, file)

    # Extract model name
    model_name = file.replace("cwd-SP2NA_", "").replace(".nc", "")

    try:
        ds = xr.open_dataset(file_path)
        print(f"Loaded {file}")
    except Exception as e:
        print(f"Error loading {file}: {e}")
        continue

    # Extract variable
    try:
        cwd = ds["number_of_cwd_periods_with_more_than_3days_per_time_period"].values
    except KeyError:
        print(f"Variable not found in {file}")
        ds.close()
        continue

    # Replace missing values
    cwd = np.where(cwd == 1.e+20, np.nan, cwd).squeeze()

    # Validate shape (10 years expected)
    if cwd.shape != (10,):
        print(f"Unexpected shape for {model_name}: {cwd.shape}")
        ds.close()
        continue

    cwd_data.append(cwd)
    model_names.append(model_name)

    ds.close()

# Ensure IMD and MME exist
if "IMD" not in model_names or "MME" not in model_names:
    raise ValueError("IMD or MME missing from dataset!")

# Reorder IMD first, MME second
imd_index = model_names.index("IMD")
mme_index = model_names.index("MME")
ordered_model_names = ["IMD", "MME"] + [m for i, m in enumerate(model_names) if i not in [imd_index, mme_index]]
ordered_cwd_data = [cwd_data[imd_index], cwd_data[mme_index]] + [d for i, d in enumerate(cwd_data) if i not in [imd_index, mme_index]]

# Create DataFrame
cwd_data = np.array(ordered_cwd_data).T
df = pd.DataFrame(cwd_data, index=years, columns=ordered_model_names)

# Plot heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.round(0), annot=True, fmt=".0f", cmap="YlGnBu",
            cbar_kws={'label': 'Number of Consecutive wet days'},
            annot_kws={"weight": "bold"})

plt.title("(a) Consecutive wet days by model and year (2015–2024)", fontweight="bold")
plt.xlabel("Model", fontweight="bold")
plt.ylabel("Year", fontweight="bold")

plt.xticks(rotation=90, ha="center", fontweight="bold")
plt.yticks(fontweight="bold")

cbar = plt.gca().collections[0].colorbar
cbar.set_label("Number of Consecutive wet days", fontweight="bold")
for t in cbar.ax.get_yticklabels():
    t.set_fontweight("bold")

plt.tight_layout()
plt.savefig("cwd_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()
