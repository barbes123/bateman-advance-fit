#!/usr/bin/env python3


import numpy as np
import pandas as pd

import plotly.graph_objects as go

from scipy.interpolate import griddata

#default_folder = "/data10/live/work/Latex/_2014_Silver/Figures/PRC2018/gammaFit/results/A124/A124_run_23_24_26_map_super_cube"
# default_folder = "/data10/live/work/Latex/_2014_Silver/Figures/PRC2018/gammaFit/results/A125/A125_30_33_35_map_20260624_120839"
# default_folder = "/data10/live/work/Latex/_2014_Silver/Figures/PRC2018/gammaFit/results/A126/A126_run_43_44_45_46_map_20260623_094534"
default_folder = "/data10/live/work/Latex/_2014_Silver/Figures/PRC2018/gammaFit/results/A127/A127_all_20260629_180309"
folder = default_folder

# =====================================================
# Confidence levels
# =====================================================

LEVEL_1SIG = 3.53
LEVEL_2SIG = 8.02
LEVEL_3SIG = 14.16


# =====================================================
# Read data
# =====================================================

df = pd.read_csv(f"{folder}/df_final.csv")

# =====================================================
# Global minimum
# =====================================================

chi2_min = df["Chi2"].min()

print("Global minimum =", chi2_min)

idx_min = df["Chi2"].idxmin()  # Get index of minimum Chi2

print("\nParameters at minimum Chi2:")
print(df.loc[idx_min])


df["delta_chi2"] = df["Chi2"] - chi2_min

# =====================================================
# Print parameter ranges for 1, 2, and 3 Sigma
# =====================================================

parameters_to_check = ["B", "T12a", "T12b", "Pa", "Pb", "Tbeam"]

print("\n" + "="*50)
print("Parameter Ranges at Confidence Intervals")
print("="*50)

for label, level in [("1σ", LEVEL_1SIG), ("2σ", LEVEL_2SIG), ("3σ", LEVEL_3SIG)]:
    df_sigma = df[df["delta_chi2"] <= level]
    print(f"\n--- {label} Region (delta_Chi2 <= {level}) ---")
    
    if df_sigma.empty:
        print("No points found within this threshold.")
        continue
        
    for param in parameters_to_check:
        if param in df_sigma.columns:
            p_min = df_sigma[param].min()
            p_max = df_sigma[param].max()
            p_best = df.loc[idx_min, param]
            print(f"{param:<8} : Best = {p_best:<10.4f} | Range = [{p_min:.4f} , {p_max:.4f}]")

# =====================================================
# Coordinates
# =====================================================

points = np.column_stack([
    df["B"],
    df["T12a"],
    df["T12b"]
])

values = df["delta_chi2"].values

# =====================================================
# Regular grid
# =====================================================

n_bg   = 50
n_t12a = 50
n_t12b = 50

bg_grid = np.linspace(
    df["B"].min(),
    df["B"].max(),
    n_bg
)

t12a_grid = np.linspace(
    df["T12a"].min(),
    df["T12a"].max(),
    n_t12a
)

t12b_grid = np.linspace(
    df["T12b"].min(),
    df["T12b"].max(),
    n_t12b
)

BG, T12A, T12B = np.meshgrid(
    bg_grid,
    t12a_grid,
    t12b_grid,
    indexing="ij"
)

# =====================================================
# Interpolate delta chi2
# =====================================================

cube = griddata(
    points,
    values,
    (BG, T12A, T12B),
    method="nearest"
)

# Fill outside points

max_chi = np.nanmax(cube)

cube[np.isnan(cube)] = max_chi + 100

# =====================================================
# Flatten for Plotly
# =====================================================

x = BG.flatten()
y = T12A.flatten()
z = T12B.flatten()

v = cube.flatten()


# =====================================================
# Plot
# =====================================================

fig = go.Figure()

# -----------------------
# 3 sigma
# -----------------------

fig.add_trace(
    go.Isosurface(
        x=x,
        y=y,
        z=z,
        value=v,

        isomin=LEVEL_3SIG,
        isomax=LEVEL_3SIG,

        opacity=0.10,

        surface_count=1,

        colorscale=[
            [0,"red"],
            [1,"red"]
        ],

        showscale=False,

        name="3σ"
    )
)

# -----------------------
# 2 sigma
# -----------------------

fig.add_trace(
    go.Isosurface(
        x=x,
        y=y,
        z=z,
        value=v,

        isomin=LEVEL_2SIG,
        isomax=LEVEL_2SIG,

        opacity=0.20,

        surface_count=1,

        colorscale=[
            [0,"orange"],
            [1,"orange"]
        ],

        showscale=False,

        name="2σ"
    )
)

# -----------------------
# 1 sigma
# -----------------------

fig.add_trace(
    go.Isosurface(
        x=x,
        y=y,
        z=z,
        value=v,

        isomin=LEVEL_1SIG,
        isomax=LEVEL_1SIG,

        opacity=0.35,

        surface_count=1,

        colorscale=[
            [0,"green"],
            [1,"green"]
        ],

        showscale=False,

        name="1σ"
    )
)

# =====================================================
# Best-fit point
# =====================================================

best = df.loc[df["Chi2"].idxmin()]

fig.add_trace(
    go.Scatter3d(
        x=[best["B"]],
        y=[best["T12a"]],
        z=[best["T12b"]],

        mode="markers",

        marker=dict(
            size=8,
            color="black"
        ),

        name="Best fit"
    )
)

# =====================================================
# Layout
# =====================================================

fig.update_layout(
    title="3D Confidence Region (global χ² minimum)",

    scene=dict(
        xaxis_title="BG",
        yaxis_title="T12a",
        zaxis_title="T12b"
    ),

    width=1200,
    height=900
)

fig.show()

fig.write_html("global_confidence_volume.html")
