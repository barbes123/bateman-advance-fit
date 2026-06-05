#!/usr/bin/env python3

import json
import re
import argparse, sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

import matplotlib.pyplot as plt

default_folder = "/data10/live/work/Latex/_2014_Silver/Figures/PRC2018/gammaFit/results/A125_30_33_35_map_NIGHT"
folder = ""

# ==========================================================
# Projection
# ==========================================================

# compute correlations

def analyze_ridge(best_bg, best_t12a, best_t12b):

    best_bg = np.asarray(best_bg)
    best_t12a = np.asarray(best_t12a)
    best_t12b = np.asarray(best_t12b)

    corr_a = np.corrcoef(best_bg, best_t12a)[0,1]
    corr_b = np.corrcoef(best_bg, best_t12b)[0,1]

    print("\nCorrelation coefficients")
    print("------------------------")
    print(f"corr(BG,T12a) = {corr_a:.4f}")
    print(f"corr(BG,T12b) = {corr_b:.4f}")

    return corr_a, corr_b


def plot_bg_t12b_projection_plotly(
    best_bg,
    best_t12b
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=best_bg,
            y=best_t12b,

            mode="lines+markers",
            name="Best-fit ridge"
        )
    )

    fig.update_layout(
        title="Projection of Best-Fit Ridge onto (BG,T12b)",
        xaxis_title="BG",
        yaxis_title="T12b [s]"
    )

    save_path = (folder / "projections3cubeT12bBG.png").resolve()

    print(f"Saving your figure to: {save_path}")

    # Save the figure
    fig.write_image(save_path, scale=3)
    fig.write_html(folder / "projections3cube1.html")
    
    
    fig.show()
    
def ridge_projections(best_bg,
                      best_t12a,
                      best_t12b):

    fig, ax = plt.subplots(
        1,
        3,
        figsize=(15,4)
    )

    ax[0].plot(best_bg, best_t12a, 'o-')
    ax[0].set_xlabel("BG")
    ax[0].set_ylabel("T12a")

    ax[1].plot(best_bg, best_t12b, 'o-')
    ax[1].set_xlabel("BG")
    ax[1].set_ylabel("T12b")

    ax[2].plot(best_t12a, best_t12b, 'o-')
    ax[2].set_xlabel("T12a")
    ax[2].set_ylabel("T12b")

    for a in ax:
        a.grid(True)

    plt.tight_layout()
    
    save_path = (folder / "projections3cube_all.png").resolve()

    print(f"Saving your figure to: {save_path}")

    # Save the figure
    fig.savefig(save_path, dpi = 300)   
    
    plt.show()   

# ==========================================================
# Read files
# ==========================================================


def get_args(data_folder=default_folder):    
    parser = argparse.ArgumentParser(
        description='Analyze ROOT histograms from configuration file'
    )
    parser.add_argument(
        'config_file', 
        default = data_folder,
        nargs='?',
        type=str, 
        help=f'Path to *.json configuration file, default: {data_folder}'
    )

    args = parser.parse_args()
    
    if len(sys.argv) == 1:
        print(f"No data folder provided, using default {data_folder}")
        file_name = data_folder
    else:
        file_name = args.config_file
        
    if not Path(file_name).exists():
            print(f"Error: Configuration file '{args.config_file}' not found!")
            sys.exit(1)
    return file_name

ifolder = get_args()
print("iFolder:", ifolder)


# folder = Path(".")
folder = Path(ifolder)
print("Folder:", folder)

files = sorted(folder.glob("bg_*delta_chi2.json"))

pattern = re.compile(r"bg_(\d+)delta_chi2\.json")

bg_values = []
t12a_values = set()
t12b_values = set()

for f in files:

    bg = float(pattern.search(f.name).group(1))
    bg_values.append(bg)

    with open(f) as fp:
        data = json.load(fp)

    for t12a,row in data.items():

        t12a_values.add(float(t12a))

        for t12b in row:
            t12b_values.add(float(t12b))

bg_values = np.array(sorted(bg_values))
t12a_values = np.array(sorted(t12a_values))
t12b_values = np.array(sorted(t12b_values))

print("BG grid:", len(bg_values))
print("T12a grid:", len(t12a_values))
print("T12b grid:", len(t12b_values))

# ==========================================================
# Allocate cube
# ==========================================================

cube = np.full(
    (
        len(bg_values),
        len(t12a_values),
        len(t12b_values)
    ),
    np.nan
)

bg_index = {v:i for i,v in enumerate(bg_values)}
a_index = {v:i for i,v in enumerate(t12a_values)}
b_index = {v:i for i,v in enumerate(t12b_values)}

for f in files:

    bg = float(pattern.search(f.name).group(1))

    with open(f) as fp:
        data = json.load(fp)

    k = bg_index[bg]

    for t12a,row in data.items():

        i = a_index[float(t12a)]

        for t12b,dchi2 in row.items():

            j = b_index[float(t12b)]

            cube[k,i,j] = dchi2

# ==========================================================
# Fill NaNs
# ==========================================================

max_val = np.nanmax(cube)

cube[np.isnan(cube)] = max_val + 100

# ==========================================================
# Create physical coordinate arrays
# ==========================================================

BG, T12A, T12B = np.meshgrid(
    bg_values,
    t12a_values,
    t12b_values,
    indexing='ij'
)

# Flatten everything for Plotly
x = BG.flatten()
y = T12A.flatten()
z = T12B.flatten()

values = cube.flatten()

# ==========================================================
# Confidence levels for 3 fitted parameters
# ==========================================================

LEVEL_1SIG = 3.53
LEVEL_2SIG = 8.02
LEVEL_3SIG = 14.16

# ==========================================================
# Best-fit ridge
# ==========================================================

best_bg = []
best_t12a = []
best_t12b = []

for k,bg in enumerate(bg_values):

    idx = np.argmin(cube[k])

    i,j = np.unravel_index(idx, cube[k].shape)

    best_bg.append(bg)
    best_t12a.append(t12a_values[i])
    best_t12b.append(t12b_values[j])

# ==========================================================
# Plot
# ==========================================================

fig = go.Figure()

# ----------------------------------------------------------
# 1 sigma
# ----------------------------------------------------------

fig.add_trace(
    go.Isosurface(
        x=x,
        y=y,
        z=z,
        value=values,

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

# ----------------------------------------------------------
# 2 sigma
# ----------------------------------------------------------

fig.add_trace(
    go.Isosurface(
        x=x,
        y=y,
        z=z,
        value=values,

        isomin=LEVEL_2SIG,
        isomax=LEVEL_2SIG,

        opacity=0.25,

        surface_count=1,

        colorscale=[
            [0,"orange"],
            [1,"orange"]
        ],

        showscale=False,

        name="2σ"
    )
)

# ----------------------------------------------------------
# 3 sigma
# ----------------------------------------------------------

fig.add_trace(
    go.Isosurface(
        x=x,
        y=y,
        z=z,
        value=values,

        isomin=LEVEL_3SIG,
        isomax=LEVEL_3SIG,

        opacity=0.15,

        surface_count=1,

        colorscale=[
            [0,"red"],
            [1,"red"]
        ],

        showscale=False,

        name="3σ"
    )
)

# ----------------------------------------------------------
# Best fit ridge
# ----------------------------------------------------------

fig.add_trace(
    go.Scatter3d(
        x=best_bg,
        y=best_t12a,
        z=best_t12b,

        mode='lines+markers',

        line=dict(
            width=6,
            color='black'
        ),

        marker=dict(
            size=3,
            color='black'
        ),

        name='Best-fit ridge'
    )
)

# ==========================================================
# Layout
# ==========================================================

fig.update_layout(
    title=r"3D Confidence Volumes: Δχ²(BG,T12a,T12b)",

    scene=dict(
        xaxis_title="BG",
        yaxis_title="T12a [s]",
        zaxis_title="T12b [s]"
    ),

    width=1200,
    height=900
)

fig.show()

# save_path = (folder / "cube.png").resolve()
# print(f"Saving your figure to: {save_path}")
# fig.write_image(save_path, scale=3)


corr_a, corr_b = analyze_ridge(
    best_bg,
    best_t12a,
    best_t12b
)

ridge_projections(
    best_bg,
    best_t12a,
    best_t12b
)

plot_bg_t12b_projection_plotly(
    best_bg,
    best_t12b
)
