import numpy as np
from curveFit import DoFit, set_fit_params_for_2nuclei
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize")

dpi = 300

ofolder_map = ""

plotCHI2HEATMAP = False
plotCHI2DELTAHEATMAP = False

def do_map(conf, bateman_model, data, step):
    
    
    
    opath = f"{conf.outfolder}"
    prefix = f"bg_{conf.bg_pars[0]}"
    ofolder_map = f"{opath}/{prefix}_"
    # conf = conf
    
    stepa = conf.t12a_pars[4]
    stepb = conf.t12b_pars[4]
        
    ta_axis, tb_axis, chi2Map, flagMap, df_bgi = chi2_map_t12(conf, bateman_model, data, stepa, stepb, ofolder_map)
    
    plot_chi2_terminal(ta_axis, tb_axis, chi2Map, f"{opath}/{prefix}_")
    
    df = save_with_pandas(ta_axis, tb_axis, chi2Map)
    df_flags = save_with_pandas(ta_axis, tb_axis, flagMap)
    
    
    if plotCHI2HEATMAP:
        plt_chi2, ax = plot_chi2_heat_map_from_df(df, True)
        plt_chi2.savefig(f"{opath}/{prefix}_chi2.png", dpi = dpi)
    
    
    df_delta = plot_chi2_delta_terminal(df, f"{opath}/{prefix}_")
    
    
    if plotCHI2DELTAHEATMAP:
        plt_chi2_delta, ax = plot_delta_heatmap_from_df(df_delta, True)
        plt_chi2_delta.savefig(f"{opath}/{prefix}_chi2_delta.png", dpi = dpi)
    
    plt_contour, ax = plot_contour(df_delta, df_flags)
    plt_contour.savefig(f"{opath}/{prefix}_contour.png", dpi = dpi)   
    
    df.to_csv(f"{opath}/{prefix}_chi2.csv")
    df.to_json(f"{opath}/{prefix}_chi2.json")
    
    df_flags.to_csv(f"{opath}/{prefix}_flags_chi2.csv")
    df_flags.to_json(f"{opath}/{prefix}_flags_chi2.json")
    
    df_delta.to_csv(f"{opath}/{prefix}delta_chi2.csv")
    df_delta.to_json(f"{opath}/{prefix}delta_chi2.json")
    
    return df_bgi
    
    
def save_with_pandas(ta_axis, tb_axis, map):
    t12a_coords = sorted(list(ta_axis))
    t12b_coords = sorted(list(tb_axis), reverse=True)
    
    # 1. Build the grid data layout
    grid_data = []
    for y in t12b_coords:
        row = [map.get((x, y), None) for x in t12a_coords]
        grid_data.append(row)
        
    # 2. Create the Pandas DataFrame
    # Columns are T12a, Index (rows) are T12b
    df = pd.DataFrame(grid_data, index=t12b_coords, columns=t12a_coords)
    
    # It prints beautifully out of the box!
    print("\n--- Pandas DataFrame Matrix ---")
    print(df)
    
    return df

def check_params(params, cov, chi2, ofolder=None, conf=None, opath=None):
    
    # print("-----------------------------")
    # print("Checking Parameters from fit")
    # print("-----------------------------")

    
    eps = 1e-6    
    ofile = f"{opath}check_params.txt"   
    # print(f"File: {ofile}")   
    
    errors = np.sqrt(np.diag(cov))
    param_names = ["T12a", "Pa", "B", "Tbeam", "T12b", "Pb", "Chi2", "Flags"]
    fit_results = {name: {"val": p, "err": e} for name, p, e in zip(param_names, params, errors)}
    param_map = {
        "T12a": "t12a_pars",
        "Pa": "phia_pars",   
        "T12b": "t12b_pars",
        "Pb": "phib_pars",   
        "B": "bg_pars",
        "Tbeam": "tbeam_pars"
    }
    
    # f = open(ofile, "a", encoding="ascii")
    if os.path.exists(ofile):
        f = open(ofile, "a", encoding="ascii")
    else:
        f = open(ofile, "w", encoding="ascii")
        
        for name in param_names:
            f.write(f"{name:<10}"+ " ")
        f.write("\n")
        f.write("-" * 120)
        f.write("\n")
    
    # df_fit = pd.DataFrame(columns=["T12a", "Pa", "B", "Tbeam", "T12b", "Pb", "Chi2", "Flags"])
    output_data = {}

    flag = ""
    for name, res in fit_results.items():
        # f.write(f"{name:<10} | {res['val']:>12.4f} | {res['err']:>12.4f}" + " ")
        f.write(f"| {res['val']:>6.4f}({res['err']:>6.4f})" + " ")
        output_data[name] = res["val"]
        if res["val"] < eps:
            flag = f"{flag} eps: {name}"
        if res["val"] < 0:
            flag = f"{flag} neg: {name}"
        
            
        initial_pars = getattr(conf, param_map[name])
        
        if not initial_pars[3]:            
            if np.isclose(res["val"], initial_pars[1], rtol=1e-05, atol=1e-08, equal_nan=False):     
                flag = f"{flag} LL: {name}"
            if np.isclose(res["val"], initial_pars[2], rtol=1e-05, atol=1e-08, equal_nan=False):     
                flag = f"{flag} HL: {name}"                                         
            
    f.write(f"| {chi2}" + " ")        
    f.write(f"| {flag}" + "\n")
    f.write("-"*130 + "\n")
    
    output_data["Chi2"] = chi2
    output_data["Flags"] = flag
    
    return output_data
      

def chi2_map_t12(conf, bateman_model, data, stepa, stepb, opath):
    #BG is fixed; T12a and T12b are vaired within limits setup in conf.json file with a step of step
    # for eacj combination of T12a_i and T12b_j we fill matrix where each dot is Chi2_i

    if not conf.bg_pars[3]:
        print(f"chiMapT12, background was fixed automatically  at {conf.bg_pars[0]}")       

    conf.t12a_pars[3] = True
    conf.t12b_pars[3] = True
    
    chi2Map = {}
    flagMap = {}
    ta_axis = set()
    tb_axis = set()
    
    ta = conf.t12a_pars[1]
    
    df_map = pd.DataFrame(columns=["T12a", "Pa", "B", "Tbeam", "T12b", "Pb", "Chi2", "Flags"])    
    
    while conf.t12a_pars[1] <= ta <= conf.t12a_pars[2]:
        print("<<< T12a: ",ta, " >>>")        
        tb = conf.t12b_pars[1]
        while conf.t12b_pars[1] <= tb <= conf.t12b_pars[2]:
            print("< T12b: ",tb, " >")        
            ta = round(ta, 3)
            tb = round(tb, 3)
            
            initial_guess, bounds = set_fit_params_for_2nuclei(conf, ta, tb)            
            
            
            params, cov, fit_total, filtered_data = DoFit(conf, bateman_model, data, initial_guess, bounds)
            # residuals = data["y"] - fit_total
            residuals = filtered_data["y"] - fit_total
            chi2 = np.sum((residuals / filtered_data["yerr"])**2)
            chi2 = round(chi2,2)
            
            output_data = check_params(params, cov, chi2, ofolder_map, conf, opath)
            new_row = pd.DataFrame([output_data])
            df_map = pd.concat([df_map, new_row], ignore_index=True)
            
            flags = output_data["Flags"]
            
            if "LL: Pa" in flags:
                flagMap[(ta,tb)] = "LL: Pa"
                
            
            chi2Map[(ta, tb)] = chi2
            
            ta_axis.add(ta)
            tb_axis.add(tb)
            # print(ta, tb, chi2)
            
            tb+=stepb
            conf.t12b_pars[0] = tb
        ta+=stepa
        conf.t12a_pars[0] = ta
    return ta_axis, tb_axis, chi2Map, flagMap, df_map


def plot_chi2_terminal(ta_axis, tb_axis, chi2Map, ofolder=None):
    # DISPLAY THE MATRIX IN THE TERMINAL
    t12a_coords = sorted(list(ta_axis))
    t12b_coords = sorted(list(tb_axis), reverse=True) # High values on top
    
    # 1. Set up the file handle if a folder path is provided
    ofile = f"{ofolder}chi2all.txt"
  
    f = open(ofile, "w", encoding="ascii")
    
    # 2. Top Border
    border1 = "\n" + "="*40
    print(border1)
    if f: f.write(border1 + "\n")
    
    # 3. Top X-axis header (T12a values)
    header = "T12b  V" + "".join(f"{val:>8.1f}" for val in t12a_coords)
    print(header)
    if f: f.write(header + "\n")
    
    # 4. Separator Line
    border2 = "-" * len(header)
    print(border2)
    if f: f.write(border2 + "\n")

    # 5. Data Rows (Go row by row and column by column)
    for y_val in t12b_coords:
        # NOTE: Using standard ASCII pipe '|' instead of '│' for universal file safety
        row_string = f"{y_val:<6.1f}|"
        for x_val in t12a_coords:
            
            # FIXED KEY ORDER: Look up using [x_val, y_val] -> [T12a, T12b]
            chi_val = chi2Map.get((x_val, y_val), None)
            
            if chi_val is not None:
                row_string += f"{chi_val:>8.1f}" 
            else:
                row_string += f"{'.':>8}"
        print(row_string)
        if f: f.write(row_string + "\n")
                    
    # 6. Bottom Separator
    print(border2)
    if f: f.write(border2 + "\n")
    
    # 7. X-Axis Label/Footer
    footer = f"{'':<7}" + f"T12a  >"
    print(footer)
    if f: f.write(footer + "\n")
    
    # 8. Bottom Border
    border3 = "="*40 + "\n"
    print(border3)
    if f: f.write(border3 + "\n")
    
    # 9. Clean up and close file connection safely
    if f:
        f.close()
        print(f"💾 Clean ASCII matrix successfully saved to: {ofile}\n")
        




def plot_chi2_delta_terminal(df, ofolder=None):
    """Calculates Delta Chi2 using an existing DataFrame, prints the clean ASCII

    matrix, saves it if requested, and returns the new Delta DataFrame.
    """
    # 1. Find the global minimum value across the entire DataFrame
    chi2_min = df.min().min()

    print(f"\n🏆 Best Fit Found at Minimum Chi2: {chi2_min:.3f}")

    # 2. Vectorized calculation: subtract the minimum from every single cell instantly!
    df_delta = df - chi2_min

    # 3. Format the axes for the text preview display
    df_delta.index.name = "T12b  v"
    df_delta.columns.name = "T12a  >"

    # 4. Convert the DataFrame to a clean ASCII string matching your terminal style
    # na_rep="." ensures uncalculated values display nicely as dots
    ascii_matrix = df_delta.to_string(float_format="%.1f", na_rep=".")

    # 5. Print to screen
    border = "=" * 40
    print(border)
    print(ascii_matrix)
    print(border + "\n")

    # 6. Optional: Save to file if ofolder is provided (with Unicode-safe UTF-8)
    ofile = f"{ofolder}chi2delta.txt"
    with open(ofile, "w", encoding="utf-8") as f:
        f.write(f"🏆 Best Fit Found at Minimum Chi2: {chi2_min:.3f}\n")
        f.write(border + "\n")
        f.write(ascii_matrix + "\n")
        f.write(border + "\n")
    print(f"💾 Delta ASCII matrix successfully saved to: {ofile}\n")

    return df_delta

def plot_chi2_heat_map_from_df(df, annot=True):
    """Generates a heatmap directly from an existing Pandas DataFrame."""
    
    # 1. Setup the plot window
    fig, ax = plt.subplots(figsize=(10, 8))  # ← Set figsize here
    
    # 2. Plot the Heatmap directly from the DataFrame
    sns.heatmap(
        df,
        annot=annot,
        fmt=".1f",
        cmap="viridis_r",
        cbar_kws={"label": r"$\chi^2$ Value"},
        ax=ax  # ← Explicitly tell seaborn which axes to use
    )
    
    # 3. Add clear labels and title
    ax.set_xlabel(r"$T12a \longrightarrow$", fontsize=12)   # ← set_xlabel, not xlabel
    ax.set_ylabel(r"$T12b \longrightarrow$", fontsize=12)   # ← set_ylabel, not ylabel
    ax.set_title(
        r"$\chi^2$ Parameter Mapping Heatmap", fontsize=14, fontweight="bold"
    )  # ← set_title, not title
    
    fig.tight_layout()  # ← fig.tight_layout, not ax.tight_layout
    
    return fig, ax



def plot_delta_heatmap_from_df(df_delta, annot=True):
    """
    Plots a Delta Chi2 heatmap directly from a delta DataFrame.
    """
    fig, ax = plt.subplots(figsize=(10, 8))  # ← Set figsize here
    
    cbar_options = {"label": r"$\Delta\chi^2 = \chi^2 - \chi^2_{min}$"} if annot else {}
    
    # Use an sequential colormap like "YlOrRd" (Yellow to Red)
    # The minimum value (0.0 / Best Fit) will stand out as the lightest color
    sns.heatmap(
        df_delta,
        annot=annot,
        fmt=".1f",
        cmap="YlOrRd",
        cbar_kws=cbar_options
    )
    
    ax.set_xlabel(r"$T12a \longrightarrow$ [s]", fontsize=12)
    ax.set_ylabel(r"$T12b \longleftarrow$ [s]", fontsize=12)
    ax.set_title(r"$\Delta\chi^2$ Parameter Landscape (0.0 = Best Fit Location)", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    # plt.show()
    return fig, ax


def plot_contour(df_delta, df_flags=None):
    """Plots contour boundaries if you already have the delta DataFrame."""
    x_coords = df_delta.columns.astype(float).values
    y_coords = df_delta.index.astype(float).values
    T12a_grid, T12b_grid = np.meshgrid(x_coords, y_coords)

    fig, ax = plt.subplots(figsize=(10, 8))  # ← Set figsize here

    contours = plt.contour(
        T12a_grid,
        T12b_grid,
        df_delta.values,  # No subtraction needed here!
        levels=[2.30, 6.18, 11.83],
        colors=["#2ca02c", "#ff7f0e", "#d62728"],
        linewidths=2,
    )

    plt.clabel(
        contours,
        inline=True,
        fmt={
            2.30: r"1$\sigma$ (2.30)",
            6.18: r"2$\sigma$ (6.18)",
            11.83: r"3$\sigma$ (11.83)",
        },
        fontsize=10,
    )
    
    
    #Overlay "No Flags" region using a hatch pattern
    if df_flags is not None:
        # flag_mask = df_flags.isna() | (df_flags == "") | df_flags.isnull() #"No Flag Found"
        flag_mask = df_flags.notna() & (df_flags != "") & df_flags.notnull()
        mask_values = flag_mask.astype(float).values
        
        # Overlay a hatched filled contour over the region where mask_values == 1
        ax.contourf(
            T12a_grid,
            T12b_grid,
            mask_values,
            levels=[0.5, 1.5],       # Captures the 1.0 (no flag) region
            hatches=["//"],          # Change to '\\', 'xx', or '..' for different patterns
            colors="none",           # Base fill background transparent
            alpha=0.4,               
        )
        
        # Explicitly change the hatch line color after the fact to prevent warnings
        for collection in ax.collections[-1:]:
            collection.set_edgecolor("gray")
            collection.set_linewidth(1.0)

    # 3. Find where delta is 0
    min_y_label, min_x_label = df_delta.stack().idxmin()
    ax.plot(
        float(min_x_label),
        float(min_y_label),
        "k*",
        markersize=14,
        label=r"Best Fit Location ($\Delta\chi^2=0$)",
    )

    ax.set_xlabel("T12a [s]", fontsize=12)
    ax.set_ylabel("T12b [s]", fontsize=12)
    ax.set_title(
        r"$\Delta\chi^2$ Confidence Contours", fontsize=14, fontweight="bold"
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    
    # --- FIXED LEGEND HANDLING ---
    # Create a proper Rectangle patch for the legend (do NOT call ax.add_patch)
    from matplotlib.patches import Rectangle
    hatch_patch = Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="gray", hatch="//", label="No Flags Region")
    
    # Get existing automatic handles and labels, then append our custom one
    handles, labels = ax.get_legend_handles_labels()
    if df_flags is not None:
        handles.append(hatch_patch)
        labels.append("Flag Region")
        
    ax.legend(handles=handles, labels=labels, loc="upper right")
    # -----------------------------

    ax.set_xlim(x_coords.min(), x_coords.max())
    ax.set_ylim(y_coords.min(), y_coords.max()*1.2)
    plt.tight_layout()
    
    return plt, ax
    
    
    # #Overlay "No Flags" region using a hatch pattern    
    # if df_flags is not None:
    #     # Create a mask where True means "No Flag Found"
    #     # handles both Python None, NaN, and empty strings safely
    #     no_flag_mask = df_flags.isna() | (df_flags == "") | df_flags.isnull()
        
    #     # Convert boolean mask to floats (1.0 for no flag, 0.0 for flagged)
    #     mask_values = no_flag_mask.astype(float).values
        
    #     # Overlay a hatched filled contour over the region where mask_values == 1
    #     # We use a transparent facecolor so it doesn't hide the original contour lines
    #     ax.contourf(
    #         T12a_grid,
    #         T12b_grid,
    #         mask_values,
    #         levels=[0.5, 1.5],       # Captures the 1.0 (no flag) region
    #         hatches=["//"],          # Change to '\\', 'xx', or '..' for different patterns
    #         colors="none",           # Makes the fill background transparent
    #         edgecolor="gray",        # Color of the hatch lines
    #         alpha=0.4,               # Opacity of the hatching
    #     )
        
    #     # Add a proxy artist to the legend so the user knows what the hatching means
    #     from matplotlib.patches import Patch
    #     hatch_patch = Patch(facecolor="none", edgecolor="gray", hatch="//", label="No Flags Region")
    #     ax.add_patch(hatch_patch) # This allows it to show up cleanly in the legend
    
    

    # # Find where delta is 0
    # min_y_label, min_x_label = df_delta.stack().idxmin()
    # plt.plot(
    #     float(min_x_label),
    #     float(min_y_label),
    #     "k*",
    #     markersize=14,
    #     label="Best Fit Location ($\Delta\chi^2=0$)",
    # )

    # ax.set_xlabel("T12a [s]", fontsize=12)
    # ax.set_ylabel("T12b [s]", fontsize=12)
    # ax.set_title(
    #     "$\Delta\chi^2$ Confidence Contours", fontsize=14, fontweight="bold"
    # )
    # plt.grid(True, linestyle="--", alpha=0.5)
    # plt.legend(loc="upper right")
    # plt.tight_layout()
    # # plt.show()
    # return plt, ax

  
    
# def PlotChi2Contour(ta_axis, tb_axis, chi2Map):
#     t12a_coords = sorted(list(ta_axis))
#     t12b_coords = sorted(list(tb_axis), reverse=True) # High values on top

#     # 1. Calculate the minimum chi2 value
#     chi2_min = min(chi2Map.values())

#     # 2. Create a clean, coordinate-aligned 2D grid using np.meshgrid
#     # This aligns exactly with your t12a and t12b vectors
#     T12a_grid, T12b_grid = np.meshgrid(t12a_coords, t12b_coords)

#     # 3. Build the delta_chi2 matrix matching the shape of the meshgrid
#     num_y, num_x = T12a_grid.shape
#     delta_chi2 = np.full((num_y, num_x), np.nan)

#     # Fill the matrix using the working [x, y] sequence from your loop
#     for i, y_val in enumerate(t12b_coords):
#         for j, x_val in enumerate(t12a_coords):
#             # Using rounded keys to ensure the dictionary lookup hits perfectly
#             rounded_key = (round(x_val, 2), round(y_val, 2))
#             chi_val = chi2Map.get(rounded_key, None)
#             if chi_val is not None:
#                 delta_chi2[i, j] = chi_val - chi2_min

#     # 4. Create the Plot
#     plt.figure(figsize=(8, 6))

#     # Draw the 1, 2, and 3-sigma confidence contours
#     contours = plt.contour(
#         T12a_grid,
#         T12b_grid,
#         delta_chi2,
#         levels=[2.30, 6.18, 11.83],
#         colors=["#2ca02c", "#ff7f0e", "#d62728"],  # Green, Orange, Red bounds
#         linewidths=2,
#     )

#     # Add numeric labels along the contour lines
#     plt.clabel(contours, inline=True, fmt={2.30: '1$\sigma$ (2.30)', 6.18: '2$\sigma$ (6.18)', 11.83: '3$\sigma$ (11.83)'}, fontsize=10)

#     # 5. Find and mark the absolute minimum (Best Fit Point)
#     # This loops through to find the coordinates where delta == 0
#     for (x_val, y_val), chi_val in chi2Map.items():
#         if chi_val == chi2_min:
#             plt.plot(x_val, y_val, "k*", markersize=12, label=f"Best Fit ($\chi^2_{{min}}$: {chi2_min:.1f})")
#             break

#     # Labels and styling
#     plt.xlabel("T12a [s]", fontsize=12)
#     plt.ylabel("T12b [s]", fontsize=12)
#     plt.title("$\Delta\chi^2$ Confidence Contours", fontsize=14, fontweight="bold")
#     plt.grid(True, linestyle="--", alpha=0.5)
#     plt.legend(loc="upper right")

#     plt.tight_layout()
#     plt.show()


