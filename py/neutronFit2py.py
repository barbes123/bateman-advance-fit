#!/usr/bin/env python3
import ROOT
import pandas as pd
import numpy as np
from math import log, exp
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from datetime import datetime
import os, json, shutil, argparse, sys
from TConfig import TConfig
from bateman import SetModel, FitBateman1Iso_py
from pathlib import Path
from curveFit import DoFit
from advancedfit import do_map


drainMode = False

print("# --------------------------------")
print("#     BATEMAN MODEL FIT           ")
print("#     PYTHON                      ")
print("# --------------------------------")

# -----------------------------
# USER PARAMETERS and PARSER
# -----------------------------

conf_file_default = "../json/config_py_0_10.json"
model_name_default = "Fit2IsoIndependentApp_py"  # Options: "SingleBat_py", "DoubleBatIndependent_py", "DoubleBatChain_py", "DoubleBatIndependentApprox_py"
output_folder_default = model_name_default

# conf = TConfig.from_json(conf_file)
# print(conf)

def get_args(default_json_file):    
    parser = argparse.ArgumentParser(
        description='Analyze ROOT histograms from configuration file'
    )
    parser.add_argument(
        'config_file', 
        default = default_json_file,
        nargs='?',
        type=str, 
        help=f'Path to *.json configuration file, default: {default_json_file}'
    )

    args = parser.parse_args()
    
    if len(sys.argv) == 1:
        print(f"No conf.json provided, using default {default_json_file}")
        file_name = default_json_file
    else:
        file_name = args.config_file
        
    if not Path(file_name).exists():
            print(f"Error: Configuration file '{args.config_file}' not found!")
            sys.exit(1)
    return file_name

# -----------------------------
# TH1F -> ASCII
# -----------------------------

def th1f_to_ascii(th1_hist, conf):    
    if not th1_hist:
        print(f"Histogram '{th1_hist}' not found")
        return
    
    nbins = th1_hist.GetNbinsX()
    print("Total bins", nbins)
    x = []
    y = []
    yerr = []
    
    for i in range(1, nbins + 1):  # skip under/overflow
            content = th1_hist.GetBinContent(i)

            # skip empty bins if you want (optional)
            if content == 0:
                continue

            x.append(th1_hist.GetBinCenter(i))
            y.append(content)
            yerr.append(th1_hist.GetBinError(i)if th1_hist.GetBinError(i) else 0)
            
            print("bin",i,"content", content)
            
    del x[-1]
    del y[-1]
    del yerr[-1]
    
    full_data = {
        "x": np.array(x),
        "y": np.array(y),
        "yerr": np.array(yerr)
    }
    
    result = full_data
    
    if conf.fit_limits:
        result =  {
            "x": full_data["x"][(full_data["x"] >= conf.fit_limits[0]) & (full_data["x"] <= conf.fit_limits[1])],
            "y": full_data["y"][(full_data["x"] >= conf.fit_limits[0]) & (full_data["x"] <= conf.fit_limits[1])],
            "yerr": np.sqrt(full_data["y"])[(full_data["x"] >= conf.fit_limits[0]) & (full_data["x"] <= conf.fit_limits[1])]
        } 
    
    return full_data, result

def main():
    
    conf_file = get_args(conf_file_default)
    conf = TConfig.from_json(conf_file)
    print(conf)
    
    if conf.outfolder == "default":
        output_folder = output_folder_default
    else:
        output_folder = conf.outfolder     
    
    
    bateman2 = SetModel(model_name_default)    
    drainMode = False
    mapMode = False
    mapLoopMode = False
    singleMode = True    
    
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")    
    
    if (conf.mode == "drain"):
        drainMode = True
        bateman2.name = "DRAIN"
        output_folder = f"{output_folder}_{timestamp}"
    elif (conf.mode == "map"):
        mapMode = True
        output_folder = f"{output_folder}_bg_{conf.bg_pars[0]}_{timestamp}"
    elif (conf.mode == "single"):
        singleMode = True
        output_folder = f"{output_folder}_{timestamp}"
    elif (conf.mode == "map-loop"):
        mapLoopMode = True
        output_folder = f"{output_folder}_{timestamp}"
    else:
        print("Mode is not properly defined: use single map or drain")     
        
    if (conf.model != "default" and (mapMode or singleMode)):
        bateman2 = SetModel(conf.model)  
    
    # -----------------------------
    # OUTPUT SETUP
    # -----------------------------   
    
    conf.outfolder = output_folder  
 
    os.makedirs(output_folder, exist_ok=True)
    shutil.copy(conf_file, output_folder)


    output_base = f"fit_gamma_neutron"
    txt_output = os.path.join(output_folder, f"{output_base}.txt")
    root_output = os.path.join(output_folder, f"{output_base}.root")
    png_output = os.path.join(output_folder, f"{output_base}_fit.png")
    png_residuals = os.path.join(output_folder, f"{output_base}_residuals.png")
    png_correlation = os.path.join(output_folder, f"{output_base}_correlation.png")
    
    
    # -----------------------------
    # LOAD FILE
    # -----------------------------
    f = ROOT.TFile.Open(conf.filename)
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open {conf.filename}")

    h1 = f.Get(conf.h1_name)
    if not h1:
        raise RuntimeError(f"Missing histogram {conf.h1_name}")
        
    if conf.rebin > 1 and type(conf.rebin) == int:
        h1.RebinX(conf.rebin)
        print(f"I Rebinned histo {conf.rebin}")
    else:
        print(f"Invalid conf.rebin value {conf.rebin}, skipping conf.rebinning")

    # Enable proper errors
    h1.Sumw2()

    data_origin, data = th1f_to_ascii(h1, conf)
    df_data = pd.DataFrame(data)
    # data_origin = data
    # print(df_data)
    
    
    if mapMode:            
        
        print("------------------------------")
        print("MAP MODE")
        print("------------------------------")   
        
        do_map(conf, bateman2, data, 0.01)
        
        exit()
        
    if mapLoopMode:            
        
        print("------------------------------")
        print("MAP LOOP MODE")
        print("------------------------------")   
        
        df_final = pd.DataFrame(columns=["T12a", "Pa", "B", "Tbeam", "T12b", "Pb", "Chi2", "Flags"])
        df_final = pd.DataFrame()
        bgi = conf.bg_pars[1]
        conf.bg_pars[3] = True
        
        while bgi <= conf.bg_pars[2]:
            conf.bg_pars[0] = bgi 
            print(f"Doing looping over T12a,b for bg {bgi}")    
            df_bgi = do_map(conf, bateman2, data, 0.01)
            df_final = pd.concat([df_final, df_bgi], ignore_index=True)
            bgi+=conf.bg_pars[4]
        
        opath = f"{conf.outfolder}"
        prefix = f"bg_{conf.bg_pars[0]}"
        ofolder_map = f"{opath}/{prefix}_"
        df_final.to_csv(f"{opath}/df_final.csv")
        df_final.to_json(f"{opath}/df_final.json")
        exit()
    
    
    if drainMode:
        print("------------------------------")
        print("DRAIN PLOT")
        print("------------------------------")   
    
    if not drainMode: # i.e. singleMode
        
        print("------------------------------")
        print("FITTING DATA")
        print("------------------------------")        
        
        params, cov, fit_total, filtered_data  = DoFit(conf, bateman2, data)
    
    
    if not drainMode:
        
        print("-----------------------------")
        print("EXTRACT PARAMETERS")
        print("------------------------------")

        # Calculate standard deviations (errors) from the covariance matrix
        errors = np.sqrt(np.diag(cov))

        # Map parameters to names for easy access
        param_names = ["T12a", "Pa", "B", "Tbeam", "T12b", "Pb"]
        fit_results = {name: {"val": p, "err": e} for name, p, e in zip(param_names, params, errors)}

        # Print results in a clean format
        print("\n" + "="*30)
        print(f"{'Parameter':<10} | {'Value':<12} | {'Error':<12}")
        print("-" * 30)
        # for name, data in fit_results.items():
        #     print(f"{name:<10} | {data['val']:>12.4f} | {data['err']:>12.4f}")
            
            
        for name, res in fit_results.items():
            print(f"{name:<10} | {res['val']:>12.4f} | {res['err']:>12.4f}")    
            
            
        print("="*30 + "\n")

        # Example: Accessing a specific value
        # t12a_val = fit_results["T12a"]["val"]
        # bateman = BatemanFit_py()


        bg = [fit_results["B"]["val"],fit_results["B"]["err"]]
        T12a_fit = [fit_results["T12a"]["val"], fit_results['T12a']['err']]
        Pa_fit = [fit_results["Pa"]["val"], fit_results['Pa']['err']]
        Tbeam_fit = [fit_results["Tbeam"]["val"], fit_results['Tbeam']['err']]
        
        
        try:
            T12b_fit = [fit_results["T12b"]["val"], fit_results['T12b']['err']]        
            Pb_fit = fit_results["Pb"]["val"], fit_results['Pb']['err']
        except:
            T12b_fit = {0:0,1:0}
            Pb_fit = {0:0,1:0}



        if bateman2.name == "Fit2IsoIndependentApp_py":
            params = [T12a_fit[0], Pa_fit[0], bg[0], Tbeam_fit[0], T12b_fit[0], Pb_fit[0]]
            params_a = [T12a_fit[0], Pa_fit[0], bg[0], Tbeam_fit[0], 1e-12, 0.0] 
            params_b = [1e-12, 0.0, bg[0], Tbeam_fit[0], T12b_fit[0], Pb_fit[0]] 
            fitted_total = bateman2(data["x"], *params)
            fitted_a= bateman2(data["x"], *params_a)
            fitted_b= bateman2(data["x"], *params_b)        
        else:
            fitted_total = bateman2(data["x"], *params)
            fitted_a = FitBateman1Iso_py()(data["x"], T12a_fit[0], fit_results["Pa"]["val"], bg[0], fit_results["Tbeam"]["val"])
            # fitted_b = FitBateman1Iso_py()(data["x"], T12b_fit[0], fit_results["Pb"]["val"], bg[0], fit_results["Tbeam"]["val"])


        print("-----------------------------")
        print("GOODNESS OF FIT")
        print("-----------------------------")
        
        
        if conf.fit_limits:
            data_vals =  {
                "x": data["x"][(data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])],
                "y": data["y"][(data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])],
                "yerr": np.sqrt(data["y"])[(data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])]
            } 



        residuals = data_vals["y"] - fit_total
        chi2 = np.sum((residuals / data_vals["yerr"])**2)

        print(f"Chi2 = {chi2:.2f}")

        ndf = len(data_vals["y"]) - len(params)  # degrees of freedom
        chi2_ndf = chi2 / ndf

        print(f"Chi2/NDF = {chi2_ndf:.2f} ({chi2:.2f}/{ndf})")

    print("-----------------------------")
    print("SAVE RESULTS TO TEXT FILE")
    print("-----------------------------")
    with open(txt_output, 'w') as f_out:
        f_out.write("="*70 + "\n")
        f_out.write(f"FIT RESULTS - Neutron Curve 2 Nuclei\n")
        f_out.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f_out.write("="*70 + "\n\n")
        
        f_out.write("INPUT PARAMETERS:\n")
        f_out.write(f"  Input file: {conf.filename}\n")
        f_out.write(f"  Histogram: {conf.h1_name}\n")
        f_out.write(f"  conf.rebin: {conf.rebin}\n")    
        f_out.write(f"  Fitting Model: {bateman2.name}\n")    
        f_out.write(f"  Beam time (initial guess): {conf.tbeam_pars[0]} - {conf.tbeam_pars[1]} s\n")    
        f_out.write(f"  Cycle time: {conf.Tcycle} s\n")
        
        
        if not drainMode:
        
            f_out.write("FIT RESULTS:\n")
            f_out.write(f"  nucleus 1: Half-life (T1/2): {T12a_fit[0]:.6f} ± {T12a_fit[1]:.6f} s\n")
            f_out.write(f"  nucleus 1: Production rate (P): {Pa_fit[0]:.6f} ± {Pa_fit[1]:.6f}\n")
            f_out.write(f"  nucleus 2: Half-life (T1/2): {T12b_fit[0]:.6f} ± {T12b_fit[1]:.6f} s\n")
            f_out.write(f"  nucleus 2: Production rate (P): {Pb_fit[0]:.6f} ± {Pb_fit[1]:.6f}\n")
            f_out.write(f"  Tbeam (fit): {Tbeam_fit[0]:.6f} ± {Tbeam_fit[1]:.6f} s\n")
            f_out.write(f"  Background (B): {bg[0]:.6f} ± {bg[1]:.6f}\n\n")
            
            f_out.write("GOODNESS OF FIT:\n")
            f_out.write(f"  Chi-squared: {chi2:.4f}\n")
            f_out.write(f"  Degrees of freedom: {ndf}\n")
            f_out.write(f"  Chi2/NDF: {chi2_ndf:.4f}\n")
            # f_out.write(f"  Fit status: {fit_result.Status()} (0=success)\n\n")
            
            # Add correlation matrix
            f_out.write("CORRELATION MATRIX:\n")
        
            # -----------------------------
            # CORRELATION ANALYSIS
            # -----------------------------

            # 1. Calculate Correlation Matrix from Covariance Matrix
            # correlation[i,j] = cov[i,j] / sqrt(cov[i,i] * cov[j,j])
            v = np.sqrt(np.diag(cov))
            outer_v = np.outer(v, v)
            correlation_matrix = cov / outer_v

            # 2. Define Parameter Names (matching your BatemanFit2 order)
            # Order: T12a (0), Pa (1), B (2), Tbeam (3), T12b (4), Pb (5)
            n_par = len(param_names)

            try:
                for i in range(n_par):
                    for j in range(i, n_par): # Upper triangle
                        corr = correlation_matrix[i, j]
                        f_out.write(f"  corr({param_names[i]}, {param_names[j]}) = {corr:.4f}\n")
                
                f_out.write("\nINTERPRETATION:\n")
                
                # Correlation: T12a (0) and Pa (1)
                corr_T12a_Pa = correlation_matrix[0, 1]
                if abs(corr_T12a_Pa) > 0.7:
                    f_out.write(f"  Warning: T12a and Pa are highly correlated ({corr_T12a_Pa:.3f})\n")
                    f_out.write("  Consider fixing one parameter or improving measurement for nucleus 1.\n")
                
                # Correlation: T12b (4) and Pb (5)
                corr_T12b_Pb = correlation_matrix[4, 5]
                if abs(corr_T12b_Pb) > 0.7:
                    f_out.write(f"  Warning: T12b and Pb are highly correlated ({corr_T12b_Pb:.3f})\n")
                    f_out.write("  Consider fixing one parameter or improving measurement for nucleus 2.\n")

                # Correlation: T12a (0) and Tbeam (3)
                corr_T12a_Tbeam = correlation_matrix[0, 3]
                if abs(corr_T12a_Tbeam) > 0.7:
                    f_out.write(f"  Warning: T12a and Tbeam are highly correlated ({corr_T12a_Tbeam:.3f})\n")
                    f_out.write("  This might indicate issues with beam time determination or fit stability.\n")

                # Correlation: T12b (4) and Tbeam (3)
                corr_T12b_Tbeam = correlation_matrix[4, 3]
                if abs(corr_T12b_Tbeam) > 0.7:
                    f_out.write(f"  Warning: T12b and Tbeam are highly correlated ({corr_T12b_Tbeam:.3f})\n")
                    f_out.write("  This might indicate issues with beam time determination or fit stability for nucleus 2.\n")

            except Exception as e:
                f_out.write(f"  (Correlation analysis failed: {e})\n\n")
        
        f_out.write("\n" + "="*70 + "\n")

    print(f"Correlation results appended to: {txt_output}")

    

    print("-----------------------------")
    print("PLOTTING")
    print("-----------------------------")

    plt.figure(figsize=(10, 6))

    # 1. Shaded Window (0-2 seconds)
    # plt.axvspan(0, 2, color='gray', alpha=0.1, hatch='///', label="Analysis Window")

    # 2. Data Points with Error Bars (using Poisson errors)
    # plt.errorbar(data_origin["x"], data_origin["y"], yerr=data_origin["yerr"], 
    #             fmt='o', color='lightblue', label="Data", markersize=4, alpha=0.6)
    
    plt.errorbar(data_origin["x"], data_origin["y"], 
                fmt='o', color='lightblue', label="Data", markersize=4, alpha=0.6)
    
    
    # plt.plot(scaled_x, rebinned_y, label="Data", color='lightblue', marker='o', linestyle='none')

    # errors = np.sqrt(rebinned_y)
    
    # plt.axvspan(0, 2, color='gray', alpha=0.1, hatch='///')


    plt.fill_between(data_origin["x"],
                     data_origin["y"] - data_origin["yerr"],
                     data_origin["y"] + data_origin["yerr"],
                     color='lightblue',
                     alpha=0.4)
    
    
    
    if not drainMode:

        # 3. Total Fit (Red)
        plt.plot(data["x"], fitted_total, '-', color='red', linewidth=2, label='Total Fit')

        # 4. Component A (Green)
        plt.plot(data["x"], fitted_a, '--', color='green', label=r'(A) $T_{1/2,a} = $'+ f' {T12a_fit[0]:.2f} ± {T12a_fit[1]:.2f} s ' + r'$\Phi$ = ' + f'{Pa_fit[0]:.0f}({Pa_fit[1]:.0f})')

        # 5. Component B (Purple)
        try:
            plt.plot(data["x"], fitted_b, '-.', color='purple', label=r'(B) $T_{1/2,b} = $'+ f' {T12b_fit[0]:.2f} ± {T12b_fit[1]:.2f} s ' + r'$\Phi$ = ' + f'{Pb_fit[0]:.0f}({Pb_fit[1]:.0f})')
        except:
            pass

        # 6. Background (Dotted Black)
        plt.axhline(bg[0], linestyle=":", color="black", label="Background " + f'{bg[0]:.0f} ± {bg[1]:.0f}')

        plt.axhline(bg[0], linestyle=":", color="black", label="Chi2/ndf = " + f'{chi2_ndf:.2f}')

    # Formatting
    plt.xlabel('Time (s)')
    plt.ylabel('Counts')
    plt.title(f'Model {conf.model}')
    plt.legend(loc='upper right')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)

    # Adjust limits if needed (similar to your 190-260 range)
    if drainMode:
        plt.ylim(min(data["y"])*0.9, max(data["y"])*1.1)
    else:
        plt.ylim(bg[0]*0.8, fitted_total.max()*1.2)

    plt.tight_layout()
    plt.savefig(f"{output_folder}/bateman2_fit_plot.png", dpi=300)
    plt.show()
        
    

if __name__ == "__main__":
    main()
