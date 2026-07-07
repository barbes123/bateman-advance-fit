#!/usr/bin/env python3
import ROOT
import numpy as np
from math import log, exp
from datetime import datetime
import os, json, shutil
from TConfig import TConfig
from bateman import BatemanFit, BatemanFit2



print("# --------------------------------")
print("#     BATEMAN MODEL for 2 nuclei  ")
print("#     CERN ROOT MINUT-2           ")
print("# --------------------------------")

# -----------------------------
# USER PARAMETERS
# -----------------------------

# conf_file = "config_neutron.json"
conf_file = "config_cycle.json"

conf = TConfig.from_json(conf_file)
print(conf)

# -----------------------------
# OUTPUT SETUP
# -----------------------------
output_folder = "fit_results_neutron2"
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
else:
    print(f"Invalid conf.rebin value {conf.rebin}, skipping conf.rebinning")

# Enable proper errors
h1.Sumw2()

fit_func2 = ROOT.TF1(
    "fit_func2",
    BatemanFit2(),
    conf.fit_limits[0],
    conf.fit_limits[1],
    6
)

def set_func_pars_init(par, limits, func):
    name = func.GetParName(par)
    func.SetParameter(par, (limits[0]))
    func.SetParLimits(par, limits[1], limits[2])
    if limits[3]:  # If fixed
        func.FixParameter(par, limits[0])
    print(f"Parameter {par} {name} initials set to {limits[0]}, {limits[1]} {'(fixed)' if limits[2] else ''}")
    


fit_func2.SetParNames("T1/2a", "Pa", "B", 'Tbeam', "T1/2b", "Pb")
set_func_pars_init(0, conf.t12a_pars, fit_func2)
set_func_pars_init(1, conf.phia_pars,fit_func2)
set_func_pars_init(2, conf.bg_pars, fit_func2)
set_func_pars_init(3, conf.tbeam_pars, fit_func2)
set_func_pars_init(4, conf.t12b_pars, fit_func2)
set_func_pars_init(5, conf.phib_pars, fit_func2)



ROOT.Math.MinimizerOptions.SetDefaultMinimizer("Minuit2")

# -----------------------------
# FIT
# -----------------------------
fit_result = h1.Fit(fit_func2, "R S")

# -----------------------------
# EXTRACT RESULTS
# -----------------------------
T12a = fit_func2.GetParameter(0)
T12a_err = fit_func2.GetParError(0)
Pa = fit_func2.GetParameter(1)
Pa_err = fit_func2.GetParError(1)
B = fit_func2.GetParameter(2)
B_err = fit_func2.GetParError(2)
Tbeam_fit = fit_func2.GetParameter(3)
Tbeam_err = fit_func2.GetParError(3)

T12b = fit_func2.GetParameter(4)
T12b_err = fit_func2.GetParError(4)
Pb = fit_func2.GetParameter(5)
Pb_err = fit_func2.GetParError(5)

chi2 = fit_func2.GetChisquare()
ndf = fit_func2.GetNDF()
chi2_ndf = chi2/ndf if ndf > 0 else 0

# -----------------------------
# PRINT TO SCREEN
# -----------------------------
print(f"\n{'='*60}")
print(f"FIT RESULTS - Neutron Curve keV")
print(f"{'='*60}")
print(f"Half-life (Nucleus 1) = {T12a:.4f} ± {T12a_err:.4f} s")
print(f"Tbeam     = {Tbeam_fit:.4f} ± {Tbeam_err:.4f} s")
print(f"P (production Nucleus 1) = {Pa:.2f} ± {Pa_err:.2f}")
print(f"B (background) = {B:.2f} ± {B_err:.2f}")

print(f"Half-life (Nucleus 2) = {T12b:.4f} ± {T12a_err:.4f} s")
print(f"P (production Nucleus 2) = {Pb:.2f} ± {Pa_err:.2f}")

print(f"Chi2/NDF = {chi2:.2f}/{ndf} = {chi2_ndf:.2f}")
print(f"Fit status: {fit_result.Status()} (0=success)")
print(f"{'='*60}\n")


# -----------------------------
# SAVE RESULTS TO TEXT FILE
# -----------------------------
with open(txt_output, 'w') as f_out:
    f_out.write("="*70 + "\n")
    f_out.write(f"FIT RESULTS - Neutron Curve 2 Nuclei\n")
    f_out.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f_out.write("="*70 + "\n\n")
    
    f_out.write("INPUT PARAMETERS:\n")
    f_out.write(f"  Input file: {conf.filename}\n")
    f_out.write(f"  Histogram: {conf.h1_name}\n")
    f_out.write(f"  conf.rebin: {conf.rebin}\n")    
    f_out.write(f"  Beam time (initial guess): {conf.tbeam_pars[0]} - {conf.tbeam_pars[1]} s\n")    
    f_out.write(f"  Cycle time: {conf.Tcycle} s\n")
    
    f_out.write("FIT RESULTS:\n")
    f_out.write(f"  nucleus 1: Half-life (T1/2): {T12a:.6f} ± {T12a_err:.6f} s\n")
    f_out.write(f"  nucleus 1: Production rate (P): {Pa:.6f} ± {Pa_err:.6f}\n")
    f_out.write(f"  nucleus 2: Half-life (T1/2): {T12b:.6f} ± {T12b_err:.6f} s\n")
    f_out.write(f"  nucleus 2: roduction rate (P): {Pb:.6f} ± {Pb_err:.6f}\n")
    f_out.write(f"  Tbeam (fit): {Tbeam_fit:.6f} ± {Tbeam_err:.6f} s\n")
    f_out.write(f"  Background (B): {B:.6f} ± {B_err:.6f}\n\n")
    
    f_out.write("GOODNESS OF FIT:\n")
    f_out.write(f"  Chi-squared: {chi2:.4f}\n")
    f_out.write(f"  Degrees of freedom: {ndf}\n")
    f_out.write(f"  Chi2/NDF: {chi2_ndf:.4f}\n")
    f_out.write(f"  Fit status: {fit_result.Status()} (0=success)\n\n")
    
    # Add correlation matrix
    f_out.write("CORRELATION MATRIX:\n")
    if fit_result:
        try:
            n_par = fit_func2.GetNpar()
            param_names = ["T12a", "Pa", "T12b", "Pb", "Tbeam", "B"]
            
            # Ensure param_names list matches the actual number of parameters
            if len(param_names) < n_par:
                param_names.extend([f"par{i}" for i in range(len(param_names), n_par)])
            elif len(param_names) > n_par:
                param_names = param_names[:n_par]

            for i in range(n_par):
                for j in range(i, n_par): # Only print upper triangle of the matrix
                    corr = fit_result.Correlation(i, j)
                    f_out.write(f"  corr({param_names[i]}, {param_names[j]}) = {corr:.4f}\n")
            f_out.write("\n")
            
            # Add interpretation
            f_out.write("INTERPRETATION:\n")
            # Assuming parameter order: T12a (0), Pa (1), T12b (2), Pb (3), Tbeam (4), B (5)
            
            if n_par >= 2:
                corr_T12a_Pa = fit_result.Correlation(0, 1)
                if abs(corr_T12a_Pa) > 0.7:
                    f_out.write(f"  Warning: T12a and Pa are highly correlated ({corr_T12a_Pa:.3f})\n")
                    f_out.write("  Consider fixing one parameter or improving measurement for nucleus 1.\n")
            
            if n_par >= 4:
                corr_T12b_Pb = fit_result.Correlation(2, 3)
                if abs(corr_T12b_Pb) > 0.7:
                    f_out.write(f"  Warning: T12b and Pb are highly correlated ({corr_T12b_Pb:.3f})\n")
                    f_out.write("  Consider fixing one parameter or improving measurement for nucleus 2.\n")

            if n_par >= 5:
                corr_T12a_Tbeam = fit_result.Correlation(0, 4)
                if abs(corr_T12a_Tbeam) > 0.7:
                    f_out.write(f"  Warning: T12a and Tbeam are highly correlated ({corr_T12a_Tbeam:.3f})\n")
                    f_out.write("  This might indicate issues with beam time determination or fit stability.\n")

                corr_T12b_Tbeam = fit_result.Correlation(2, 4)
                if abs(corr_T12b_Tbeam) > 0.7:
                    f_out.write(f"  Warning: T12b and Tbeam are highly correlated ({corr_T12b_Tbeam:.3f})\n")
                    f_out.write("  This might indicate issues with beam time determination or fit stability for nucleus 2.\n")

            # Add more specific correlation checks as needed
            
        except Exception as e:
            f_out.write(f"  (Correlation matrix not fully available: {e})\n\n")
    else:
        f_out.write("  (Correlation matrix not available - fit result is None)\n\n")
    
    f_out.write("\n" + "="*70 + "\n")

print(f"Results saved to: {txt_output}")

# ----------------------------- 
# CREATE TH1F WITH FIT RESULTS 
# ----------------------------- 
# Create a histogram to store fit results
# We need 15 bins for T12a, T12a_err, Pa, Pa_err, T12b, T12b_err, Pb, Pb_err, Tbeam, Tbeam_err, B, B_err, Chi2, NDF, Chi2/NDF
num_bins = 15
h_fit_results = ROOT.TH1F("h_fit_results", "Fit Results Summary", num_bins, 0, num_bins)

# Set bin labels
h_fit_results.GetXaxis().SetBinLabel(1, "T1/2a (s)")
h_fit_results.GetXaxis().SetBinLabel(2, "T1/2a_err")
h_fit_results.GetXaxis().SetBinLabel(3, "Pa")
h_fit_results.GetXaxis().SetBinLabel(4, "Pa_err")
h_fit_results.GetXaxis().SetBinLabel(5, "T1/2b (s)")
h_fit_results.GetXaxis().SetBinLabel(6, "T1/2b_err")
h_fit_results.GetXaxis().SetBinLabel(7, "Pb")
h_fit_results.GetXaxis().SetBinLabel(8, "Pb_err")
h_fit_results.GetXaxis().SetBinLabel(9, "Tbeam (s)")
h_fit_results.GetXaxis().SetBinLabel(10, "Tbeam_err")
h_fit_results.GetXaxis().SetBinLabel(11, "B")
h_fit_results.GetXaxis().SetBinLabel(12, "B_err")
h_fit_results.GetXaxis().SetBinLabel(13, "Chi2")
h_fit_results.GetXaxis().SetBinLabel(14, "NDF")
h_fit_results.GetXaxis().SetBinLabel(15, "Chi2/NDF")

# Set bin content and errors
h_fit_results.SetBinContent(1, T12a)
h_fit_results.SetBinError(1, T12a_err)
h_fit_results.SetBinContent(2, T12a_err) # Storing error explicitly for display
h_fit_results.SetBinContent(3, Pa)
h_fit_results.SetBinError(3, Pa_err)
h_fit_results.SetBinContent(4, Pa_err) # Storing error explicitly for display

h_fit_results.SetBinContent(5, T12b)
h_fit_results.SetBinError(5, T12b_err)
h_fit_results.SetBinContent(6, T12b_err) # Storing error explicitly for display
h_fit_results.SetBinContent(7, Pb)
h_fit_results.SetBinError(7, Pb_err)
h_fit_results.SetBinContent(8, Pb_err) # Storing error explicitly for display

h_fit_results.SetBinContent(9, Tbeam_fit)
h_fit_results.SetBinError(9, Tbeam_err)
h_fit_results.SetBinContent(10, Tbeam_err) # Storing error explicitly for display

h_fit_results.SetBinContent(11, B)
h_fit_results.SetBinError(11, B_err)
h_fit_results.SetBinContent(12, B_err) # Storing error explicitly for display

h_fit_results.SetBinContent(13, chi2)
h_fit_results.SetBinContent(14, ndf)
h_fit_results.SetBinContent(15, chi2_ndf)


# -----------------------------
# PLOT
# -----------------------------
c1 = ROOT.TCanvas("c1", f"Fit for Neutron 2 nuclei", 800, 600)

h1.SetTitle(f"Time spectrum with Bateman fit Neutron Curve")
h1.GetXaxis().SetTitle("Time (s)")
h1.GetYaxis().SetTitle("Counts")
h1.SetMarkerStyle(21)

h1.SetLineColor(ROOT.kBlue)
h1.SetMarkerColor(ROOT.kBlue)
h1.SetMarkerSize(0.6)
h1.GetXaxis().SetRangeUser(0, conf.Tcycle)

h1.Draw("E")
fit_func2.Draw("SAME")

# Draw background line: TLine(x1, y1, x2, y2) 
# -----------------------------

bg_line = ROOT.TLine(conf.fit_limits[0], B, conf.fit_limits[1], B)
bg_line.SetLineColor(ROOT.kBlack)
bg_line.Draw()

# Draw Expos
# -----------------------------

bateman_model = BatemanFit()

fA = ROOT.TF1("fA", bateman_model, conf.fit_limits[0], conf.fit_limits[1], 4)
fB = ROOT.TF1("fB", bateman_model, conf.fit_limits[0], conf.fit_limits[1], 4)

fA.SetParameters(T12a, Pa, B, Tbeam_fit)
fB.SetParameters(T12b, Pb, B, Tbeam_fit)

fA.SetLineColor(ROOT.kOrange+2)
fA.SetLineStyle(2)
fA.SetLineWidth(3)

fB.SetLineColor(ROOT.kGreen+2)
fB.SetLineStyle(2)
fB.SetLineWidth(3)

fA.Draw("SAME")
fB.Draw("SAME")


# Add statistics box
stats_box = ROOT.TPaveText(0.45, 0.70, 0.88, 0.88, "NDC")#was 0.65
stats_box.AddText(f"T_{{1/2}}^{{1}} = {T12a:.3f} #pm {T12a_err:.3f} s; #Phi {Pa:.0f} ({Pa_err:.0f}) ")
stats_box.AddText(f"T_{{1/2}}^{{2}} = {T12b:.3f} #pm {T12a_err:.3f} s; #Phi {Pb:.0f} ({Pb_err:.0f}) ")
stats_box.AddText(f"T_{{beam}} = {Tbeam_fit:.3f} #pm {Tbeam_err:.3f} s")
stats_box.AddText(f"#chi^{{2}}/NDF = {chi2:.1f}/{ndf} = {chi2_ndf:.2f}")
stats_box.SetFillColor(0)
stats_box.SetBorderSize(1)
stats_box.Draw()

c1.SaveAs(png_output)

# -----------------------------
# RESIDUALS
# -----------------------------
h_res = h1.Clone("h_res")
h_res.Reset()

pull_mean = 0
pull_rms = 0
n_points = 0

for i in range(1, h1.GetNbinsX()+1):
    x = h1.GetBinCenter(i)
    y = h1.GetBinContent(i)
    err = h1.GetBinError(i)
 
    if err == 0:
        h_res.SetBinContent(i, 0)
        continue

    y_fit = fit_func2.Eval(x)
    pull = (y - y_fit)/err
    h_res.SetBinContent(i, pull)
    
    pull_mean += pull
    pull_rms += pull*pull
    n_points += 1

if n_points > 0:
    pull_mean /= n_points
    pull_rms = np.sqrt(pull_rms/n_points - pull_mean*pull_mean)

c2 = ROOT.TCanvas("c2", f"Residuals for Neutron Fit", 800, 400)
h_res.SetTitle(f"Residuals (pulls) - Neutron Fit")
h_res.GetYaxis().SetTitle("(Data-Fit)/#sigma")
h_res.Draw("E")

# Add pull statistics to canvas
pull_box = ROOT.TPaveText(0.65, 0.75, 0.88, 0.88, "NDC")
pull_box.AddText(f"Pull mean = {pull_mean:.3f}")
pull_box.AddText(f"Pull RMS = {pull_rms:.3f}")
pull_box.SetFillColor(0)
pull_box.SetBorderSize(1)
pull_box.Draw()

c2.SaveAs(png_residuals)



# ----------------------------- 
# CORRELATION PLOT (if fit_result exists) 
# ----------------------------- 
if fit_result:
    try:
        c3 = ROOT.TCanvas("c3", f"Correlations for Neutron Activity 2 nuclei", 600, 600)
        
        # Draw correlation matrix as a histogram
        n_par = fit_func2.GetNpar()
        h_corr = ROOT.TH2F("h_corr", "Correlation Matrix", n_par, 0, n_par, n_par, 0, n_par)
        
        # Define parameter names based on their expected order in fit_func2
        # Assuming the order is: T12a, Pa, T12b, Pb, Tbeam, B
        param_names = ["T12a", "Pa", "T12b", "Pb", "Tbeam", "B"]
        
        # Adjust param_names list if n_par is different (e.g., more parameters or fewer)
        if len(param_names) < n_par:
            param_names.extend([f"par{i}" for i in range(len(param_names), n_par)])
        elif len(param_names) > n_par:
            param_names = param_names[:n_par]

        for i in range(n_par):
            for j in range(n_par):
                corr = fit_result.Correlation(i, j)
                h_corr.SetBinContent(i+1, j+1, corr)
                
                # Set bin labels for both X and Y axes
                h_corr.GetXaxis().SetBinLabel(i+1, param_names[i])
                h_corr.GetYaxis().SetBinLabel(j+1, param_names[j])
        
        h_corr.SetTitle(f"Correlation Matrix - Neutron Curve 2 Nuclei")
        h_corr.SetZTitle("Correlation coefficient")
        h_corr.Draw("COLZ TEXT")
        
        c3.SaveAs(png_correlation)
        print(f"Correlation plot saved to: {png_correlation}")
    except Exception as e:
        print(f"Could not create correlation plot: {e}")



# -----------------------------
# SAVE OUTPUT ROOT FILE
# -----------------------------
out = ROOT.TFile(root_output, "RECREATE")
h1.Write()
h_res.Write()
fit_func2.Write()
h_fit_results.Write()

# Also save as TH1F with a name including the energy
h1.SetName(f"h1_neutron")
h1.Write()

# Save the correlation matrix if available
if fit_result:
    try:
        n_par = fit_func2.GetNpar()
        h_corr_matrix = ROOT.TH2F("correlation_matrix", "Correlation Matrix", 
                                   n_par, 0, n_par, n_par, 0, n_par)
        for i in range(n_par):
            for j in range(n_par):
                h_corr_matrix.SetBinContent(i+1, j+1, fit_result.Correlation(i, j))
        h_corr_matrix.Write()
    except:
        pass

out.Close()

print(f"\n{'='*60}")
print(f"All files saved in folder: {output_folder}/")
print(f"  - {txt_output}")
print(f"  - {root_output}")
print(f"  - {png_output}")
print(f"  - {png_residuals}")
if fit_result:
    print(f"  - {png_correlation}")
print(f"{'='*60}")
