from scipy.optimize import curve_fit
import numpy as np


def set_fit_param_for_1nucleus(conf, ta = None):
    
    t12a_pars = list(conf.t12a_pars) if ta is None else [ta, ta, ta, True]
    
    
    def get_bounds(pars):    
    
        if not (pars[1] <= pars[0] <= pars[2]):
            print(f"get_bounds: Value {pars[0]} of a parameter is outside its range ({pars[1]}; {pars[2]})")
            # exit()
            
        
        val = pars[0]
        is_fixed = pars[3]
        if is_fixed:
            return val, val + 1e-10  # Locked
        else:       
            return pars[1], pars[2]
        
   
    lower_bounds = []
    upper_bounds = []

    params_to_bound = [
        t12a_pars,
        conf.phia_pars,
        conf.bg_pars,
        conf.tbeam_pars,
    ]

    for p in params_to_bound:
        low, high = get_bounds(p)
        lower_bounds.append(low)
        upper_bounds.append(high)

    bounds = (lower_bounds, upper_bounds)

    initial_guess = [
        t12a_pars[0],
        conf.phia_pars[0],
        conf.bg_pars[0],
        conf.tbeam_pars[0],
    ]
    
    return initial_guess, bounds


def set_fit_params_for_2nuclei(conf, ta = None, tb = None):
    
    t12a_pars = list(conf.t12a_pars) if ta is None else [ta, ta, ta, True]
    t12b_pars = list(conf.t12b_pars) if tb is None else [tb, tb, tb, True]
    
    
    def get_bounds(pars):    
    
        if not (pars[1] <= pars[0] <= pars[2]):
            print(f"get_bounds: Value {pars[0]} of a parameter is outside its range ({pars[1]}; {pars[2]})")
            # exit()
            
        
        val = pars[0]
        is_fixed = pars[3]
        if is_fixed:
            return val, val + 1e-10  # Locked
        else:       
            return pars[1], pars[2]
        
   
    lower_bounds = []
    upper_bounds = []

    params_to_bound = [
        t12a_pars,
        conf.phia_pars,
        conf.bg_pars,
        conf.tbeam_pars,
        t12b_pars,
        conf.phib_pars
    ]


    for p in params_to_bound:
        low, high = get_bounds(p)
        lower_bounds.append(low)
        upper_bounds.append(high)

    bounds = (lower_bounds, upper_bounds)

    initial_guess = [
        t12a_pars[0],
        conf.phia_pars[0],
        conf.bg_pars[0],
        conf.tbeam_pars[0],
        t12b_pars[0],
        conf.phib_pars[0]
    ]
    
    return initial_guess, bounds


def DoFit(conf, bateman_model, data, initial_guess = None, bounds = None):

    if (initial_guess == None or bounds == None):
        if (conf.model == "FitBateman1Iso_py"):
            initial_guess, bounds = set_fit_param_for_1nucleus(conf)   
        else:   
            initial_guess, bounds = set_fit_params_for_2nuclei(conf)         

    # if conf.fit_limits:
    #     data =  {
    #     "x": data["x"][(data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])],
    #     "y": data["y"][(data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])],
    #     "yerr": np.sqrt(data["y"])[(data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])]
    # } 
    if conf.fit_limits:
        mask = (data["x"] >= conf.fit_limits[0]) & (data["x"] <= conf.fit_limits[1])
        data = {
            "x": data["x"][mask],
            "y": data["y"][mask],
            "yerr": np.sqrt(data["y"][mask]) # Safe square root of the sliced data
        }
            
    if any(len(v) == 0 for v in data.values()):
        print("Data dictionary is empty, check the configuration json file (name of histo, limits, time units)")            
        exit()

    params, cov = curve_fit(
        bateman_model,
        data["x"],
        data["y"],
        sigma=data["yerr"],
        absolute_sigma=True,
        p0=initial_guess,
        bounds=bounds,
        maxfev=20000  
    )

    fit_total = bateman_model(data["x"], *params)
    return params, cov, fit_total, data