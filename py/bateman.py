from math import log, exp
import numpy as np


def SetModel(model_name):
    if model_name == "FitBateman1Iso_root":
        return FitBateman1Iso_py()
    elif model_name == "FitBateman1Iso_py":
        return FitBateman1Iso_py()
    elif model_name == "FitBateman2Iso_root":
        return FitBateman2Iso_root()
    elif model_name == "FitBateman2IsoIndependent_py":
        return FitBateman2IsoIndependent_py()
    elif model_name == "FitBatemanFit2IsoChain_py":
        return FitBatemanFit2IsoChain_py()
    elif model_name == "Fit2IsoIndependentApp_py":
        return Fit2IsoIndependentApp_py()
    else:
        raise ValueError(f"Unknown model name: {model_name}")


# -----------------------------
# BATEMAN MODEL for 1  nucleus
# -----------------------------   

class FitBateman1Iso_root:    
    
    def __init__(self):
        self.name = "FitBateman1Iso_root"
        # Simple initialization, nothing needed
        pass   
    
    def __call__(self, x, par):
        t = x[0]

        T12   = par[0]
        P     = par[1]
        B     = par[2]
        Tbeam = par[3]

        lam = log(2) / T12

        # Protect against unphysical values
        if Tbeam <= 0:
            return 0

        if t <= Tbeam:
            N = P/lam * (1 - exp(-lam * t))
        else:
            N_end = P/lam * (1 - exp(-lam * Tbeam))
            N = N_end * exp(-lam * (t - Tbeam))

        return N*lam + B


class FitBateman1Iso_py:
    def __init__(self):
        # Simple initialization, nothing needed
        self.name = "FitBateman1Iso_py"
        pass   
    
    def __call__(self, x, T12, P, B, Tbeam):
        # x is the array of time values
        t = x

        # Avoid division by zero if T12 is 0
        if T12 <= 0:
            return np.full_like(t, B)

        lam = np.log(2) / T12

        # Activity during beam-on (t <= Tbeam)
        act_on = P * (1 - np.exp(-lam * t))
        
        # Activity during beam-off (t > Tbeam)
        N_end = P / lam * (1 - np.exp(-lam * Tbeam))
        act_off = lam * N_end * np.exp(-lam * (t - Tbeam))

        # Combine using numpy.where for vectorized performance
        return np.where(t <= Tbeam, act_on, act_off) + B



# -----------------------------
# BATEMAN MODEL for 2 nuclei
# -----------------------------    
    
class FitBateman2Iso_root:
    # Decay of 2 independent states populated by the beam
    # Isotopes do not decay to one another
    
    def __init__(self):
        # Simple initialization, nothing needed
        self.name = "FitBateman2Iso_root"
        pass   
    
    
    def __call__(self, x, par):
        t = x[0]

        T12a   = par[0]
        Pa     = par[1]
        B      = par[2]
        Tbeam  = par[3]
        T12b   = par[4]
        Pb     = par[5]

        lam1 = log(2) / T12a
        lam2 = log(2) / T12b

        # Protect against unphysical values
        if Tbeam <= 0:
            return 0

        if t <= Tbeam:
            N1 = Pa/lam1 * (1 - exp(-lam1 * t))
            N2 = Pb/lam2 * (1 - exp(-lam2 * t))
        else:
            N_end1 = Pa/lam1 * (1 - exp(-lam1 * Tbeam))
            N_end2 = Pb/lam2 * (1 - exp(-lam2 * Tbeam))
            N1 = N_end1 * exp(-lam1 * (t - Tbeam))
            N2 = N_end2 * exp(-lam2 * (t - Tbeam))


        return lam1*N1 + lam2*N2 + B
    
    
class FitBateman2IsoIndependent_py:
    def __init__(self):
        self.name = "FitBateman2IsoIndependent_py"   
        pass

    def __call__(self, t, T12a, Pa, B, Tbeam, T12b, Pb):
        lam1 = log(2) / T12a
        lam2 = log(2) / T12b

        # Protect against unphysical values
        if Tbeam <= 0:
            return 0

        t = np.array(t)

        result = np.zeros_like(t)

        # Beam ON region
        mask_on = t <= Tbeam
        t_on = t[mask_on]

        N1_on = Pa / lam1 * (1 - np.exp(-lam1 * t_on))
        N2_on = Pb / lam2 * (1 - np.exp(-lam2 * t_on))

        result[mask_on] = lam1 * N1_on + lam2 * N2_on + B

        # Beam OFF region
        mask_off = t > Tbeam
        t_off = t[mask_off]

        N_end1 = Pa / lam1 * (1 - np.exp(-lam1 * Tbeam))
        N_end2 = Pb / lam2 * (1 - np.exp(-lam2 * Tbeam))

        N1_off = N_end1 * np.exp(-lam1 * (t_off - Tbeam))
        N2_off = N_end2 * np.exp(-lam2 * (t_off - Tbeam))

        result[mask_off] = lam1 * N1_off + lam2 * N2_off + B

        return result
    
class FitBatemanFit2IsoChain_py:
    def __init__(self):
        self.name = "FitBatemanFit2IsoChain_py"
        pass

    def __call__(self, t, T12a, Pa, B, Tbeam, T12b, Pb):

        lam1 = log(2) / T12a
        lam2 = log(2) / T12b

        if Tbeam <= 0:
            return np.zeros_like(t)

        t = np.array(t, dtype=float)
        result = np.zeros_like(t)

        eps = 1e-12
        if abs(lam2 - lam1) < eps:
            lam2 += eps

        # =========================
        # BEAM ON
        # =========================
        mask_on = t <= Tbeam
        t_on = t[mask_on]

        # isotope 1 (same as before)
        N1_on = (Pa / lam1) * (1 - np.exp(-lam1 * t_on))

        # isotope 2:
        # 1) direct beam production
        N2_direct = (Pb / lam2) * (1 - np.exp(-lam2 * t_on))

        # 2) feeding from decay of isotope 1 (Bateman term)
        N2_feed = (
            Pa / (lam2 - lam1)
            * (
                (1 - np.exp(-lam1 * t_on))
                - (lam1 / lam2) * (1 - np.exp(-lam2 * t_on))
            )
        )

        N2_on = N2_direct + N2_feed

        result[mask_on] = lam1 * N1_on + lam2 * N2_on + B

        # =========================
        # BEAM OFF
        # =========================
        mask_off = t > Tbeam
        t_off = t[mask_off] - Tbeam

        # end-of-beam populations
        N_end1 = (Pa / lam1) * (1 - np.exp(-lam1 * Tbeam))

        N_end2_direct = (Pb / lam2) * (1 - np.exp(-lam2 * Tbeam))

        N_end2_feed = (
            Pa / (lam2 - lam1)
            * (
                (1 - np.exp(-lam1 * Tbeam))
                - (lam1 / lam2) * (1 - np.exp(-lam2 * Tbeam))
            )
        )

        N_end2 = N_end2_direct + N_end2_feed

        # isotope 1 decay
        N1_off = N_end1 * np.exp(-lam1 * t_off)

        # isotope 2: decay + continued feeding from isotope 1 decay
        N2_off = (
            N_end2 * np.exp(-lam2 * t_off)
            + (lam1 * N_end1 / (lam2 - lam1))
            * (np.exp(-lam1 * t_off) - np.exp(-lam2 * t_off))
        )

        result[mask_off] = lam1 * N1_off + lam2 * N2_off + B

        return result   
    
    
class Fit2IsoIndependentApp_py:
    def __init__(self):
        self.name = "Fit2IsoIndependentApp_py"
        pass
    
    
    # def __call__(self, t, Pa, T12a, Pb, T12b, B, Tbeam):
    def __call__(self, t, T12a, Pa, B, Tbeam, T12b, Pb):

        """
        Double exponential function: A1*(1-exp(-λ1*x))*exp(-λ1*x) + A2*(1-exp(-λ2*x))*exp(-λ2*x) + background
        
        Parameters:
        -----------
        x : array-like
            Input values
        A1 : float
            Amplitude of first component
        lambda1 : float
            Rate constant of first component
        A2 : float
            Amplitude of second component
        lambda2 : float
            Rate constant of second component
        background : float
            Constant background offset
        Tbeams is not explicitly included in this approximation
            
        Returns:
        --------
        numpy.ndarray
            Function values at x
        """
        
        lambda1 = log(2) / T12a
        lambda2 = log(2) / T12b       
                
        t = np.array(t, dtype=float)
        
        # Avoid overflow
        lambda1_x = np.clip(lambda1 * t, -50, 50)
        lambda2_x = np.clip(lambda2 * t, -50, 50)
        
        # Independent components
        term1 = Pa * (1 - np.exp(-lambda1_x)) * np.exp(-lambda1_x)
        term2 = Pb * (1 - np.exp(-lambda2_x)) * np.exp(-lambda2_x)
        
        return term1 + term2 + B