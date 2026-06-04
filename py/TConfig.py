import json

class TConfig:
    """Configuration class for Bateman fit parameters"""
    
    def __init__(self, filename, h1_name, h2_name, rebin, Tcycle, tbeam_pars, t12a_pars, phia_pars, t12b_pars, phib_pars, bg_pars, fit_limits, n_cycles, outfolder, model, mode):
        self.filename = filename
        self.h1_name = h1_name
        self.h2_name = h2_name
        self.rebin = rebin
        self.Tcycle = Tcycle
        self.tbeam_pars = tbeam_pars
        self.t12a_pars = t12a_pars
        self.phia_pars = phia_pars
        self.t12b_pars = t12b_pars
        self.phib_pars = phib_pars
        self.bg_pars = bg_pars
        self.fit_limits = fit_limits
        self.n_cycles = n_cycles
        self.outfolder = outfolder
        self.model = model
        self.mode = mode
    
    @classmethod
    def from_json(cls, config_file):
        """Create TConfig instance from a JSON file"""
        with open(config_file, "r") as f:
            cfg = json.load(f)
        
        return cls(
            filename=cfg["filename"],
            h1_name=cfg.get("h1_name", ""),
            h2_name=cfg.get("h2_name", ""),
            outfolder=cfg.get("outfolder", "default"),
            rebin=cfg["rebin"],
            Tcycle=cfg["Tcycle"],
            tbeam_pars=cfg["Tbeam"],
            t12a_pars=cfg["T12a"],
            phia_pars=cfg["Phia"],
            t12b_pars=cfg["T12b"],
            phib_pars=cfg["Phib"],
            bg_pars=cfg["bg"],
            fit_limits=cfg["FitLimits"],
            n_cycles = cfg.get("n_cycles", 1000),
            model = cfg.get("model", "default"),
            mode = cfg.get("mode","single")
        )
    
    # @classmethod
    # def from_dict(cls, cfg):
    #     """Create TConfig instance from a dictionary"""
    #     return cls(
    #         filename=cfg["filename"],
    #         h1_name=cfg["h1_name"],
    #         h2_name=cfg["h2_name"],
    #         rebin=cfg["rebin"],
    #         Tcycle=cfg["Tcycle"],
    #         tbeam_pars=cfg["Tbeam"],
    #         t12a_pars=cfg["T12a"],
    #         phia_pars=cfg["Phia"],
    #         t12b_pars=cfg["T12b"],
    #         phib_pars=cfg["Phib"],
    #         bg_pars=cfg["bg"],
    #         fit_limits=cfg["FitLimits"],
    #         n_cycles = cfg.get("n_cycles", 0)

    #     )
    
    def __str__(self):
        """Pretty string representation of configuration"""
        output = []
        output.append("\n" + "-" * 40)
        output.append("CONFIGURATION PARAMETERS")
        output.append("-" * 40)
        output.append(f"{'filename:':<15} {self.filename}")
        output.append(f"{'outfolder:':<15} {self.outfolder}")
        output.append(f"{'h1_name:':<15} {self.h1_name}")
        output.append(f"{'Model:':<15} {self.model}")
        output.append(f"{'rebin:':<15} {self.rebin}")
        output.append(f"{'Tcycle:':<15} {self.Tcycle}")
        output.append(f"{'Tbeam:':<15} {self.tbeam_pars}")
        output.append(f"{'Mode:':<15} {self.mode}")
        output.append(f"{'T12a:':<15} {self.t12a_pars}")
        output.append(f"{'T12b:':<15} {self.t12b_pars}")
        output.append(f"{'Phi:':<15} {self.phia_pars}")        
        output.append(f"{'Phib:':<15} {self.phib_pars}")
        output.append(f"{'bg:':<15} {self.bg_pars}")
        output.append(f"{'FitLimits:':<15} {self.fit_limits}")
        output.append("-" * 40 + "\n")
        return "\n".join(output)
    
    def __repr__(self):
        """Representation for debugging"""
        return (f"TConfig(filename={self.filename!r}, h1_name={self.h1_name!r}, "
                f"rebin={self.rebin!r}, Tcycle={self.Tcycle!r}, "
                f"tbeam_pars={self.tbeam_pars!r}, t12a_pars={self.t12a_pars!r}, "
                f"phia_pars={self.phia_pars!r}, t12b_pars={self.t12b_pars!r}, "
                f"phib_pars={self.phib_pars!r}, bg_pars={self.bg_pars!r}, "
                f"fit_limits={self.fit_limits!r})")
    
    def update(self, **kwargs):
        """Update parameters with keyword arguments"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: {key} is not a valid parameter")
    
    def to_dict(self):
        """Convert configuration to dictionary"""
        return {
            'filename': self.filename,
            'h1_name': self.h1_name,
            'rebin': self.rebin,
            'Tcycle': self.Tcycle,
            'tbeam_pars': self.tbeam_pars,
            't12a_pars': self.t12a_pars,
            'phia_pars': self.phia_pars,
            't12b_pars': self.t12b_pars,
            'phib_pars': self.phib_pars,
            'bg_pars': self.bg_pars,
            'fit_limits': self.fit_limits,
            'n_cycles': self.n_cycles        
        } 
    
