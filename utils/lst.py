"""
utils/lst.py
============
Land Surface Temperature (LST) computation pipeline.

Implements the exact equations from the paper:

  Step 1 – TOA Spectral Radiance
  --------------------------------
      L_lambda = ML x Qcal + AL

      where:
          ML   = Band-specific multiplicative rescaling factor (from MTL file)
          AL   = Band-specific additive rescaling factor
          Qcal = Digital Number (DN) of the thermal band

  Step 2 – Top-of-Atmosphere Brightness Temperature
  ---------------------------------------------------
      BT = K2 / ln(K1 / L_lambda + 1) ? 273.15   [?C]

      where:
          K1, K2 = Landsat 8 Band 10 thermal constants
                   K1 = 774.8853 W/(m2·sr·µm)
                   K2 = 1321.0789 K

  Step 3 – Proportion of Vegetation
  ------------------------------------
      Pv = [(NDVI - NDVImin) / (NDVImax - NDVImin)]2

  Step 4 – Land Surface Emissivity (epsilon)
  --------------------------------------
      epsilon = 0.004 x Pv + 0.986

      (NDVI-threshold emissivity model, Sobrino et al. 2004)

  Step 5 – Land Surface Temperature
  ------------------------------------
      LST = BT / (1 + (lambda x BT / rho) x ln(epsilon))   [°C]

      where:
          lambda  = wavelength of emitted radiance (10.8 µm for Band 10)
          rho  = h x c / sigma = 14388 µm·K
               (h = Planck constant, c = speed of light, sigma = Boltzmann constant)

Functions
---------
toa_radiance(thermal_dn, ML, AL)           – Step 1
brightness_temperature(toa_rad, K1, K2)    – Step 2
proportion_vegetation(ndvi)                – Step 3
land_surface_emissivity(pv)                – Step 4
compute_lst(thermal_dn, ndvi, **constants) – Full 5-step pipeline
"""

import numpy as np
from typing import Optional


_EPS = 1e-8


# ?????????????????????????????????????????????
#  Step 1 – TOA Spectral Radiance
# ?????????????????????????????????????????????

def toa_radiance(
    thermal_dn: np.ndarray,
    ML: float = 3.3420e-4,
    AL: float = 0.10000,
) -> np.ndarray:
    """
    Convert thermal band Digital Numbers (DN) to TOA Spectral Radiance.

    L_lambda = ML x Qcal + AL

    Parameters
    ----------
    thermal_dn : np.ndarray  (H, W)  Thermal band DN values (Landsat 8 Band 10)
    ML         : float        Radiance multiplicative rescaling factor
    AL         : float        Radiance additive rescaling factor

    Returns
    -------
    L_lambda : np.ndarray  (H, W), float32   [W/(m2·sr·µm)]
    """
    return (ML * thermal_dn.astype(np.float32) + AL).astype(np.float32)


# ?????????????????????????????????????????????
#  Step 2 – Brightness Temperature
# ?????????????????????????????????????????????

def brightness_temperature(
    toa_rad: np.ndarray,
    K1: float = 774.8853,
    K2: float = 1321.0789,
) -> np.ndarray:
    """
    Convert TOA Radiance to Top-of-Atmosphere Brightness Temperature in Celsius.

    BT = K2 / ln(K1 / L_lambda + 1) ? 273.15   [?C]

    Parameters
    ----------
    toa_rad : np.ndarray  (H, W)  TOA spectral radiance [W/(m2·sr·µm)]
    K1      : float        Thermal conversion constant 1
    K2      : float        Thermal conversion constant 2

    Returns
    -------
    bt : np.ndarray  (H, W), float32  Brightness temperature [°C]
    """
    toa_rad = toa_rad.astype(np.float32)
    # Guard against non-positive radiance values (bad pixels / water)
    toa_rad = np.where(toa_rad <= 0, _EPS, toa_rad)
    bt_kelvin = K2 / np.log(K1 / toa_rad + 1.0)
    bt_celsius = bt_kelvin - 273.15
    return bt_celsius.astype(np.float32)


# ?????????????????????????????????????????????
#  Step 3 – Proportion of Vegetation
# ?????????????????????????????????????????????

def proportion_vegetation(ndvi: np.ndarray) -> np.ndarray:
    """
    Compute proportion of vegetation (Pv) from NDVI.

    Pv = [(NDVI - NDVImin) / (NDVImax - NDVImin)]2

    NDVImin and NDVImax are computed from the valid pixel range.

    Parameters
    ----------
    ndvi : np.ndarray  (H, W)

    Returns
    -------
    pv : np.ndarray  (H, W), float32  in [0, 1]
    """
    ndvi = ndvi.astype(np.float32)
    ndvi_min = float(np.nanmin(ndvi))
    ndvi_max = float(np.nanmax(ndvi))
    denom    = ndvi_max - ndvi_min + _EPS
    pv       = ((ndvi - ndvi_min) / denom) ** 2
    return np.clip(pv, 0.0, 1.0).astype(np.float32)


# ?????????????????????????????????????????????
#  Step 4 – Land Surface Emissivity
# ?????????????????????????????????????????????

def land_surface_emissivity(pv: np.ndarray) -> np.ndarray:
    """
    Estimate Land Surface Emissivity (epsilon) using the NDVI-threshold method.

    epsilon = 0.004 x Pv + 0.986

    (Sobrino et al. 2004 – NDVI-based emissivity estimation)

    Parameters
    ----------
    pv : np.ndarray  (H, W)  Proportion of vegetation [0, 1]

    Returns
    -------
    epsilon : np.ndarray  (H, W), float32  in [0.986, 0.990]
    """
    epsilon = 0.004 * pv.astype(np.float32) + 0.986
    return epsilon.astype(np.float32)


# ?????????????????????????????????????????????
#  Step 5 – Land Surface Temperature
# ?????????????????????????????????????????????

def _lst_from_bt_and_emissivity(
    bt:      np.ndarray,
    epsilon: np.ndarray,
    lambda_: float = 10.8,
    rho:     float = 14388.0,
) -> np.ndarray:
    """
    Apply emissivity correction to Brightness Temperature to get LST.

    LST = BT / [1 + (lambda x BT / rho) x ln(epsilon)]   [°C]

    Parameters
    ----------
    bt      : np.ndarray  (H, W)  Brightness temperature [°C]
    epsilon : np.ndarray  (H, W)  Land surface emissivity
    lambda_ : float        Wavelength of emitted radiance [µm]
    rho     : float        Constant = hxc/sigma [µm·K]

    Returns
    -------
    lst : np.ndarray  (H, W), float32  [°C]
    """
    bt      = bt.astype(np.float32)
    epsilon = np.clip(epsilon, _EPS, 1.0).astype(np.float32)

    # Convert BT to Kelvin for the formula
    bt_k = bt + 273.15

    # Correction factor
    correction = (lambda_ * bt_k / rho) * np.log(epsilon)
    lst_kelvin = bt_k / (1.0 + correction)
    lst_celsius = lst_kelvin - 273.15
    return lst_celsius.astype(np.float32)


# ?????????????????????????????????????????????
#  Full Pipeline
# ?????????????????????????????????????????????

def compute_lst(
    thermal_dn: np.ndarray,
    ndvi:       np.ndarray,
    ML:       float = 3.3420e-4,
    AL:       float = 0.10000,
    K1:       float = 774.8853,
    K2:       float = 1321.0789,
    lambda_:  float = 10.8,
    rho:      float = 14388.0,
    return_intermediates: bool = False,
) -> dict:
    """
    Full LST computation pipeline.
    Supports both Level 1 calibration and Level 2 Surface Temperature scaling.
    """
    max_dn = float(np.nanmax(thermal_dn))
    
    import config
    # Check if we are using Level-2 data based on the config flag
    if getattr(config, "IS_LEVEL2_DATA", False):
        # Level 2 Surface Temperature Conversion:
        # LST (Celsius) = 0.00341802 * DN - 124.15
        lst = (0.00341802 * thermal_dn.astype(np.float32) - 124.15).astype(np.float32)
        
        result = {"lst": lst}
        if return_intermediates:
            pv = proportion_vegetation(ndvi)
            epsilon = land_surface_emissivity(pv)
            result.update({
                "toa_radiance":     thermal_dn.astype(np.float32),
                "brightness_temp":  lst,
                "pv":               pv,
                "emissivity":       epsilon,
            })
        return result

    # Level 1 / Synthetic Data calibration (Planck formula)
    # Step 1: TOA Radiance
    toa_rad = toa_radiance(thermal_dn, ML=ML, AL=AL)

    # Step 2: Brightness Temperature
    bt = brightness_temperature(toa_rad, K1=K1, K2=K2)

    # Step 3: Proportion of Vegetation
    pv = proportion_vegetation(ndvi)

    # Step 4: Land Surface Emissivity
    epsilon = land_surface_emissivity(pv)

    # Step 5: LST
    lst = _lst_from_bt_and_emissivity(bt, epsilon, lambda_=lambda_, rho=rho)

    result = {"lst": lst}
    if return_intermediates:
        result.update({
            "toa_radiance":     toa_rad,
            "brightness_temp":  bt,
            "pv":               pv,
            "emissivity":       epsilon,
        })
    return result
