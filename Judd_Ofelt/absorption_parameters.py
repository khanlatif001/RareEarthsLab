"""Absorption-based Judd-Ofelt fitting utilities."""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear


ELECTRON_MASS_KG = 9.1093837015e-31
SPEED_OF_LIGHT_M_S = 299792458.0
PLANCK_J_S = 6.62607015e-34


def molar_absorption_from_absorbance(
    absorbance: np.ndarray,
    concentration_mol_l: float,
    path_length_cm: float,
) -> np.ndarray:
    """Convert absorbance to molar absorption coefficient in L mol^-1 cm^-1."""
    if concentration_mol_l <= 0 or path_length_cm <= 0:
        raise ValueError("Concentration and path length must be positive.")
    return np.asarray(absorbance, dtype=float) / (
        concentration_mol_l * path_length_cm
    )


def integrate_absorption_band(
    wavelength_nm: np.ndarray,
    molar_absorption: np.ndarray,
    lower_nm: float,
    upper_nm: float,
    baseline_correct: bool = True,
) -> tuple[float, np.ndarray]:
    """Integrate epsilon versus wavenumber over a wavelength band."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    molar_absorption = np.asarray(molar_absorption, dtype=float)
    mask = (
        np.isfinite(wavelength_nm)
        & np.isfinite(molar_absorption)
        & (wavelength_nm >= lower_nm)
        & (wavelength_nm <= upper_nm)
        & (wavelength_nm > 0)
    )
    wavelength_nm = wavelength_nm[mask]
    molar_absorption = molar_absorption[mask]
    if wavelength_nm.size < 2:
        raise ValueError("The selected band needs at least two spectrum points.")

    order = np.argsort(wavelength_nm)
    wavelength_nm = wavelength_nm[order]
    molar_absorption = molar_absorption[order]
    if baseline_correct:
        molar_absorption = molar_absorption - np.min(molar_absorption)
        molar_absorption = np.maximum(molar_absorption, 0.0)

    wavenumber_cm1 = 1e7 / wavelength_nm
    # Wavelength and wavenumber run in opposite directions.
    order = np.argsort(wavenumber_cm1)
    wavenumber_cm1 = wavenumber_cm1[order]
    molar_absorption = molar_absorption[order]
    integral = float(np.trapz(molar_absorption, wavenumber_cm1))
    return integral, np.column_stack((wavenumber_cm1, molar_absorption))


def experimental_oscillator_strength(integrated_epsilon: float) -> float:
    return 4.318e-9 * integrated_epsilon


def fit_judd_ofelt(
    experimental_f: np.ndarray,
    wavenumber_cm1: np.ndarray,
    initial_ground_j: float,
    refractive_index: float,
    u2: np.ndarray,
    u4: np.ndarray,
    u6: np.ndarray,
    uncertainties: np.ndarray | None = None,
) -> dict[str, float | np.ndarray]:
    """Fit Omega2, Omega4, Omega6 in 10^-20 cm^2 units."""
    experimental_f = np.asarray(experimental_f, dtype=float)
    wavenumber_cm1 = np.asarray(wavenumber_cm1, dtype=float)
    u2 = np.asarray(u2, dtype=float)
    u4 = np.asarray(u4, dtype=float)
    u6 = np.asarray(u6, dtype=float)
    if not (
        len(experimental_f) == len(wavenumber_cm1)
        == len(u2) == len(u4) == len(u6)
    ):
        raise ValueError("Oscillator strengths, energies, and matrix elements must align.")
    if len(experimental_f) < 3:
        raise ValueError("At least three independent transitions are required.")
    if refractive_index <= 0:
        raise ValueError("Refractive index must be positive.")

    omega_m2_per_scaled_unit = 1e-24  # 1e-20 cm^2
    local_field = ((refractive_index**2 + 2.0)**2) / (9.0 * refractive_index)
    design = np.column_stack((u2, u4, u6)).astype(float)
    coefficients = np.empty_like(design)
    for index, (nu_cm1, row) in enumerate(zip(wavenumber_cm1, design)):
        nu_m1 = nu_cm1 * 100.0
        prefactor = (
            8.0 * np.pi**2 * ELECTRON_MASS_KG * SPEED_OF_LIGHT_M_S * nu_m1
            / (3.0 * PLANCK_J_S * (2.0 * initial_ground_j + 1.0))
            * local_field
            * omega_m2_per_scaled_unit
        )
        coefficients[index] = prefactor * row

    if uncertainties is not None:
        uncertainties = np.asarray(uncertainties, dtype=float)
        if len(uncertainties) != len(experimental_f):
            raise ValueError("Uncertainty array must align with oscillator strengths.")
        positive = uncertainties > 0
        if np.any(~positive):
            raise ValueError("Uncertainties must be positive.")
        coefficients = coefficients / uncertainties[:, None]
        target = experimental_f / uncertainties
    else:
        target = experimental_f

    fitted = lsq_linear(coefficients, target, bounds=(0.0, np.inf), lsmr_tol="auto")
    omega_scaled = np.asarray(fitted.x, dtype=float)
    calculated = coefficients @ omega_scaled
    if uncertainties is not None:
        calculated = calculated * uncertainties
    residual = experimental_f - (np.column_stack((u2, u4, u6)) @ np.zeros((3,))) if False else None
    unweighted_calculated = np.empty_like(experimental_f)
    for index, (nu_cm1, row) in enumerate(zip(wavenumber_cm1, np.column_stack((u2, u4, u6)))):
        nu_m1 = nu_cm1 * 100.0
        prefactor = (
            8.0 * np.pi**2 * ELECTRON_MASS_KG * SPEED_OF_LIGHT_M_S * nu_m1
            / (3.0 * PLANCK_J_S * (2.0 * initial_ground_j + 1.0))
            * local_field
            * omega_m2_per_scaled_unit
        )
        unweighted_calculated[index] = prefactor * row @ omega_scaled

    residuals = experimental_f - unweighted_calculated
    rms = float(np.sqrt(np.mean(residuals**2)))
    return {
        "Omega2": float(omega_scaled[0]),
        "Omega4": float(omega_scaled[1]),
        "Omega6": float(omega_scaled[2]),
        "calculated_f": unweighted_calculated,
        "residual": residuals,
        "rms": rms,
        "condition_number": float(np.linalg.cond(np.column_stack((u2, u4, u6)))) if np.linalg.matrix_rank(np.column_stack((u2, u4, u6))) == 3 else float("inf"),
        "fit_status": fitted.status,
        "fit_message": fitted.message,
    }
