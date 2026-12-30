"""Module for accounting redshift space distortions."""

from collections.abc import Sequence

import numpy as np
from astropy import cosmology, units
from classy import Class
from cosmotile.cic import cloud_in_cell_los
from scipy import fft
from scipy.interpolate import RegularGridInterpolator

from .wrapper.classy_interface import compute_rms
from .wrapper.inputs import InputParameters


def gradient_term(
    los_velocity: np.ndarray,
    redshifts: np.ndarray | float,
    inputs: InputParameters,
    periodic: bool,
    clip: bool,
    los_distances: units.Quantity | None = None,
) -> np.ndarray:
    """Compute the velocity-gradient term g = |1 + H^-1 dv/dr| along the line-of-sight.

    This term enters the 21cm optical depth (see :func:`include_dvdr_in_tau21`) and is
    also the Jacobian of the mapping from real space to redshift space
    (see :func:`apply_rsds`).

    Parameters
    ----------
    los_velocity
        Line-of-sight velocities for each cell, in Mpc/second. The line-of-sight is
        the last axis.
    redshifts
        An array of the redshifts along the los. Can also be a float (could be useful for coeval boxes)
    inputs
        The input parameters corresponding to the box.
    periodic
        Whether to assume periodic boundary conditions along the line-of-sight. If
        True, the gradient is computed with FFTs along the line-of-sight.
    clip
        Whether to clip H^-1 dv/dr to the range [-MAX_DVDR, MAX_DVDR], where MAX_DVDR
        is ``inputs.astro_params.MAX_DVDR``.
    los_distances
        The comoving distances of the line-of-sight slices. By default, the slices are
        assumed to be separated by the size of a (low-resolution) cell of the box.
        Only used if ``periodic`` is False.

    Returns
    -------
    gradient_component
        A dimensionless array of g, with the same shape as ``los_velocity``.
    """
    dx_los = inputs.simulation_options.cell_size.to_value(units.Mpc)
    # TODO: currently the gradient is applied w.r.t to the z-axis, even if the user specified a different los-axis. Needs to make it more flexible in the future
    if periodic:
        # A 1D FFT along the line-of-sight, so the transverse shape does not matter
        # and the line-of-sight may be longer than HII_DIM (NON_CUBIC_FACTOR != 1)
        n_los = los_velocity.shape[-1]
        k_los = fft.rfftfreq(n_los, dx_los) * 2.0 * np.pi
        vel_gradient = (
            fft.irfft(1j * k_los * fft.rfft(los_velocity, axis=-1), n=n_los, axis=-1)
            / units.s
        )
    else:
        vel_gradient = np.gradient(
            los_velocity * units.Mpc / units.s,
            dx_los * units.Mpc if los_distances is None else los_distances,
            axis=-1,
            edge_order=2,
        )

    H = inputs.cosmo_params.cosmo.H(redshifts)

    if clip:
        max_v_deriv = inputs.astro_params.MAX_DVDR * H
        vel_gradient = np.clip(vel_gradient, -max_v_deriv, max_v_deriv)

    return np.abs(1.0 + vel_gradient / H).to_value(units.dimensionless_unscaled)


def include_dvdr_in_tau21(
    brightness_temp: np.ndarray,
    los_velocity: np.ndarray,
    redshifts: np.ndarray | float,
    inputs: InputParameters,
    periodic: bool,
    tau_21: np.ndarray | None = None,
    los_distances: units.Quantity | None = None,
) -> np.ndarray:
    """Include velocity gradient corrections to the brightness temperature field.

    Parameters
    ----------
    brightness_temp
        A box of the brightness temperature, without velocity gradient corrections.
    los_velocity
        Line-of-sight velocities for each cell of brightness_temp, in Mpc/second.
    redshifts
        An array of the redshifts along the los. Can also be a float (could be useful for coeval boxes)
    inputs
        The input parameters corresponding to the box.
    tau_21
        A box of the 21cm optical depth. Not required if inputs.astro_options.USE_TS_FLUCT = False.
    periodic
        Whether to assume periodic boundary conditions along the line-of-sight.
    los_distances
        The comoving distances of the line-of-sight slices. By default, the slices are
        assumed to be separated by the size of a (low-resolution) cell of the box.
        Only used if ``periodic`` is False.

    Returns
    -------
    tb_with_dvdr
        A box of the brightness temperature, with velocity gradient corrections.
    """
    if tau_21 is None and inputs.astro_options.USE_TS_FLUCT:
        raise ValueError(
            "tau_21 is not provided, but inputs.astro_options.USE_TS_FLUCT is True!"
        )
    if hasattr(redshifts, "__len__") and len(redshifts) != brightness_temp.shape[-1]:
        raise ValueError(
            "Redshifts must be a float or array with the same size as number of LoS slices"
        )
    if los_velocity.shape != brightness_temp.shape:
        raise ValueError(
            "brightness_temp must be an array with the same shape as los_velocity"
        )

    # Without spin temperature, clipping is required so the brightness temperature won't
    # diverge when the gradient term goes to small values
    gradient_component = gradient_term(
        los_velocity=los_velocity,
        redshifts=redshifts,
        inputs=inputs,
        periodic=periodic,
        clip=not inputs.astro_options.USE_TS_FLUCT,
        los_distances=los_distances,
    )

    if not inputs.astro_options.USE_TS_FLUCT:
        # If we don't have spin temperature, we also assume tau_21 << 1 and make the Taylor approximation.
        tb_with_dvdr = brightness_temp / gradient_component
    else:
        # We have the spin temperature, and we do *not* make the Taylor approximation
        tb_no_rsds = brightness_temp.copy()
        tau_21 = np.float64(tau_21)
        with np.errstate(
            divide="ignore", invalid="ignore"
        ):  # Don't show division by 0 warnings
            gradient_factor = (1.0 - np.exp(-tau_21 / gradient_component)) / (
                1.0 - (np.exp(-tau_21))
            )
        # It doesn't really matter what the rsd_factor is when tau_21=0 because the brightness temperature is zero by definition
        gradient_factor = np.float32(np.where(tau_21 < 1e-10, 1.0, gradient_factor))
        tb_with_dvdr = tb_no_rsds * gradient_factor

    return tb_with_dvdr


def apply_rsds(
    field: np.ndarray,
    los_velocity: np.ndarray,
    redshifts: np.ndarray | float,
    inputs: InputParameters,
    periodic: bool,
    n_rsd_subcells: int = 4,
    density_like: bool = True,
    clip: bool = False,
) -> np.ndarray:
    """Apply redshift-space distortions to a field.

    Notes
    -----
    The cells are moved with :func:`rsds_shift`, which conserves the sum of the field
    along the line-of-sight. This is correct for density-like fields (an amount per
    unit volume, e.g. the brightness temperature without velocity-gradient
    corrections, or the density): where the flow stretches a region in redshift space,
    the same amount is spread over more cells.

    Fields that are not density-like (scalars, e.g. the neutral fraction, temperatures,
    or the brightness temperature after :func:`include_dvdr_in_tau21`) should keep their
    values when mapped to redshift space. For these, set ``density_like=False``: the
    field is then multiplied by the Jacobian of the real-to-redshift-space mapping,
    g = |1 + H^-1 dv/dr| (see :func:`gradient_term`), before it is shifted. In that
    case the sum along the line-of-sight is no longer conserved.

    To ensure that we cover all the slices in the field after the velocities have
    been applied, we extrapolate the densities and velocities on either end by the
    maximum velocity offset in the field.
    Then, to ensure we don't pick up cells with zero particles (after displacement),
    we interpolate the slices onto a finer regular grid (in comoving distance) and
    then displace the field on that grid, before interpolating back onto the original
    slices.

    Parameters
    ----------
    field
        A box of the field on which redshift-space distortions shall be applied.
    los_velocity
        Line-of-sight velocities for each cell of brightness_temp, in Mpc/second.
    redshifts
        An array of the redshifts along the los. Can also be a float (could be useful for coeval boxes)
    inputs
        The input parameters corresponding to the box.
    periodic: bool
        Whether to assume periodic boundary conditions along the line-of-sight.
    n_rsd_subcells: int, optional
        The number of subcells into which each cell is divided when redshift space distortions are applied. Default is 4.
    density_like: bool, optional
        Whether the field is density-like (an amount per unit volume), in which case
        its sum along the line-of-sight is conserved. If False, the field is multiplied
        by the Jacobian g = |1 + H^-1 dv/dr| before it is shifted, so that it keeps its
        values when mapped to redshift space. Default is True.
    clip: bool, optional
        Whether to clip H^-1 dv/dr to [-MAX_DVDR, MAX_DVDR] when computing the
        Jacobian. Only used if ``density_like=False``. Set it to match the clipping
        used in :func:`include_dvdr_in_tau21` (i.e. True if
        ``inputs.astro_options.USE_TS_FLUCT`` is False) when the field is the
        brightness temperature with velocity-gradient corrections. Default is False.

    Returns
    -------
    field_with_rsds
        A box of the field, with redshift space distortions.
    """
    if hasattr(redshifts, "__len__") and len(redshifts) != field.shape[-1]:
        raise ValueError(
            "Redshifts must be a float or array with the same size as number of LoS slices"
        )

    # Apply the Jacobian of the real-to-redshift-space mapping to non-density-like
    # quantities, so that they keep their values after the (sum-conserving) shift.
    # Floating-point fields keep their precision (the Jacobian is computed in double
    # precision), while integer fields are promoted to floats to avoid truncation.
    if not density_like:
        jacobian = gradient_term(
            los_velocity=los_velocity,
            redshifts=redshifts,
            inputs=inputs,
            periodic=periodic,
            clip=clip,
        )
        field = (field * jacobian).astype(
            np.result_type(field.dtype, np.float32), copy=False
        )

    H = inputs.cosmo_params.cosmo.H(redshifts)
    los_displacement = los_velocity * units.Mpc / units.s / H
    equiv = units.pixel_scale(inputs.simulation_options.cell_size / units.pixel)
    los_displacement = los_displacement.to(units.pixel, equivalencies=equiv)

    # We transform rectilinear lightcone to be an angular-like lightcone
    field_dimensions = len(field.shape)
    if field_dimensions == 3:
        orig_shape = field.shape
        field = field.reshape((orig_shape[0] * orig_shape[1], -1))
        los_displacement = los_displacement.reshape(
            (los_displacement.shape[0] * los_displacement.shape[1], -1)
        )

    # Here we move the cells along the line of sight, regardless the geometry (rectilinear or angular)
    field_with_rsds = rsds_shift(
        field=field.T,
        los_displacement=los_displacement.T,
        n_rsd_subcells=n_rsd_subcells,
        periodic=periodic,
    ).T

    # And now we transform back to a rectilinear-like lightcone
    if field_dimensions == 3:
        field_with_rsds = field_with_rsds.reshape(orig_shape)
    return field_with_rsds


def rsds_shift(
    field: np.ndarray,
    los_displacement: np.ndarray,
    n_rsd_subcells: int = 4,
    periodic: bool = False,
) -> np.ndarray:
    """Shift the cells of a field according to the los displacement.

    Parameters
    ----------
    field
        A box of the field on which redshift-space distortions shall be applied, shape (nslices, ncoords).
    los_displacement
        The line-of-sight "apparent" displacement of the field, in pixel coordinates.
        Equal to ``v / H(z) / cell_size``.
        Positive values are towards the observer, shape ``(nslices, ncoords)``.
    periodic: bool, optioanl
        Whether to assume periodic boundary conditions along the line-of-sight.
    n_rsd_subcells: int, optional
        The number of subcells into which each cell is divided when redshift space distortions are applied. Default is 4.

    Returns
    -------
    field_with_rsds
        A box of the field, with redshift space distortions, shape (nslices, ncoords).
    """
    if field.shape[0] < 2:
        raise ValueError("field must have at least 2 slices")
    if los_displacement.shape != field.shape:
        raise ValueError(
            "field must be an array with the same shape as los_displacement"
        )
    if not isinstance(n_rsd_subcells, int):
        # Kept as ValueError (not TypeError): part of the public API contract,
        # asserted verbatim by tests/test_rsds.py (the class holding
        # test_integer_shift and friends).
        raise ValueError("n_rsd_subcells must be an integer")  # noqa: TRY004

    ang_coords = np.arange(field.shape[1])

    distance = np.arange(field.shape[0])

    # We need to extend the grid once as we would like to interpret the displacement values
    # to be associated with the *centers* of the cells, as was previously done in the C code
    distance_plus = np.arange(field.shape[0] + 1)

    if periodic:
        # We extend the grid twice more to account for periodic boundary conditions
        distance_plus_periodic = np.arange(-1, field.shape[0] + 2)
        distance_grid = (distance_plus_periodic[1:] + distance_plus_periodic[:-1]) / 2
        # We also extend the displacement array to have periodic boundary conditions
        first_slice = los_displacement[-1, :].reshape(1, len(ang_coords))
        last_slice = los_displacement[0, :].reshape(1, len(ang_coords))
        los_displacement = np.concatenate(
            (first_slice, los_displacement, last_slice), axis=0
        )

    else:
        distance_grid = (distance_plus[1:] + distance_plus[:-1]) / 2

    fine_field = np.repeat(field, n_rsd_subcells, axis=0) / n_rsd_subcells

    # This is where we shall evaluate the subcells
    distance_fine = np.linspace(
        distance_plus.min(),
        distance_plus.max(),
        1 + n_rsd_subcells * (len(distance_plus) - 1),
    )
    fine_grid = (distance_fine[1:] + distance_fine[:-1]) / 2
    x, y = np.meshgrid(fine_grid, ang_coords, indexing="ij")
    grid = (x.flatten(), y.flatten())
    fine_rsd = RegularGridInterpolator(
        (distance_grid, ang_coords),
        los_displacement * n_rsd_subcells,
        bounds_error=False,
        fill_value=None,
        method="linear",
    )(grid).reshape(x.shape)

    fine_field = cloud_in_cell_los(fine_field, fine_rsd, periodic=periodic)
    # Average the subcells back to the original grid
    return np.sum(
        fine_field.T.reshape(len(ang_coords), len(distance), n_rsd_subcells), axis=-1
    ).T


def estimate_rsd_displacements(
    classy_output: Class,
    cosmo: cosmology,
    redshifts: Sequence[float],
    factor: float = 1.0,
) -> Sequence[units.Quantity]:
    """Estimate the rms of the redshift space distortions displacement field at given redshifts.

    Parameters
    ----------
    classy_output : classy.Class
        An object containing all the information from the CLASS calculation.
    cosmo: astropy.cosmology
        The assumed cosmology
    redshifts: list
        List of the redshifts at which the rms of the displacement field is computed.
    factor: float, optional
        Factor to multiply the rms velocity from CLASS. Default is 1.

    Returns
    -------
    displacements : np.array
        The rms of the RSD displacement field.
    """
    v_rms = (
        compute_rms(classy_output=classy_output, kind="v_b", redshifts=redshifts)
        * factor
    )
    # The multiplication by (1+z)=1/a is because CLASS returns the *proper* velocity field,
    # while we work in *comoving* coordinates
    return v_rms / cosmo.H(redshifts) * (1.0 + redshifts)
