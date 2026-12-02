"""CF metadata pass: attributes, cell methods and cell bounds."""

from __future__ import annotations

import datetime
import re
import warnings
import numpy as np

from .grib_constants import (CF_CALENDAR, CF_CONVENTIONS, _HORIZONTAL_1D_BOUNDS_NAMES, _LATITUDE_LIKE_NAMES, _LEVEL_TYPE_NAMES, _NUMERIC_DTYPE_KINDS, _PRESSURE_UNITS, _VERTICAL_NAMES)
from .grib_time import (_cf_unit_scale_seconds, _encode_cf_datetime, _encode_cf_timedelta, _is_cftime_datetime, _is_datetime_values, _is_timedelta_values)
from .netcdf_dataset import NetCDFDataset
from .grib_utils import (_is_time_units, _unique_name)


def _sanitize_nc_attrs(attrs):
    """Coerce attribute values into netCDF-serializable primitive types.

    Drops ``None`` and nested ``dict`` entries, formats datetime
    objects as ISO strings, and casts ``bool`` values to ``int``.

    :Parameters:

        attrs: `dict`
            Raw attribute dictionary.

    :Returns:

        `dict`
            Sanitized attribute dictionary safe for netCDF
            serialization.

    """
    clean = {}
    for k, v in attrs.items():
        if v is None or isinstance(v, dict):
            continue

        if isinstance(v, datetime.datetime):
            clean[k] = v.strftime("%Y-%m-%dT%H:%M:%S")
        elif _is_cftime_datetime(v):
            clean[k] = (
                f"{v.year:04d}-{v.month:02d}-{v.day:02d}T{v.hour:02d}:{v.minute:02d}:{v.second:02d}"
            )
        elif isinstance(v, bool):
            clean[k] = int(v)
        else:
            clean[k] = v

    return clean


def _apply_vertical_attrs(name, attrs):
    """Populate CF "axis" and "positive attributes on Z coordinates.

    :Parameters:

        name: `str`
            Coordinate variable name.

        attrs: `dict`
            Mutable attribute dictionary updated in place.

    """
    if name not in _VERTICAL_NAMES and "isobaric" not in name.lower():
        return

    attrs.setdefault("axis", "Z")
    if (
        attrs.get("standard_name")
        == "atmosphere_hybrid_sigma_pressure_coordinate"
    ):
        # GRIB gives model level numbers, not the dimensionless
        # coordinate (which needs formula_terms) that this name implies
        del attrs["standard_name"]

    units_lower = str(attrs.get("units", "")).lower()
    lt_lower = str(attrs.get("level_type", "")).lower()
    name_lower = name.lower()
    if (
        "isobaric" in name_lower
        or "isobaric" in lt_lower
        or lt_lower == "pl"
        or units_lower in _PRESSURE_UNITS
        or "depth" in name_lower
        or "depth" in lt_lower
        or lt_lower == "dp"
    ):
        attrs.setdefault("positive", "down")
    elif (
        "height" in name_lower
        or "altitude" in name_lower
        or "height" in lt_lower
        or "altitude" in lt_lower
    ):
        attrs.setdefault("positive", "up")


def _is_pressure_coord(name, attrs):
    """Check whether a coordinate represents atmospheric pressure.

    :Parameters:

        name: `str`
            Coordinate variable name.

        attrs: `dict`
            Coordinate attributes dictionary.

    :Returns:

        `bool`
            `True` if *name* or *attrs* indicates an isobaric/pressure
            axis.

    """
    std_name = str(attrs.get("standard_name", "")).lower()
    units_lower = str(attrs.get("units", "")).lower()
    lt_lower = str(attrs.get("level_type", "")).lower()
    name_lower = name.lower()
    return (
        std_name == "air_pressure"
        or "isobaric" in name_lower
        or "isobaric" in lt_lower
        or lt_lower == "pl"
        or units_lower in _PRESSURE_UNITS
    )


def _format_cell_methods(vdims, hints, coordinates=()):
    """Format a CF cell_methods string from extracted GRIB hints.

    The temporal method is only emitted if the variable has a time-like
    dimension or scalar coordinate (``time``, ``valid_time`` or
    ``step``) to refer to, as required by CF. The forecast reference
    time is never used, since statistical processing applies to the
    validity period, not to the analysis time.

    :Parameters:

         vdims: `tuple` of `str`
             Dimension names of the target data variable.

         hints: `tuple` of (`str` or `None`, `str` or `None`), optional
             ``(temporal_cf_method, ensemble_cf_method)`` inferred
             from GRIB keys.

         coordinates: sequence of `str`, optional
             Names of the variable's scalar and auxiliary coordinates.

     :Returns:

         `str` or `None`
             Formatted CF ``cell_methods`` attribute string, or
             ``None`` if no methods apply.

    """
    if not hints:
        return None

    temporal_method, ensemble_method = hints
    parts: list[str] = []
    if ensemble_method:
        parts.append(ensemble_method)

    # "point" is the CF default, so it is not recorded
    if temporal_method and temporal_method != "point":
        # Names such as "time_1" are copies for other step intervals
        available = [*vdims, *coordinates]
        t_axis = next(
            (
                a
                for n in ("time", "valid_time", "step")
                for a in available
                if re.fullmatch(rf"{n}(_\d+)?", a)
            ),
            None,
        )
        if t_axis is not None:
            parts.append(f"{t_axis}: {temporal_method}")

    if parts:
        return " ".join(parts)

    return None


def _compute_1d_spatial_bounds(name, arr):
    """Compute CF (N, 2) cell bounds for a monotonic 1-d spatial axis.

    :Parameters:

        name: `str`
            Coordinate name (``"latitude"`` and ``"grid_latitude"``
            bounds are clipped to ``[-90, 90]``).

        arr: `numpy.ndarray`
            1-d numeric coordinate array of size at least 2.

    :Returns:

        `numpy.ndarray` or `None`
            ``(N, 2)`` array of lower and upper cell edges, or
            ``None`` if ``arr`` is not 1-d, has fewer than 2 finite
            points, is non-monotonic, or is not equally spaced.

    """
    if (
        arr.ndim != 1
        or arr.size < 2
        or arr.dtype.kind not in _NUMERIC_DTYPE_KINDS
    ):
        return None

    vals = arr.astype(np.float64)
    if not np.all(np.isfinite(vals)):
        return None

    diffs = np.diff(vals)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        return None

    # Mid-points are only valid cell edges for equally spaced points.
    # The tolerance allows for rounding in the GRIB increments, but
    # not for gradually varying spacing.
    if not np.allclose(diffs, np.mean(diffs), rtol=1e-6, atol=0):
        return None

    edges = np.empty(vals.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (vals[:-1] + vals[1:])
    edges[0] = vals[0] - 0.5 * diffs[0]
    edges[-1] = vals[-1] + 0.5 * diffs[-1]

    if name in _LATITUDE_LIKE_NAMES:
        edges = np.clip(edges, -90.0, 90.0)

    if arr.dtype.kind == "f":
        out_dtype = arr.dtype
    else:
        out_dtype = np.float64

    return np.column_stack([edges[:-1], edges[1:]]).astype(
        out_dtype, copy=False
    )


def _add_valid_time(coord_vars, aux_vars):
    """Add a CF ``time`` auxiliary coordinate for the validity time.

    The validity time is the forecast reference time plus the step. It
    is only created if both are numeric time coordinates, and there is
    not already a ``time`` or ``valid_time``. The forecast reference
    time loses any ``axis`` attribute, so that ``time`` is the only T
    axis.

    :Parameters:

        coord_vars: `dict`
            Processed 1-d dimension coordinates.

        aux_vars: `dict`
            Processed auxiliary coordinates.

    :Returns:

        `None`
            ``aux_vars`` is updated in place.

    """
    both = {**aux_vars, **coord_vars}
    if "time" in both or "valid_time" in both:
        return

    frt = both.get("forecast_reference_time")
    step = both.get("step")
    if frt is None or step is None:
        return

    f_dims, f_arr, f_attrs = frt
    s_dims, s_arr, s_attrs = step
    f_scale = _cf_unit_scale_seconds(f_attrs.get("units"))
    s_scale = _cf_unit_scale_seconds(s_attrs.get("units"))
    if (
        f_scale is None
        or s_scale is None
        or f_arr.dtype.kind not in _NUMERIC_DTYPE_KINDS
        or s_arr.dtype.kind not in _NUMERIC_DTYPE_KINDS
    ):
        return

    t_dims = (*f_dims, *(d for d in s_dims if d not in f_dims))
    f_shape = [f_arr.shape[f_dims.index(d)] if d in f_dims else 1 for d in t_dims]
    s_shape = [s_arr.shape[s_dims.index(d)] if d in s_dims else 1 for d in t_dims]
    if [d for d in t_dims if d in s_dims] != list(s_dims):
        return

    t_arr = f_arr.astype(np.float64).reshape(f_shape) + (
        s_arr.astype(np.float64).reshape(s_shape) * (s_scale / f_scale)
    )
    t_attrs = {
        "standard_name": "time",
        "long_name": "time",
        "units": f_attrs["units"],
        "axis": "T",
    }
    if "calendar" in f_attrs:
        t_attrs["calendar"] = f_attrs["calendar"]

    f_attrs.pop("axis", None)
    aux_vars["time"] = (t_dims, t_arr, t_attrs)


def _build_cell_bounds(
    dimensions,
    coord_vars,
    aux_vars,
    interval_hints,
    horizontal_bounds=True,
    coordinate_scopes=None,
):
    """Build CF bounds variables for spatial and temporal axes.

    Mutates coordinate attribute dictionaries in ``coord_vars`` and
    ``aux_vars`` to attach ``"bounds": "<cname>_bnds"`` references
    where bounds are created.

    :Parameters:

        dimensions: `dict`
            Current dataset dimensions.

        coord_vars: `dict`
            Processed 1-d dimension coordinates.

        aux_vars: `dict`
            Processed auxiliary coordinates.

        interval_hints: `tuple` of (`dict`, `dict`), optional
            ``(var_step_intervals, level_intervals)``: for each data
            variable name, the output of
            `_extract_grib_step_intervals`, and the output of
            `_extract_grib_level_intervals`.

        horizontal_bounds: `bool`, default True
            Whether to create bounds for the 1-d horizontal
            coordinates. Should only be True if the mid-points
            between grid points are valid cell edges.

        coordinate_scopes: `dict`, optional
            Updated in place. Maps the name of each step or time
            coordinate that only applies to some of the data
            variables to the `set` of their names.

    :Returns:

        (`dict`, `dict`, `set` of `str`)
            ``(new_dims, bnds_vars, bnds_names)`` containing updated
            dimensions (including ``bnds=2`` if used), generated
            boundary variables, and the set of generated boundary
            variable names.

    """
    var_step_intervals, level_intervals = interval_hints or ({}, {})
    if coordinate_scopes is None:
        coordinate_scopes = {}

    new_dims = dict(dimensions)
    bnds_vars = {}
    used_names: set[str] = (
        set(new_dims.keys()) | set(coord_vars.keys()) | set(aux_vars.keys())
    )

    if new_dims.get("bnds") in (None, 2):
        bnds_dim = "bnds"
    else:
        bnds_dim = _unique_name("bnds", used_names)

    def _register_bnds(container, cname, bnds_arr):  # noqa D205
        """Attach a ``*_bnds`` variable and set ``bounds`` on
        ``container[cname]``.

        :Parameters:

            container: `dict`
                Either ``coord_vars`` or ``aux_vars`` holding
                ``cname``.

            cname: `str`
                Coordinate variable name receiving the ``bounds``
                attribute.

            bnds_arr: `numpy.ndarray`
                Boundary array with trailing dimension of size 2.

        """
        cdims, _, cattrs = container[cname]
        if "bounds" in cattrs:
            return

        bname = _unique_name(f"{cname}_bnds", used_names)
        new_dims[bnds_dim] = 2
        cattrs["bounds"] = bname
        bnds_vars[bname] = ((*cdims, bnds_dim), bnds_arr, {})

    # Monotonic 1-d horizontal spatial coordinates
    for cname in list(coord_vars.keys()):
        if not horizontal_bounds or cname not in _HORIZONTAL_1D_BOUNDS_NAMES:
            continue

        cdims, arr, _ = coord_vars[cname]
        if cdims != (cname,):
            continue

        bnds_arr = _compute_1d_spatial_bounds(cname, arr)
        if bnds_arr is not None:
            _register_bnds(coord_vars, cname, bnds_arr)

    # Forecast period / time interval bounds from GRIB (startStep,
    # endStep). Variables with different interval patterns (e.g.
    # instantaneous and accumulated) can not share bounds, so each
    # extra pattern gets its own copy of the step and time coordinates.
    groups: dict[tuple, list[str]] = {}
    for vname, intervals in var_step_intervals.items():
        signature = tuple(sorted(intervals.items()))
        groups.setdefault(signature, []).append(vname)

    if any(groups) and ("step" in coord_vars or "step" in aux_vars or any(
        t in coord_vars or t in aux_vars for t in ("valid_time", "time")
    )):
        # The base coordinates serve the instantaneous variables if
        # there are any, otherwise the first pattern
        ordered = sorted(groups, key=lambda sig: bool(sig))
        step_name = "step" if "step" in {*coord_vars, *aux_vars} else None
        time_name = next(
            (
                t
                for t in ("valid_time", "time")
                if t in coord_vars or t in aux_vars
            ),
            None,
        )
        base_names = {n for n in (step_name, time_name) if n}
        multiple = len(groups) > 1

        for i, signature in enumerate(ordered):
            intervals = dict(signature)
            targets = {}
            for name in base_names:
                if i == 0:
                    targets[name] = name
                else:
                    src_container = coord_vars if name in coord_vars else aux_vars
                    sdims, sarr, sattrs = src_container[name]
                    copy_attrs = {
                        k: v for k, v in sattrs.items() if k != "bounds"
                    }
                    copy_name = _unique_name(name, used_names)
                    aux_vars[copy_name] = (sdims, sarr.copy(), copy_attrs)
                    targets[name] = copy_name

            if multiple:
                for name, target in targets.items():
                    coordinate_scopes[target] = set(groups[signature])

            if not intervals:
                continue

            def _container(name):
                """Return the dictionary that holds variable *name*."""
                return coord_vars if name in coord_vars else aux_vars

            durations = None
            ambiguous = False
            if step_name is not None:
                step_target = targets[step_name]
                container = _container(step_target)
                sdims, sarr, sattrs = container[step_target]
                s_scale = _cf_unit_scale_seconds(sattrs.get("units"))
                if (
                    s_scale is not None
                    and sarr.dtype.kind in _NUMERIC_DTYPE_KINDS
                    and sarr.size
                ):
                    s_flat = sarr.ravel()
                    starts = np.empty(s_flat.size, dtype=sarr.dtype)
                    dur = np.zeros(s_flat.size, dtype=np.float64)
                    for idx, val in enumerate(s_flat):
                        e_sec = int(round(float(val) * s_scale))
                        # A step with no interval (e.g. step 0 of an
                        # accumulation) has zero length
                        interval = intervals.get(e_sec, (e_sec, e_sec))
                        if interval is None:
                            ambiguous = True
                            break

                        s_sec = interval[0]
                        if sarr.dtype.kind == "f":
                            starts[idx] = s_sec / s_scale
                        else:
                            starts[idx] = int(round(s_sec / s_scale))

                        dur[idx] = float(e_sec - s_sec)

                    if ambiguous:
                        warnings.warn(
                            "GRIB fields ending at the same forecast "
                            "step have different start steps, so no "
                            "step or time bounds are created.",
                            stacklevel=2,
                        )
                    else:
                        bnds_arr = np.column_stack([starts, s_flat]).reshape(
                            (*sarr.shape, 2)
                        )
                        _register_bnds(container, step_target, bnds_arr)
                        durations = dur.reshape(sarr.shape)

            if ambiguous or time_name is None:
                continue

            # Propagate interval durations to the time coordinate
            time_target = targets[time_name]
            tcontainer = _container(time_target)
            tdims, tarr, tattrs = tcontainer[time_target]
            t_scale = _cf_unit_scale_seconds(tattrs.get("units"))
            if t_scale is None or tarr.dtype.kind not in _NUMERIC_DTYPE_KINDS:
                continue

            if durations is not None:
                sdims = _container(targets[step_name])[targets[step_name]][0]
                # The step dimensions must appear in order in the
                # time dimensions, which may include others (e.g. the
                # forecast reference time)
                it = iter(tdims)
                if all(d in it for d in sdims):
                    shape = [
                        new_dims[d] if d in sdims else 1 for d in tdims
                    ]
                    dur_t = durations.reshape(shape) / t_scale
                    t_bnds = np.stack(
                        [tarr - dur_t, tarr + np.zeros_like(dur_t)], axis=-1
                    )
                    _register_bnds(tcontainer, time_target, t_bnds)
            elif len(intervals) == 1 and None not in intervals.values():
                s_sec, e_sec = next(iter(intervals.values()))
                dur_t = float(e_sec - s_sec) / t_scale
                t_bnds = np.stack([tarr - dur_t, tarr], axis=-1)
                _register_bnds(tcontainer, time_target, t_bnds)

    # Layer-type vertical coordinates (e.g. soil layers with topLevel
    # != bottomLevel)
    if level_intervals:
        for cname in _VERTICAL_NAMES:
            if cname in coord_vars:
                vcontainer = coord_vars
            elif cname in aux_vars:
                vcontainer = aux_vars
            else:
                vcontainer = None

            if vcontainer is None:
                continue

            _, varr, _ = vcontainer[cname]
            if varr.dtype.kind not in _NUMERIC_DTYPE_KINDS:
                continue

            v_flat = varr.ravel()
            tops = np.empty(v_flat.size, dtype=np.float64)
            bots = np.empty(v_flat.size, dtype=np.float64)
            matched_all = v_flat.size > 0
            for idx, val in enumerate(v_flat):
                interval = level_intervals.get(float(val))
                if interval is None:
                    matched_all = False
                    break

                tops[idx], bots[idx] = interval

            if matched_all:
                if varr.dtype.kind == "f":
                    out_dtype = varr.dtype
                else:
                    out_dtype = np.float64

                v_bnds = (
                    np.column_stack([tops, bots])
                    .reshape((*varr.shape, 2))
                    .astype(out_dtype, copy=False)
                )
                _register_bnds(vcontainer, cname, v_bnds)

    return new_dims, bnds_vars, set(bnds_vars.keys())


def _apply_cf_metadata(
    dimensions,
    coord_vars,
    data_vars,
    aux_vars,
    global_attrs,
    var_orig_dims=None,
    coord_orig_dims=None,
    raw_cell_methods=None,
    interval_hints=None,
    calendar=CF_CALENDAR,
    decreasing_atmos_pressure=True,
    horizontal_bounds=True,
):
    """Apply CF encodings.

    Applies CF coordinate encoding, bounds, cell methods, and
    attribute cleanup.

    :Parameters:

        dimensions: `dict`
            Raw dimension names and sizes from the dataset builder.

        coord_vars: `dict`
            Candidate 1-d dimension coordinate entries ``(dims, vals,
            attrs)``.

        data_vars: `dict`
            Data variable entries ``(dims, data, attrs)``.

        aux_vars: `dict`
            Auxiliary coordinate entries ``(dims, vals, attrs)``.

        global_attrs: `dict`
            Raw global attributes dictionary.

        var_orig_dims: `dict`, optional
            Pre-squeeze dimension sets per data variable for auxiliary
            linking.

        coord_orig_dims: `dict`, optional
            Pre-squeeze dimension sets per coordinate variable for
            auxiliary linking.

        raw_cell_methods: `dict`, optional
            Temporal and ensemble ``cell_methods`` hints per data
            variable.

        interval_hints: `tuple` of (`dict`, `dict`), optional
            Step and vertical layer bounds extracted from GRIB fields.

        calendar: `str`, default "proleptic_gregorian"
            CF calendar used when encoding datetime coordinates.

        decreasing_atmos_pressure: `bool`, default True
            If True, strictly increasing 1-s pressure axes are
            reversed to decreasing order along with matching variable
            axes.

        horizontal_bounds: `bool`, default True
            Whether to create bounds for 1-d horizontal coordinates,
            as determined by `_MIDPOINT_BOUNDS_GRID_TYPES`.

    :Returns:

        `NetCDFDataset`
            Final CF normalised specification.

    """

    def _encode_coord(name, dims, vals, attrs, is_dim_coord):
        """Encode temporal values and populate CF "axis" attributes.

        :Parameters:

            name: `str`
                Coordinate variable name.

            dims: `tuple` of `str`
                Coordinate dimension names.

            vals: array_like
                Raw coordinate values.

            attrs: `dict`
                Raw coordinate attributes.

            is_dim_coord: `bool`
                Whether the coordinate is a 1-d dimension coordinate
                eligible for ``axis`` attribution.

        :Returns:

            tuple of (tuple of `str`, numpy.ndarray, dict)
                ``(dims, encoded_array, sanitized_attrs)``.

        """
        if _is_datetime_values(vals):
            arr, attrs = _encode_cf_datetime(vals, attrs, calendar=calendar)
        elif _is_timedelta_values(vals):
            arr, attrs = _encode_cf_timedelta(vals, attrs)
        else:
            arr = np.asarray(vals)
            attrs = dict(attrs)

        if is_dim_coord and arr.dtype.kind in _NUMERIC_DTYPE_KINDS:
            if name == "latitude":
                attrs.setdefault("axis", "Y")
            elif name == "longitude":
                attrs.setdefault("axis", "X")
            elif _is_time_units(attrs.get("units")):
                attrs.setdefault("axis", "T")
            else:
                _apply_vertical_attrs(name, attrs)

        return dims, arr, _sanitize_nc_attrs(attrs)

    encoded_coords = {
        k: _encode_coord(k, dims, vals, attrs, is_dim_coord=True)
        for k, (dims, vals, attrs) in coord_vars.items()
    }
    cf_coord_vars = {}
    cf_aux_vars = {
        k: _encode_coord(k, dims, vals, attrs, is_dim_coord=False)
        for k, (dims, vals, attrs) in aux_vars.items()
    }
    for k, (dims, arr, attrs) in encoded_coords.items():
        if arr.dtype.kind in _NUMERIC_DTYPE_KINDS:
            cf_coord_vars[k] = (dims, arr, attrs)
        else:
            attrs.pop("axis", None)
            cf_aux_vars[k] = (dims, arr, attrs)

    # Strip typeOfLevel / levtype from data_vars and backfill
    # level_type onto vertical coords
    cleaned_data_vars = {}
    for vname, (vdims, data, attrs) in data_vars.items():
        attrs = _sanitize_nc_attrs(attrs)
        tol = attrs.pop("typeOfLevel", None)
        lt_mars = attrs.pop("levtype", None)
        if tol is None:
            tol = lt_mars

        vdim_set = set(vdims)
        if var_orig_dims:
            v_orig = var_orig_dims.get(vname, vdim_set)
        else:
            v_orig = vdim_set

        if tol is not None:
            for cname in _VERTICAL_NAMES:
                if cname in cf_coord_vars and cname in vdim_set:
                    cattrs = cf_coord_vars[cname][2]
                    cattrs.setdefault("level_type", str(tol))
                    _apply_vertical_attrs(cname, cattrs)
                elif cname in cf_aux_vars:
                    if coord_orig_dims:
                        in_v_orig = coord_orig_dims.get(cname, set()).issubset(
                            v_orig
                        )
                    else:
                        in_v_orig = True

                    if in_v_orig:
                        cf_aux_vars[cname][2].setdefault(
                            "level_type", str(tol)
                        )

        cleaned_data_vars[vname] = (vdims, data, attrs)

    # Order atmospheric pressure dimensions in decreasing values
    # (e.g. 1000 -> 300 hPa)
    if decreasing_atmos_pressure:
        dims_to_flip: set[str] = set()
        for cname, (cdims, arr, cattrs) in list(cf_coord_vars.items()):
            if (
                cdims == (cname,)
                and arr.ndim == 1
                and arr.size >= 2
                and arr.dtype.kind in _NUMERIC_DTYPE_KINDS
                and _is_pressure_coord(cname, cattrs)
                and np.all(np.diff(arr) > 0)
            ):
                cf_coord_vars[cname] = (cdims, arr[::-1], cattrs)
                dims_to_flip.add(cname)

        if dims_to_flip:
            for aname, (adims, aarr, aattrs) in list(
                cf_aux_vars.items()
            ):
                flipped_arr = aarr
                for ax, d in enumerate(adims):
                    if d in dims_to_flip:
                        flipped_arr = np.flip(flipped_arr, axis=ax)

                cf_aux_vars[aname] = (adims, flipped_arr, aattrs)

            for vname, (vdims, vdata, vattrs) in list(
                cleaned_data_vars.items()
            ):
                flipped_data = vdata
                for ax, d in enumerate(vdims):
                    if d in dims_to_flip:
                        if hasattr(flipped_data, "with_flipped_axis"):
                            flipped_data = flipped_data.with_flipped_axis(ax)
                        else:
                            flipped_data = np.flip(flipped_data, axis=ax)

                cleaned_data_vars[vname] = (vdims, flipped_data, vattrs)

    # A scalar level_type that could not be folded onto a vertical
    # coordinate (because there isn't one, as for surface fields)
    # becomes an attribute of the data variables.
    for lt_key in _LEVEL_TYPE_NAMES:
        lt_var = cf_aux_vars.get(lt_key)
        if lt_var is None or lt_var[0] != ():
            continue

        lt_val = str(np.asarray(lt_var[1]).item())
        del cf_aux_vars[lt_key]
        for vname, (vdims, data, attrs) in cleaned_data_vars.items():
            attrs.setdefault("level_type", lt_val)

    _add_valid_time(cf_coord_vars, cf_aux_vars)

    coordinate_scopes: dict[str, set] = {}
    cf_dimensions, bnds_vars, bnds_names = _build_cell_bounds(
        dimensions,
        cf_coord_vars,
        cf_aux_vars,
        interval_hints,
        horizontal_bounds=horizontal_bounds,
        coordinate_scopes=coordinate_scopes,
    )
    cf_aux_vars.update(bnds_vars)

    cf_vars = {}
    for vname, (vdims, data, attrs) in cleaned_data_vars.items():
        vdim_set = set(vdims)
        if var_orig_dims:
            v_orig = var_orig_dims.get(vname, vdim_set)
        else:
            v_orig = vdim_set

        linked = [
            aname
            for aname, (adims, _, _) in cf_aux_vars.items()
            if aname not in bnds_names
            and vname in coordinate_scopes.get(aname, {vname})
            and set(adims).issubset(vdim_set)
            and (
                coord_orig_dims.get(aname, set()).issubset(v_orig)
                if coord_orig_dims
                else True
            )
        ]
        if linked:
            existing = attrs.get("coordinates", "").split()
            merged = list(dict.fromkeys([*existing, *linked]))
            attrs["coordinates"] = " ".join(merged)

        if raw_cell_methods:
            cm_hints = raw_cell_methods.get(vname)
        else:
            cm_hints = None

        cm = _format_cell_methods(
            vdims, cm_hints, attrs.get("coordinates", "").split()
        )
        if cm:
            attrs.setdefault("cell_methods", cm)

        cf_vars[vname] = (vdims, data, attrs)

    global_attrs = _sanitize_nc_attrs(global_attrs)
    if any(
        vname in cf_coord_vars or vname in cf_aux_vars
        for vname in ("level", "levelist")
    ):
        global_attrs.pop("levelist", None)
        global_attrs.pop("level", None)

    if any(
        "level_type" in attrs
        for _, _, attrs in (
            *cf_coord_vars.values(),
            *cf_aux_vars.values(),
            *cf_vars.values(),
        )
    ):
        global_attrs.pop("levtype", None)
        global_attrs.pop("level_type", None)

    global_attrs["Conventions"] = CF_CONVENTIONS

    return NetCDFDataset(
        dimensions=cf_dimensions,
        coord_vars=cf_coord_vars,
        data_vars=cf_vars,
        aux_vars=cf_aux_vars,
        global_attrs=global_attrs,
    )
