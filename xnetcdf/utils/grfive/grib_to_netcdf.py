"""Convert GRIB datasets into CF compliant netCDF specifications.

This module wraps `earthkit.data`'s ``xr_engine`` builder to extract
GRIB metadata, coordinates, and deferred `numpy` array views
(`LazyTensorArray`) into a `NetCDFDataset` without importing
``xarray`` or ``dask``.

Use of ``xr_engine``
--------------------

We trust ``earthkit.data.xr_engine`` only up to a point, and use it
for the part of the job that is hard to get right across all GRIB
files: **dimension discovery**. Given a `FieldList` it:

* splits the fields into variables;
* decides which GRIB keys become dimensions (time, step, level,
  ensemble member, etc.), and orders the fields to make a complete,
  regular tensor (`FieldListTensor`);
* converts the dimension values to coordinates, and reads the
  horizontal coordinates from the grid;
* offers user-configurable `Profile` objects (``extra_dims``,
  ``variable_key``, etc.), which `earthkit_options` exposes.

Everything else is ours: the CF conventions (names, attributes,
bounds, cell methods, grid mappings, valid time, time encoding), in
`grib_cf_metadata`, `grib_time` and `grib_grid_mapping`, and the lazy,
thread-safe array access in `LazyTensorArray`. ``xr_engine``'s xarray
backend (``engine.py``) is not used at all. Under the GRIB tests only
about 1400 statements of ``xr_engine`` run, against several thousand
lines of our own.

Consequences:

* We subclass ``BackendDataBuilder``, ``SingleDatasetBuilder``,
  ``LevelPerTypeDim`` and ``EarthkitAttrsBuilder`` and override
  ``build()`` (a copy of roughly 250 lines), ``coords()`` and
  ``build_values()``, so a change to ``xr_engine`` internals can break
  us even if its public API is stable. The tests pass on earthkit-data
  1.0.0 to 1.3.1 (``builder.py`` differs by only two lines in that
  range), but not on 0.19, where ``xr_engine`` did not exist.
* Nearly all of our workarounds are for dimension discovery limits
  (the soil layer retry with ``extra_dims``, the mixed level type
  error, `_DroppedFieldsError`, dropping non-CF scalar levels), and
  so are the places to look first if this is revisited.
* Behaviour depends on the profile: ``profile='auto'`` effectively
  always resolves to ``mars``, which drops levels for some soil layers
  and tolerates variables on different single levels, whereas
  ``grib`` keeps the levels but fails when level types or values
  differ between variables.

If replacing ``xr_engine``: keep earthkit for reading fields
(``metadata``, ``values``, ``to_latlon``) and write our own strict
dimension discovery (variables, a fixed set of dimension keys, a
complete grid). Everything downstream of `LazyTensorArray` and the
CF metadata step should be unaffected, but the options in
``earthkit_options['profile_options']`` would go. The benefit is no
dependence on ``xr_engine`` internals; the cost is owning GRIB's edge
cases that earthkit and cfgrib already handle.

Spike result (Nov 2026, not committed): own dimension discovery in
about 240 lines, hooked in place of the builder and returning the same
tuple as ``build()``, passed 147 of 151 tests with the CF metadata step
unchanged. It still used earthkit's field components
(``parameter.*``, ``time.*``, ``vertical.*``, ``ensemble.*``),
``earthkit.data.indexing.tensor.FieldListTensor`` and
``xr_engine.grid.TensorGrid`` (for lat/lon). The four failures were
two tests of profile behaviour that don't apply, ``squeeze=False``
(not implemented), and our GRIB1 cm relabel, which matches earthkit's
exact attribute strings. Findings:

* Own discovery makes the soil layer retry and `_DroppedFieldsError`
  unnecessary, but earthkit's ``vertical.layer`` also rounds sub-metre
  GFS depths, so the raw ``scaledValueOf...`` keys are still needed.
* Our downstream code depends on earthkit's vocabulary (level type
  names, standard names, unit strings), which a replacement would have
  to define itself. This is the main cost.
* Passing tests are not parity: not covered were profiles and
  ``earthkit_options``, ``allow_holes``, ``level_per_type``, global
  attributes, sparse cubes and unusual step layouts, and our test data
  is thin.

"""

from __future__ import annotations

import io
import math
import os
import threading
import uuid
import weakref
from functools import lru_cache
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np

from .grib_constants import (  # noqa: F401
    CF_CALENDAR,
    CF_CONVENTIONS,
    NC_FILL_DOUBLE,
    _GRIB2_DERIVED_FORECAST_TO_CF_METHOD,
    _GRIB2_STAT_PROC_TO_CF_METHOD,
    _GRIB_STEP_TYPE_TO_CF_METHOD,
    _GRIB_STEP_UNITS_TO_SECONDS,
    _LEVEL_TYPE_NAMES,
    _MIDPOINT_BOUNDS_GRID_TYPES,
    _NUMERIC_DTYPE_KINDS,
    _STANDARD_NAMES_AS_VARIABLE_NAMES,
    _VERTICAL_NAMES,
)
from .grib_grid_mapping import (  # noqa: F401
    _apply_grid_mapping,
    _projected_grid_definition,
)
from .grib_cf_metadata import (  # noqa: F401
    _apply_cf_metadata,
    _build_cell_bounds,
    _compute_1d_spatial_bounds,
)
from .grib_time import _is_datetime_values, _is_timedelta_values
from .netcdf_dataset import NetCDFDataset  # noqa: F401
from .grib_utils import (  # noqa: F401
    _default_fill_value,
    _field_meta,
    _grid_type,
    _is_time_units,
    _unique_name,
)


_LOCK_REGISTRY = weakref.WeakValueDictionary()

_LOCK_REGISTRY_GUARD = threading.Lock()


class _DroppedFieldsError(ValueError):
    """The dimensions of a variable do not account for all its fields."""


class _PicklableLock:
    """A re-entrant lock that survives pickling.

    The underlying `threading.RLock` is not pickled. Instead each
    instance carries a token, and unpickling in a process re-uses any
    lock already registered for that token, so all copies of a lock
    within one process exclude each other.

    """

    def __init__(self, token=None):
        """Initialise the lock.

        :Parameters:

            token: `str`, optional
                Identifies the lock within a process. If not set then
                a new unique token is generated. A token that has
                already been used in this process re-uses that lock.

        """
        self._token = token or uuid.uuid4().hex
        with _LOCK_REGISTRY_GUARD:
            self._lock = _LOCK_REGISTRY.setdefault(
                self._token, threading.RLock()
            )

    def acquire(self, *args, **kwargs):
        """Acquire the lock.

        :Parameters:

            args, kwargs: optional
                Passed to the underlying `threading.RLock.acquire`.

        :Returns:

            `bool`
                Whether the lock was acquired.

        """
        return self._lock.acquire(*args, **kwargs)

    def release(self):
        """Release the lock.

        :Returns:

            `None`

        """
        self._lock.release()

    def __enter__(self):
        """Acquire the lock on entering the runtime context.

        :Returns:

            `_PicklableLock`
                The lock itself.

        """
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        """Release the lock on exiting the runtime context."""
        self._lock.release()

    def __getstate__(self):
        """Return the picklable state, which is just the token."""
        return {"token": self._token}

    def __setstate__(self, state):
        """Restore from the token, re-using any registered lock."""
        self.__init__(state["token"])


def _get_source_lock(ds):
    """Return the lock shared by everything reading from *ds*.

    The lock is cached on *ds* so that all arrays derived from the
    same `earthkit.data.FieldList` (and so the same GRIB file handles
    and caches) are serialised against each other, whereas arrays
    from different sources can be read in parallel.

    :Parameters:

        ds: `earthkit.data.FieldList`

    :Returns:

        `_PicklableLock`

    """
    with _LOCK_REGISTRY_GUARD:
        lock = getattr(ds, "_xnetcdf_lock", None)

    if lock is None:
        lock = _PicklableLock()
        with _LOCK_REGISTRY_GUARD:
            lock = getattr(ds, "_xnetcdf_lock", None) or lock
            try:
                ds._xnetcdf_lock = lock
            except AttributeError:
                pass

    return lock


def _memory_fieldlist(data, source_kwargs):
    """Return a `FieldList` of GRIB messages held in memory.

    A stream can only be read once, in order, so its `FieldList` has
    no length and no random access. The lazy arrays need random
    access, so the data are read into memory instead.

    :Parameters:

        data: `bytes`
            The GRIB messages.

        source_kwargs: `dict`
            Keyword arguments for `earthkit.data.from_source`.

    :Returns:

        `earthkit.data.FieldList`
            The fields.

    :Raises:

        `ValueError`
            If *data* contains no GRIB messages.

    """
    import earthkit.data as ekd

    if b"GRIB" not in data:
        raise ValueError("No GRIB messages found in the input")

    return ekd.from_source("memory", data, **source_kwargs).to_fieldlist()


def _as_fieldlist(ds, source_type, source_kwargs):
    """Return a `FieldList`.

    Coerces a supported GRIB input object into an
    `earthkit.data.FieldList`.

    :Parameters:

        ds: `str`, `os.PathLike`, `bytes`, file_like, `FieldList`, `Source`, or sequence of `Field`
            Input GRIB source to normalise.

        source_type: `str`, optional
            Explicit `earthkit.data.from_source` source type
            (e.g. ``'file'`` or ``'stream'``) to bypass automatic
            input type detection.

        source_kwargs: `dict`, optional
            Additional keyword arguments forwarded to
            `earthkit.data.from_source`.

    :Returns:

        `earthkit.data.FieldList`
            Normalised field list backing *ds*.

    """
    import earthkit.data as ekd

    if isinstance(ds, ekd.FieldList):
        return ds

    kw = dict(source_kwargs or {})

    # Explicit source override (e.g. source_type="stream" for custom
    # file/byte wrappers)
    if source_type is not None:
        if isinstance(ds, (bytes, bytearray, memoryview)):
            ds = io.BytesIO(ds)
        elif (
            not hasattr(ds, "read")
            and hasattr(ds, "open")
            and hasattr(ds, "fs")
        ):
            ds = ds.open()

        return ekd.from_source(source_type, ds, **kw).to_fieldlist()

    source_cls = getattr(ekd, "Source", None)
    is_ek_source = source_cls is not None and isinstance(ds, source_cls)

    if not is_ek_source:
        # Local path or remote URI string / PathLike
        if isinstance(ds, (str, os.PathLike)):
            raw = os.fspath(ds)
            parsed = urlparse(raw)
            scheme = parsed.scheme.lower()

            # Single-letter schemes (e.g. "C:\\...") are Windows drive
            # paths, not URIs
            if len(scheme) <= 1 or scheme == "file":
                if scheme == "file":
                    local_path = url2pathname(parsed.path)
                else:
                    local_path = raw

                return ekd.from_source("file", local_path, **kw).to_fieldlist()

            if scheme in ("http", "https", "ftp"):
                return ekd.from_source("url", raw, **kw).to_fieldlist()

            try:
                import fsspec
            except ImportError as exc:
                raise ImportError(
                    f"fsspec is required to open '{scheme}://' URIs"
                ) from exc

            with fsspec.open(raw, "rb") as f:
                return _memory_fieldlist(f.read(), kw)

        # Raw in-memory bytes
        if isinstance(ds, (bytes, bytearray, memoryview)):
            return _memory_fieldlist(bytes(ds), kw)

        # Already-open binary file-like object (fsspec file, open(...,
        # "rb"), BytesIO, etc.)
        if hasattr(ds, "read"):
            return _memory_fieldlist(ds.read(), kw)

        # Unopened fsspec.OpenFile
        if hasattr(ds, "open") and hasattr(ds, "fs"):
            with ds.open() as f:
                return _memory_fieldlist(f.read(), kw)

    # Sequence of individual Field objects (e.g. [ds[0], ds[2]])
    field_cls = getattr(ekd, "Field", None)
    if (
        field_cls is not None
        and isinstance(ds, (list, tuple))
        and ds
        and all(isinstance(f, field_cls) for f in ds)
    ):
        return ekd.FieldList.from_fields(ds)

    # Existing earthkit Source or wrapper (GribData, etc.)
    if callable(getattr(ds, "to_fieldlist", None)):
        return ds.to_fieldlist()

    for attr in (
        "as_fieldlist",
        "fields",
        "fieldlist",
        "_fields",
        "_fieldlist",
        "ds",
        "_ds",
    ):
        try:
            candidate = getattr(ds, attr)
        except Exception:
            continue

        if callable(candidate):
            try:
                candidate = candidate()
            except TypeError:
                continue

        if isinstance(candidate, ekd.FieldList):
            return candidate

    raise TypeError(
        f"Cannot convert {type(ds).__name__} to an earthkit.data.FieldList "
        "(available attributes: "
        f"{[a for a in dir(ds) if not a.startswith('__')]})"
    )


def _fix_land_fraction_attrs(attrs):
    """Correct the attributes of a land-sea mask that is a fraction.

    GRIB names the ECMWF ``lsm`` parameter ``land_binary_mask``, but
    its values are a fraction between 0 and 1 (units ``(0 - 1)``),
    which CF describes with ``land_area_fraction`` and units ``1``.
    Only that parameter (``paramId`` 172) is changed, so that no data
    need be read to decide.

    :Parameters:

        attrs: `dict`
            The variable attributes, updated in-place.

    :Returns:

        `None`

    """
    if (
        attrs.get("paramId") != 172
        or attrs.get("standard_name") != "land_binary_mask"
    ):
        return

    units = str(attrs.get("units", "")).replace(" ", "")
    if units in ("(0-1)", "percent", "%"):
        attrs["standard_name"] = "land_area_fraction"
        attrs["units"] = "1"


def _extract_grib_cell_method_hints(source):
    """Infer CF cell_methods from a variable's GRIB field list.

    Inspects the first and last fields of ``source`` for ``stepType``,
    ``typeOfStatisticalProcessing``, and ``derivedForecast`` keys.

    :Parameters:

        source: `earthkit.data.FieldList`
            Field list belonging to a single variable tensor.

    :Returns:

        `tuple` of (`str` or `None`, `str` or `None`)
            ``(temporal_cf_method, ensemble_cf_method)``, where either
            element is ``None`` if absent or inconsistent across
            sampled fields.

    """
    try:
        n = len(source)
    except Exception:
        return None, None

    if n == 0:
        return None, None

    if n == 1:
        samples = [source[0]]
    else:
        samples = [source[0], source[-1]]

    temporal_methods: set[str | None] = set()
    ensemble_methods: set[str | None] = set()

    for fld in samples:
        t_method = None
        step_type = _field_meta(fld, "stepType")
        if isinstance(step_type, str):
            t_method = _GRIB_STEP_TYPE_TO_CF_METHOD.get(step_type.lower())

        if t_method is None:
            stat_proc = _field_meta(fld, "typeOfStatisticalProcessing")
            if isinstance(stat_proc, (int, np.integer)):
                t_method = _GRIB2_STAT_PROC_TO_CF_METHOD.get(int(stat_proc))

        temporal_methods.add(t_method)

        ens_method = None
        derived = _field_meta(fld, "derivedForecast")
        if isinstance(derived, (int, np.integer)):
            ens_method = _GRIB2_DERIVED_FORECAST_TO_CF_METHOD.get(int(derived))

        ensemble_methods.add(ens_method)

    if len(temporal_methods) == 1:
        temporal = next(iter(temporal_methods))
    else:
        temporal = None

    if len(ensemble_methods) == 1:
        ensemble = next(iter(ensemble_methods))
    else:
        ensemble = None

    return temporal, ensemble


def _extract_grib_step_intervals(fields):
    """Get the forecast step intervals of GRIB fields.

    :Parameters:

        fields: iterable of `earthkit.data` fields
            The fields of one data variable.

    :Returns:

        `dict`
            Maps each end step (in seconds) of a non-instantaneous
            field to its ``(start_seconds, end_seconds)``, or to
            `None` if fields with that end step disagree on the
            start step. Empty for instantaneous variables.

    """
    step_intervals_s = {}
    try:
        fields = list(fields)
    except Exception:
        return step_intervals_s

    for fld in fields:
        step_type = _field_meta(fld, "stepType")
        stat_proc = _field_meta(fld, "typeOfStatisticalProcessing")
        is_interval_type = (
            isinstance(step_type, str) and step_type.lower() != "instant"
        ) or isinstance(stat_proc, (int, np.integer))

        start_step = _field_meta(fld, "startStep")
        end_step = _field_meta(fld, "endStep")
        if (
            is_interval_type
            and isinstance(start_step, (int, float, np.number))
            and isinstance(end_step, (int, float, np.number))
        ):
            s_val, e_val = float(start_step), float(end_step)
            if s_val != e_val:
                su = _field_meta(fld, "stepUnits")
                if isinstance(su, (int, np.integer)):
                    scale = _GRIB_STEP_UNITS_TO_SECONDS.get(int(su), 3600)
                else:
                    scale = 3600

                e_sec = int(round(e_val * scale))
                s_sec = int(round(s_val * scale))
                interval = (s_sec, e_sec)
                if step_intervals_s.setdefault(e_sec, interval) != interval:
                    # Fields ending at the same step but starting at
                    # different steps can not share step bounds
                    step_intervals_s[e_sec] = None

    return step_intervals_s


def _extract_grib_level_intervals(ds):
    """Get vertical layer bounds from GRIB fields.

    :Parameters:

        ds: `earthkit.data.FieldList`
            Full GRIB field list to scan for multi-level layer bounds
            (``topLevel``/``bottomLevel``).

    :Returns:

        `dict`
            Maps level coordinate values to ``(top_level,
            bottom_level)``.

    """
    level_intervals = {}
    try:
        fields = list(ds)
    except Exception:
        return level_intervals

    for fld in fields:
        top_lvl = _field_meta(fld, "topLevel")
        bot_lvl = _field_meta(fld, "bottomLevel")
        lvl = _field_meta(fld, "level")
        if (
            isinstance(top_lvl, (int, float, np.number))
            and isinstance(bot_lvl, (int, float, np.number))
            and float(top_lvl) != float(bot_lvl)
        ):
            if isinstance(lvl, (int, float, np.number)):
                key_lvl = float(lvl)
            else:
                key_lvl = float(top_lvl)

            level_intervals.setdefault(
                key_lvl, (float(top_lvl), float(bot_lvl))
            )

    return level_intervals


class LazyTensorArray:
    """Pure `numpy` lazy array backed by an `earthkit.data` Tensor.

    Supports indexing, while tracking virtual squeezed and reversed
    axes lazily.

    :Parameters:

        tensor:
            Underlying `earthkit.data` field tensor object.

        dims: iterable of `str`
            Exposed dimension names matching the unsqueezed axes.

        shape: iterable of `int`
            Raw shape of `tensor` prior to applying `squeeze_axes`.

        array_namespace:
            Array API namespace passed to `tensor.to_array`.

        dtype: `numpy.dtype` or type
            Target `numpy` data type of materialised slices.

        var_name: `str`
            Variable name used in `__repr__` and closed-array error
            messages.

        squeeze_axes: `tuple` of `int`, default ()
            Raw axis indices of singleton dimensions to drop from the
            exposed view.

        flip_axes: `tuple` of `int`, default ()
            Raw axis indices along which indexing should be reversed.

        lock: `_PicklableLock`, optional
            Lock guarding `earthkit` tensor reads. It should be
            shared by all arrays backed by the same GRIB source. If
            not provided, a new lock private to this array is used.

    .. note:: **Thread safety.** All reads from a GRIB source are
              serialised by one lock, shared by every array made
              from that source (see `_get_source_lock`), so
              concurrent reads from threads are correct but do not
              run in parallel. This is deliberately conservative.
              `earthkit.data` has no source-wide lock of its own: its
              own arrays lock per variable, which does not protect
              two variables that read from the same file. Decoding
              in ecCodes does release the GIL (measured in November
              2026 with ecCodes 2.50.0 and `earthkit.data` 1.3.1: with
              one handle per thread it was 3.4x faster on 4 threads
              than on 1, and reads through a shared earthkit field
              were up to 3.6x faster), and 8 threads reading a
              shared field list without a lock gave no wrong values.
              However, that is not a guarantee, as it depends on
              ecCodes having been built with thread support
              (``ECCODES_THREADS``, see
              `eccodes.codes_get_features`) and on how `earthkit.data`
              shares file handles, which has not been audited. If
              parallel decoding is ever wanted, the lock could be
              narrowed or made optional, after testing against
              `earthkit.data`'s reader internals.

    .. note:: The lock pickles safely (see `_PicklableLock`), and a
              `LazyTensorArray` as a whole has been tested with the
              dask ``processes`` scheduler. Pickling the underlying
              `earthkit` tensor is governed by `earthkit.data`'s
              ``grib-file-serialisation-policy`` configuration, which
              is not handled here, and has not been tested with a
              distributed scheduler.

    """

    def __init__(
        self,
        tensor,
        dims,
        shape,
        array_namespace,
        dtype,
        var_name,
        squeeze_axes: tuple[int, ...] = (),
        flip_axes: tuple[int, ...] = (),
        lock: _PicklableLock | None = None,
        fill_value=None,
    ):
        self.tensor = tensor
        self._raw_shape = tuple(shape)
        self.squeeze_axes = tuple(sorted(squeeze_axes))
        self.flip_axes = tuple(sorted(flip_axes))
        squeezed = set(self.squeeze_axes)
        self.dims = tuple(dims)
        self.shape = tuple(
            s for i, s in enumerate(self._raw_shape) if i not in squeezed
        )
        self.ndim = len(self.shape)
        self.size = math.prod(self.shape)
        self.dtype = np.dtype(dtype)
        self.fill_value = fill_value
        self.array_namespace = array_namespace
        self._var_name = var_name
        self.lock = lock if lock is not None else _PicklableLock()

    def __getstate__(self):
        """Return the picklable state.

        :Returns:

            `dict`
                The instance attributes, with the array namespace
                replaced by its name when it has one.

        """
        # Array namespace objects hold a module, so pickle them by name
        state = self.__dict__.copy()
        namespace = state["array_namespace"]
        state["array_namespace"] = getattr(
            namespace, "_earthkit_array_namespace_name", namespace
        )
        return state

    def __setstate__(self, state):
        """Restore the instance attributes from *state*."""
        self.__dict__.update(state)

    @property
    def nbytes(self):
        """Total uncompressed size in bytes of the full array.

        :Returns:

            `int`

        """
        return self.size * self.dtype.itemsize

    @property
    def chunks(self):
        """Natural GRIB field-aligned chunk shape for this array.

        :Returns:

            `tuple` of `int`
                A chunk size of 1 for each non-horizontal dimension,
                and the field shape for the horizontal ones, so that
                each chunk is a whole GRIB field.

        """
        field_shape = tuple(
            int(n)
            for n in getattr(self.tensor, "field_shape", self.shape[-2:])
        )
        n_field = min(self.ndim, len(field_shape))
        n_outer = self.ndim - n_field
        return (1,) * n_outer + field_shape[len(field_shape) - n_field :]

    def with_squeezed_axis(self, axis):
        """Return a new `LazyTensorArray` view with *axis* squeezed out.

        :Parameters:

            axis: `int`
                Exposed axis index (of size 1) to remove.

        :Returns:

            `LazyTensorArray`
                New lazy view sharing the underlying tensor with
                *axis* hidden.

        """
        squeezed = set(self.squeeze_axes)
        exposed_to_raw = [
            i for i in range(len(self._raw_shape)) if i not in squeezed
        ]
        raw_axis = exposed_to_raw[axis]
        new_dims = tuple(d for i, d in enumerate(self.dims) if i != axis)
        return LazyTensorArray(
            self.tensor,
            new_dims,
            self._raw_shape,
            self.array_namespace,
            self.dtype,
            self._var_name,
            squeeze_axes=(*self.squeeze_axes, raw_axis),
            flip_axes=self.flip_axes,
            lock=self.lock,
            fill_value=self.fill_value,
        )

    def with_flipped_axis(self, axis):
        """Return a new `LazyTensorArray` view reversed along *axis*.

        :Parameters:

            axis: `int`
                Exposed axis index whose coordinate order should be
                toggled.

        :Returns:

            `LazyTensorArray`
                New lazy view sharing the underlying tensor with
                *axis* flipped.

        """
        squeezed = set(self.squeeze_axes)
        exposed_to_raw = [
            i for i in range(len(self._raw_shape)) if i not in squeezed
        ]
        raw_axis = exposed_to_raw[axis]
        flipped = set(self.flip_axes)
        if raw_axis in flipped:
            flipped.remove(raw_axis)
        else:
            flipped.add(raw_axis)

        return LazyTensorArray(
            self.tensor,
            self.dims,
            self._raw_shape,
            self.array_namespace,
            self.dtype,
            self._var_name,
            squeeze_axes=self.squeeze_axes,
            flip_axes=tuple(flipped),
            lock=self.lock,
            fill_value=self.fill_value,
        )

    def close(self):
        """Release the reference to the underlying `earthkit` tensor."""
        with self.lock:
            self.tensor = None

    def __enter__(self):
        """Enter the runtime context for this lazy array.

        :Returns:

            `LazyTensorArray`
                The array itself.

        """
        return self

    def __exit__(self, *exc):
        """Exit the runtime context and release the underlying tensor.

        The array is closed with `close`.

        """
        self.close()

    def _prepare_tensor_key(self, key):
        """Translate an index expression into raw tensor coordinates.

        :Parameters:

            key: `int`, `slice`, `Ellipsis`, array_like, or `tuple`
                Indexing expression relative to the exposed
                (squeezed/flipped) view. Integers and integer
                arrays may be negative. Boolean arrays must be 1-d
                and span a whole axis. ``None`` is not supported.
                Multiple array indices are applied independently to
                their own axes (orthogonal indexing, as in
                `netCDF4`), not pointwise as in `numpy`. An
                `IndexError` is raised for out of bounds indices.

        :Returns:

            `tuple` of (`tuple`, `tuple` of `int`) or `numpy.ndarray`
                ``(raw_key, post_flip_axes)`` ready for
                ``self.tensor[raw_key]``, or an empty `numpy.ndarray`
                directly when any slice/index is zero length.

        """
        if not isinstance(key, tuple):
            key = (key,)

        if any(k is None for k in key):
            raise IndexError(
                "numpy.newaxis (None) is not supported when indexing "
                f"{self!r}"
            )

        n_ellipsis = sum(k is Ellipsis for k in key)
        if n_ellipsis > 1:
            raise IndexError("an index can only have a single ellipsis")

        if n_ellipsis:
            idx = next(i for i, k in enumerate(key) if k is Ellipsis)
            n_missing = self.ndim - (len(key) - 1)
            key = key[:idx] + (slice(None),) * n_missing + key[idx + 1 :]

        if len(key) > self.ndim:
            raise IndexError(
                f"too many indices for {self!r}: array is "
                f"{self.ndim}-dimensional, but {len(key)} were indexed"
            )

        if len(key) < self.ndim:
            key = key + (slice(None),) * (self.ndim - len(key))

        norm_exposed = []
        for axis, (k, dim_size) in enumerate(zip(key, self.shape)):
            if not isinstance(k, slice):
                if not isinstance(k, (int, np.integer)):
                    k = np.asarray(k)
                    if k.ndim == 0 and k.dtype.kind in "iu":
                        k = int(k)

            if isinstance(k, (int, np.integer)):
                k = int(k)
                if not -dim_size <= k < dim_size:
                    raise IndexError(
                        f"index {k} is out of bounds for axis {axis} "
                        f"with size {dim_size}"
                    )

                if k < 0:
                    k += dim_size
            elif isinstance(k, np.ndarray):
                if k.dtype.kind == "b":
                    if k.ndim != 1 or k.shape[0] != dim_size:
                        raise IndexError(
                            f"boolean index for axis {axis} must be 1-d "
                            f"with length {dim_size}, got shape {k.shape}"
                        )

                    k = np.flatnonzero(k)
                elif k.dtype.kind in "iu":
                    if k.size and (
                        k.min() < -dim_size or k.max() >= dim_size
                    ):
                        raise IndexError(
                            f"index array for axis {axis} has values out "
                            f"of bounds for size {dim_size}"
                        )

                    k = np.where(k < 0, k + dim_size, k)
                elif k.size or k.dtype.kind != "f":
                    raise IndexError(
                        "only integers, slices, Ellipsis, and integer or "
                        f"boolean arrays are valid indices, not {k.dtype}"
                    )
                else:
                    # Empty list: np.asarray([]) is float64
                    k = k.astype(int)

            norm_exposed.append(k)

        it = iter(norm_exposed)
        squeezed = set(self.squeeze_axes)
        flipped = set(self.flip_axes)
        raw_key = []
        post_flip_axes: list[int] = []
        empty_shape: list[int] = []
        has_empty = False
        out_ax = 0

        for raw_idx, raw_size in enumerate(self._raw_shape):
            if raw_idx in squeezed:
                raw_key.append(0)
                continue

            k = next(it)
            is_flipped = raw_idx in flipped

            if isinstance(k, int):
                if is_flipped:
                    raw_k = raw_size - 1 - k
                else:
                    raw_k = k

                raw_key.append(raw_k)
            elif isinstance(k, slice):
                if is_flipped:
                    base = range(raw_size)[::-1]
                else:
                    base = range(raw_size)

                rng = base[k]
                empty_shape.append(len(rng))
                if len(rng) == 0:
                    has_empty = True
                    raw_key.append(slice(0, 0, 1))
                elif rng.step > 0:
                    raw_key.append(slice(rng.start, rng.stop, rng.step))
                else:
                    rev = rng[::-1]
                    raw_key.append(slice(rev.start, rev.stop, rev.step))
                    post_flip_axes.append(out_ax)

                out_ax += 1
            else:
                idx_arr = np.asarray(k)
                if is_flipped:
                    idx_arr = (raw_size - 1) - idx_arr

                raw_key.append(idx_arr)
                empty_shape.extend(idx_arr.shape)
                if idx_arr.size == 0:
                    has_empty = True

                out_ax += idx_arr.ndim

        if has_empty:
            return np.empty(tuple(empty_shape), dtype=self.dtype)

        return tuple(raw_key), tuple(post_flip_axes)

    def __getitem__(self, key):
        """Return a slice from the backing GRIB tensor.

        :Parameters:

            key: `int`, `slice`, `Ellipsis`, array_like, or `tuple`
                Index expression.

        :Returns:

            `numpy.ndarray`
                Materialised array slice with singleton
                integer-indexed axes squeezed and negative-step or
                flipped axes oriented properly.

        """
        prepared = self._prepare_tensor_key(key)
        if isinstance(prepared, np.ndarray):
            return prepared

        norm_key, post_flip_axes = prepared
        with self.lock:
            if self.tensor is None:
                raise ValueError(
                    "I/O operation on closed LazyTensorArray "
                    f"({self._var_name!r})."
                )

            r = self.tensor[norm_key]
            field_index = r.field_indexes(norm_key)
            if self.tensor.is_full_field(field_index):
                field_index = None

            result = r.to_array(
                index=field_index,
                array_namespace=self.array_namespace,
                dtype=self.dtype,
            )

            singles = [
                i
                for i in range(len(r.user_shape))
                if isinstance(norm_key[i], int)
            ]
            if singles:
                result = result.squeeze(axis=tuple(singles))

            arr = np.asarray(result)
            if self.fill_value is not None and arr.dtype.kind == "f":
                # Missing GRIB points arrive as NaN; netCDF expects the
                # `_FillValue` instead
                arr = np.where(np.isnan(arr), self.fill_value, arr)

            if post_flip_axes:
                arr = np.flip(arr, axis=post_flip_axes)

            return arr

    def __array__(self, dtype=None, copy=None):
        """Materialise the entire array via `numpy.asarray(self)`.

        :Parameters:

            dtype: `numpy.dtype` or type, optional
                Optional target dtype requested by `numpy`.

            copy: `bool`, optional
                Accepted for `numpy` 2.x `__array__` protocol
                compatibility.

        :Returns:

            `numpy.ndarray`
                Full materialised data array.

        """
        arr = self[tuple(slice(None) for _ in self.shape)]
        if dtype is not None:
            return np.asarray(arr, dtype=dtype)

        return arr

    def __repr__(self):
        """Return a concise string representation of the lazy array.

        :Returns:

            `str`
                The variable name, shape and data type.

        """
        return (
            f"LazyTensorArray(name={self._var_name!r}, "
            f"shape={self.shape}, dtype={self.dtype})"
        )


def _resolve_profile(ds, profile):
    """Resolve the GRIB profile.

    Resolves ``profile="auto"`` into a concrete `earthkit.data` profile
    name.

    :Parameters:

        ds: `earthkit.data.FieldList`
            Input field list inspected when *profile* is ``'auto'``.

        profile: `str` or `Profile`
            Requested profile name or object.

    :Returns:

        `str` or `Profile`
            Resolved profile name (``'mars'`` if MARS keys can be read
            from the first field, ``'grib'`` otherwise) or the
            original *profile* value if not ``'auto'``.

    """
    if not isinstance(profile, str) or profile != "auto":
        return profile

    # The MARS profile also suits non-MARS files: it copes with
    # variables on different single levels, which the "grib" profile
    # does not.
    try:
        field = ds[0]
        if (
            _field_meta(field, "mars.class") is not None
            or _field_meta(field, "levtype") is not None
        ):
            return "mars"

    except Exception:
        pass

    return "grib"


@lru_cache(maxsize=1)
def _get_dataset_builder_cls():
    """Construct and cache the `NetCDFDatasetBuilder` class.

    The class is defined inside this function because its base
    classes come from the optional, slow-to-import `earthkit.data`
    package, which is only imported on the first call. The result is
    cached with ``lru_cache(maxsize=1)``, so subsequent calls return
    the same class object, rather than redefining the classes. Only
    the class is cached, not any builder instances, which are created
    afresh for each dataset.

    :Returns:

            Cached `NetCDFDatasetBuilder` subclass of
            `earthkit.data.xr_engine.builder.SingleDatasetBuilder`.

    """
    # If eckit is installed, initialise it before importing
    # `earthkit.data.xr_engine.builder` to prevent C++ library
    # initialisation order conflicts with `pyproj`. This only arises
    # when eckit comes from pip, as its wheels bundle their own PROJ
    # library that clashes with the one used by a conda-installed
    # `pyproj`. It is not needed with an all-conda environment, in
    # which eckit is absent.
    try:
        import eckit  # noqa: #401
    except ImportError:
        pass

    from earthkit.data.xr_engine.accessor import EarthkitAttrsBuilder
    from earthkit.data.xr_engine.builder import (
        BackendDataBuilder,
        LevelPerTypeDim,
        SingleDatasetBuilder,
    )

    class NetCDFBackendDataBuilder(BackendDataBuilder):
        """Backend builder.

        Backend builder producing plain dictionaries and
        `LazyTensorArray`s.

        """

        def __init__(
            self, *args, squeeze_singletons=False, lock=None, **kwargs
        ):
            """Initialise the netCDF backend data builder.

            :Parameters:

                *args
                    Positional arguments forwarded to
                    `BackendDataBuilder`.

                squeeze_singletons: `bool`, default False
                    Whether to drop size 1, non-horizontal dimensions
                    after dimension renaming and ownership tracking.

                lock: `_PicklableLock`, optional
                    The lock shared by the `LazyTensorArray`
                    instances that are created.

                **kwargs
                    Keyword arguments forwarded to
                    `BackendDataBuilder`.

            """
            super().__init__(*args, **kwargs)
            self._squeeze_singletons = squeeze_singletons
            self._lock = lock

        def _make_field_coords(self):
            """Make coordinates.

            Builds horizontal grid coordinate entries from `self.grid`.

            :Returns:

                `dict`
                    Grid coordinate variables mapped to ``(dims,
                    values, attrs)``.

            """
            r = {}
            for k, v in self.grid.coords.items():
                dims = tuple(self.grid.coords_dim[k])
                attrs = dict(self.profile.attrs.coord_attrs.get(k, {}))
                r[k] = (dims, np.asarray(v), attrs)

            return r

        def coords(self):
            """Collect and convert all tensor and field coordinates.

            :Returns:

                `dict`
                    Combined coordinate dictionary mapped to ``(dims,
                    values, attrs)``.

            """
            r = {}
            used: set[str] = set()
            for k, coord in self.tensor_coords.items():
                # convert() must run before attrs() because StepCoord
                # sets self.resolution in convert()
                vals = coord.convert(self.profile)
                attrs = dict(coord.attrs(self.profile))
                r[_unique_name(k, used)] = (tuple(coord.dims), vals, attrs)

            for k, entry in self.field_coords.items():
                r[_unique_name(k, used)] = entry

            return r

        def build_values(self, tensor, var_dims, name):
            """Wrap or materialise a variable's `earthkit` field tensor.

            :Parameters:

                tensor:
                    `earthkit.data` tensor object for a single
                    variable.

                var_dims: iterable of `str`
                    Dimension names corresponding to *tensor*'s axes.

                name: `str`
                    Variable name.

            :Returns:

                `LazyTensorArray` or `numpy.ndarray`
                   `LazyTensorArray` when `self.profile.lazy_load` is
                    True, or a concrete `numpy.ndarray` otherwise.

            """
            tensor.source = tensor.source.unwrap()
            n_expected = math.prod(tensor.user_shape)
            if len(tensor.source) != n_expected:
                raise _DroppedFieldsError(
                    f"Variable {name!r} has {len(tensor.source)} GRIB "
                    f"fields but its dimensions only account for "
                    f"{n_expected}, so fields would be silently dropped. "
                    "The profile in use does not expose all the "
                    "distinguishing keys (e.g. the level for layer or "
                    "non-MARS level types). Try "
                    "earthkit_options={'profile_options': {'name': "
                    "'grib'}}, or add the distinguishing keys with "
                    "earthkit_options={'profile_options': "
                    "{'extra_dims': [...]}}."
                )

            fill_value = _default_fill_value(self.dtype)
            if not self.profile.lazy_load:
                arr = np.asarray(
                    tensor.to_array(
                        array_namespace=self.array_namespace, dtype=self.dtype
                    )
                )
                if fill_value is not None:
                    arr = np.where(np.isnan(arr), fill_value, arr)

                return arr

            return LazyTensorArray(
                tensor,
                var_dims,
                tensor.full_shape,
                self.array_namespace,
                self.dtype,
                name,
                lock=self._lock,
                fill_value=fill_value,
            )

        @staticmethod
        def _apply_dim_rename(mapping, dimensions, all_coords, data_vars):
            """Rename dimensions.

            Renames dimensions across *dimensions*, *all_coords*, and
            *data_vars*.

            :Parameters:

                mapping: `dict`
                    Source-to-target dimension name mapping.

                dimensions: `dict`
                    Current dimension sizes.

                all_coords: `dict`
                    Current coordinate entries.

                data_vars: `dict`
                    Current data variable entries.

            :Returns:

                (`dict`, `dict`, `dict`)
                    Updated ``(dimensions, all_coords, data_vars)``.

            """
            if not mapping:
                return dimensions, all_coords, data_vars

            used_dims = set()
            dim_map = {}
            new_dims = {}
            for k, v in dimensions.items():
                new_k = _unique_name(mapping.get(k, k), used_dims)
                dim_map[k] = new_k
                new_dims[new_k] = v

            used_coords = set()
            new_coords = {}
            for k, (dims, vals, attrs) in all_coords.items():
                mapped_dims = tuple(dim_map.get(d, d) for d in dims)
                desired_k = dim_map.get(k, mapping.get(k, k))
                new_k = _unique_name(desired_k, used_coords)
                new_coords[new_k] = (mapped_dims, vals, attrs)

            new_vars = {
                k: (tuple(dim_map.get(d, d) for d in dims), data, attrs)
                for k, (dims, data, attrs) in data_vars.items()
            }
            return new_dims, new_coords, new_vars

        @staticmethod
        def _squeeze_singleton_dim(
            dim_name, dimensions, all_coords, data_vars
        ):
            """Drop a size 1 dimension.

            Drops a size 1 dimension from ``dimensions``,
            ``all_coords``, and ``data_vars``.

            :Parameters:

                dim_name: `str`
                    Name of the singleton dimension to squeeze.

                dimensions: `dict`
                    Current dimension sizes.

                all_coords: `dict`
                    Current coordinate entries.

                data_vars: `dict`
                    Current data variable entries.

                :Returns:

                    (`dict`, `dict`, dict)
                        Updated ``(dimensions, all_coords,
                        data_vars)`` with ``dim_name`` removed.

            """
            if dimensions.get(dim_name) != 1:
                return dimensions, all_coords, data_vars

            new_dims = {k: v for k, v in dimensions.items() if k != dim_name}

            new_coords = {}
            for k, (dims, vals, attrs) in all_coords.items():
                if dim_name in dims:
                    ax = dims.index(dim_name)
                    squeezed_dims = tuple(d for d in dims if d != dim_name)
                    squeezed_vals = np.squeeze(np.asarray(vals), axis=ax)
                    new_coords[k] = (squeezed_dims, squeezed_vals, attrs)
                else:
                    new_coords[k] = (dims, vals, attrs)

            new_vars = {}
            for k, (dims, data, attrs) in data_vars.items():
                if dim_name in dims:
                    ax = dims.index(dim_name)
                    squeezed_dims = tuple(d for d in dims if d != dim_name)
                    if isinstance(data, LazyTensorArray):
                        squeezed_data = data.with_squeezed_axis(ax)
                    else:
                        squeezed_data = np.squeeze(data, axis=ax)

                    new_vars[k] = (squeezed_dims, squeezed_data, attrs)
                else:
                    new_vars[k] = (dims, data, attrs)

            return new_dims, new_coords, new_vars

        def build(self):  # noqa: D205
            """Extract raw dimensions, coordinates, variables, and GRIB
            metadata hints.

            :Returns:

                `tuple`
                     Nine-element `tuple` ``(dimensions, coord_vars,
                     dedup_data_vars, dedup_aux_vars, global_attrs,
                     var_orig_dims, coord_orig_dims, raw_cell_methods,
                     (var_step_intervals, level_intervals))`` ready for
                     `_apply_cf_metadata`.

            """
            if self.profile.allow_holes:
                global_tensor_dims, self.raw_global_tensor_coords, _ = (
                    self.prepare_tensor(self.ds, self.dims, "<ALL VARIABLES>")
                )
                for d in global_tensor_dims:
                    if isinstance(d, LevelPerTypeDim):
                        raise NotImplementedError(
                            "level_dim_mode='level_per_type' not yet "
                            "supported when allow_holes=True"
                        )

                    k, c = d.as_coord(
                        self.raw_global_tensor_coords[d.key], self.ds
                    )
                    self.tensor_coords[k] = c

            var_builders = self.pre_build_variables()

            if (
                self.profile.add_valid_time_coord
                and "valid_time" not in [d.name for d in self.dims]
                and "time.valid_datetime" not in self.tensor_coords
            ):
                time_dim_names = self.profile.dims.active_time_dim_names
                if time_dim_names:
                    self.profile.aux_coords.setdefault(
                        "valid_time", ("time.valid_datetime", time_dim_names)
                    )

            self.collect_aux_coords()

            global_attrs = dict(
                self.profile.attrs.builder.build(
                    self.ds, var_builders, rename=True
                )
            )
            all_coords = self.coords()

            data_vars = {}
            raw_cell_methods = {}
            var_step_intervals = {}
            used_raw_vars = set()
            for k, vb in var_builders.items():
                attrs = dict(vb.attrs)
                if self.profile.add_earthkit_attrs:
                    ek_attrs = EarthkitAttrsBuilder().build(
                        vb.tensor.source[0]
                    )
                    if ek_attrs:
                        attrs.update(ek_attrs)

                attrs.update(vb.fixed_local_attrs)
                _fix_land_fraction_attrs(attrs)
                if attrs.get("units") == "dimensionless":
                    attrs["units"] = "1"

                # ecCodes calls ECMWF soil temperature level 1 (139)
                # "surface_temperature", but it is for a layer
                if (
                    attrs.get("paramId") == 139
                    and attrs.get("standard_name") == "surface_temperature"
                ):
                    del attrs["standard_name"]

                data = vb.data_maker(vb.tensor, vb.var_dims, vb.name)
                fill_value = _default_fill_value(data.dtype)
                if fill_value is not None:
                    attrs.setdefault("_FillValue", fill_value)

                vname = _unique_name(
                    self.profile.variable.rename(k), used_raw_vars
                )
                data_vars[vname] = (tuple(vb.var_dims), data, attrs)
                raw_cell_methods[vname] = _extract_grib_cell_method_hints(
                    vb.tensor.source
                )
                var_step_intervals[vname] = _extract_grib_step_intervals(
                    vb.tensor.source
                )

            level_intervals = _extract_grib_level_intervals(self.ds)

            dimensions = {}
            for dims, data, _ in data_vars.values():
                for d, n in zip(dims, data.shape):
                    dimensions.setdefault(d, int(n))

            for dims, vals, _ in all_coords.values():
                for d, n in zip(dims, np.shape(vals)):
                    dimensions.setdefault(d, int(n))

            dim_handler = self.profile.dims
            pass1 = {
                d.key: d.get_simple_name()
                for d in dim_handler.dims.values()
                if d.key in dimensions and d.get_simple_name() != d.key
            }
            dimensions, all_coords, data_vars = self._apply_dim_rename(
                pass1, dimensions, all_coords, data_vars
            )

            if dim_handler.rename_dims_map:
                pass2 = {
                    k: v
                    for k, v in dim_handler.rename_dims_map.items()
                    if k in dimensions
                }
                dimensions, all_coords, data_vars = self._apply_dim_rename(
                    pass2, dimensions, all_coords, data_vars
                )

            # Record pre-squeeze dimension ownership so scalar coords
            # only link to their parent vars
            var_orig_dims = {
                k: set(dims) for k, (dims, _, _) in data_vars.items()
            }
            coord_orig_dims = {
                k: set(dims) for k, (dims, _, _) in all_coords.items()
            }

            grid_dims = {
                d for dims in self.grid.coords_dim.values() for d in dims
            }
            if self._squeeze_singletons:
                to_squeeze = [
                    d
                    for d, n in dimensions.items()
                    if n == 1 and d not in grid_dims
                ]
            else:
                to_squeeze = [
                    d for d in _LEVEL_TYPE_NAMES if dimensions.get(d) == 1
                ]

            for dim_name in to_squeeze:
                dimensions, all_coords, data_vars = (
                    self._squeeze_singleton_dim(
                        dim_name, dimensions, all_coords, data_vars
                    )
                )

            # Fold scalar level_type/levtype (MARS) onto the vertical
            # coordinate
            for lt_key in _LEVEL_TYPE_NAMES:
                if lt_key in all_coords and all_coords[lt_key][0] == ():
                    lt_val = str(np.asarray(all_coords[lt_key][1]).item())
                    rename_map = dim_handler.rename_dims_map or {}
                    preferred = [
                        rename_map.get("level", "level"),
                        rename_map.get("levelist", "levelist"),
                        "level",
                        "levelist",
                    ]
                    target_vert = next(
                        (k for k in preferred if k in all_coords),
                        next(
                            (
                                k
                                for k in all_coords
                                if k in _VERTICAL_NAMES
                                and k not in _LEVEL_TYPE_NAMES
                            ),
                            None,
                        ),
                    )
                    if target_vert is not None:
                        v_dims, v_vals, v_attrs = all_coords[target_vert]
                        v_attrs = dict(v_attrs)
                        v_attrs.setdefault("level_type", lt_val)
                        all_coords[target_vert] = (v_dims, v_vals, v_attrs)
                        del all_coords[lt_key]
                        coord_orig_dims.pop(lt_key, None)

            coord_vars = {}
            raw_aux_vars = {}
            for name, entry in all_coords.items():
                dims, vals, _ = entry
                is_numeric_or_temporal = (
                    np.asarray(vals).dtype.kind in _NUMERIC_DTYPE_KINDS
                    or _is_datetime_values(vals)
                    or _is_timedelta_values(vals)
                )
                if (
                    dims == (name,)
                    and name in dimensions
                    and is_numeric_or_temporal
                ):
                    coord_vars[name] = entry
                else:
                    raw_aux_vars[name] = entry

            # Enforce a single collision-free variable namespace
            # across coord_vars, data_vars, and aux_vars
            used_var_names: set[str] = set(coord_vars.keys())
            dim_names = set(dimensions.keys())

            dedup_data_vars = {}
            for vname, entry in data_vars.items():
                forbidden = used_var_names | dim_names
                new_vname = _unique_name(vname, forbidden)
                used_var_names.add(new_vname)
                dedup_data_vars[new_vname] = entry
                if new_vname != vname:
                    if vname in var_orig_dims:
                        var_orig_dims[new_vname] = var_orig_dims.pop(vname)

                    if vname in raw_cell_methods:
                        raw_cell_methods[new_vname] = raw_cell_methods.pop(
                            vname
                        )

                    if vname in var_step_intervals:
                        var_step_intervals[new_vname] = (
                            var_step_intervals.pop(vname)
                        )

            dedup_aux_vars = {}
            for aname, entry in raw_aux_vars.items():
                adims = entry[0]
                is_own_dim_aux = adims == (aname,) and aname in dim_names
                if is_own_dim_aux:
                    forbidden = used_var_names
                else:
                    forbidden = used_var_names | dim_names

                new_aname = _unique_name(aname, forbidden)
                used_var_names.add(new_aname)
                dedup_aux_vars[new_aname] = entry
                if new_aname != aname and aname in coord_orig_dims:
                    coord_orig_dims[new_aname] = coord_orig_dims.pop(aname)

            return (
                dimensions,
                coord_vars,
                dedup_data_vars,
                dedup_aux_vars,
                global_attrs,
                var_orig_dims,
                coord_orig_dims,
                raw_cell_methods,
                (var_step_intervals, level_intervals),
            )

    class NetCDFDatasetBuilder(SingleDatasetBuilder):  # noqa :D209
        """`SingleDatasetBuilder` subclass wired to
        `NetCDFBackendDataBuilder`."""

        def __init__(
            self, ds, profile="auto", backend_kwargs=None, lock=None, **kwargs
        ):
            """Initialise the dataset builder .

            Initialises the dataset builder with profile resolution
            and squeeze handling.

            :Parameters:

                ds: `earthkit.data.FieldList`
                    Input field list.

                profile: `str` or `Profile`, default "auto"
                    Profile name or object; ``"auto"`` resolves via
                    `_resolve_profile`.

                backend_kwargs: `dict`, optional
                    Backend configuration keyword arguments.

                lock: `_PicklableLock`, optional
                    The lock shared by all arrays read from *ds*.

                **kwargs
                    Additional backend keyword arguments merged over
                    ``backend_kwargs``.

            """
            merged = dict(backend_kwargs or {})
            merged.update(kwargs)
            user_squeeze = merged.get("squeeze", None)
            merged["squeeze"] = False
            resolved_profile = _resolve_profile(ds, profile)
            super().__init__(ds, resolved_profile, backend_kwargs=merged)
            profile_name = getattr(
                getattr(self, "profile", None), "name", resolved_profile
            )
            if user_squeeze is not None:
                squeeze_singletons = bool(user_squeeze)
            else:
                squeeze_singletons = profile_name != "earthkit"

            self.builder = lambda *a, **kw: NetCDFBackendDataBuilder(
                *a,
                squeeze_singletons=squeeze_singletons,
                lock=lock,
                **kw,
            )

    return NetCDFDatasetBuilder


_LAND_LAYER_KEY = "scaledValueOfFirstFixedSurface"


def _is_grib2_land_layer(field):
    """Whether a field is on a GRIB2 layer below the land surface.

    :Parameters:

        field: `earthkit.data.Field`
            The GRIB field.

    :Returns:

        `bool`
            Whether the field is of GRIB edition 2 and has the
            ``depth_below_land_layer`` level type. `False` if that
            can't be determined.

    """
    try:
        return (
            _field_meta(field, "edition") == 2
            and field.vertical.level_type() == "depth_below_land_layer"
        )
    except Exception:
        return False


def _has_grib2_land_layers(ds):
    """Whether any field is on a GRIB2 layer below the land surface.

    :Parameters:

        ds: `earthkit.data.FieldList`
            The fields.

    :Returns:

        `bool`
            Whether any field is on a GRIB2 land layer (see
            `_is_grib2_land_layer`).

    """
    return any(_is_grib2_land_layer(f) for f in ds)


def _layer_dimension_to_depth(spec):
    """Turn a dimension of GRIB2 land layers into a depth coordinate.

    The dimension was made by `earthkit` from the scaled value of the
    first fixed surface (see `grib_to_netcdf_dataset`). Its
    coordinate is replaced by a depth coordinate, in metres, with the
    layer bounds. It is then named by
    `_name_coordinates_after_standard_names`.

    :Parameters:

        spec: `NetCDFDataset`
            The CF normalised specification, modified in place.

    :Returns:

        `NetCDFDataset`
            The modified *spec*.

    """
    dim = _LAND_LAYER_KEY
    if dim not in spec.dimensions:
        return spec

    layers = {}
    for _, data, _ in (
        v for v in spec.data_vars.values() if dim in v[0]
    ):
        for field in data.tensor.source:
            bounds = _layer_bounds(field)
            top = int(_field_meta(field, dim))
            if bounds is None or layers.setdefault(top, bounds) != bounds:
                raise ValueError(
                    "Can't make a depth coordinate from the land layers "
                    "of the GRIB fields"
                )

    container = spec.coord_vars if dim in spec.coord_vars else spec.aux_vars
    values = [int(v) for v in np.ravel(container[dim][1])]
    bounds = np.array([layers[v] for v in values], dtype=np.float64)
    if np.any(np.diff(bounds[:, 0]) <= 0):
        raise ValueError(
            "The GRIB land layers are not in increasing depth order"
        )

    spec.dimensions.setdefault("bnds", 2)
    bname = _unique_name(
        f"{dim}_bnds",
        set(spec.dimensions) | set(spec.coord_vars) | set(spec.aux_vars),
    )
    container[dim] = (
        (dim,),
        bounds.mean(axis=1),
        {
            "standard_name": "depth",
            "long_name": "soil depth",
            "units": "m",
            "positive": "down",
            "bounds": bname,
        },
    )
    spec.aux_vars[bname] = ((dim, "bnds"), bounds, {})
    return spec


def _layer_bounds(field):
    """Return the bounds of the vertical layer of a GRIB field.

    :Parameters:

        field: `earthkit.data` field

    :Returns:

        `tuple` or `None`
            The ascending ``(lower, upper)`` bounds in the units
            `earthkit` uses (but see below), or `None` if the field
            is not on a layer.

            In GRIB2 the depth of a layer below the land surface is
            calculated from the scaled values of its two fixed
            surfaces, in metres, because the integer ``topLevel`` and
            ``bottomLevel`` keys round sub-metre depths to 0.

    """
    vertical = field.vertical
    layer = vertical.layer()
    if layer is None:
        return None

    if (
        vertical.level_type() == "depth_below_land_layer"
        and _field_meta(field, "edition") == 2
    ):
        depths = []
        for surface in ("First", "Second"):
            value = _field_meta(field, f"scaledValueOf{surface}FixedSurface")
            scale = _field_meta(field, f"scaleFactorOf{surface}FixedSurface")
            if value is None or scale is None:
                break

            depths.append(float(value) * 10.0 ** -float(scale))
        else:
            layer = depths

    return tuple(sorted(float(x) for x in layer))


def _drop_non_cf_scalar_levels(spec):
    """Remove scalar level coordinates that are not CF coordinates.

    `earthkit` makes a scalar ``level`` coordinate for fields on named
    surfaces (e.g. the earth's surface or the tropopause), whose value
    is meaningless and whose standard name is missing or invalid. CF
    encodes such surfaces in the standard name of the data, so the
    coordinates, and their bounds, are removed.

    :Parameters:

        spec: `NetCDFDataset`
            Modified in place.

    :Returns:

        `NetCDFDataset`
            The modified *spec*.

    """
    drop = {
        name
        for name, (dims, _, attrs) in spec.aux_vars.items()
        if dims == ()
        and "level_type" in attrs
        and attrs.get("standard_name") in (None, "surface")
    }
    for name in tuple(drop):
        drop.add(spec.aux_vars[name][2].get("bounds"))

    drop.discard(None)
    for _, _, attrs in spec.data_vars.values():
        if "coordinates" in attrs:
            attrs["coordinates"] = " ".join(
                c for c in attrs["coordinates"].split() if c not in drop
            )

    for name in drop:
        spec.aux_vars.pop(name, None)

    return spec


def _drop_rounded_scalar_depth(spec, vdims, attrs, tensor):
    """Remove `earthkit`'s scalar depth of a GRIB2 land layer.

    The depth is wrong for sub-metre layers, because `earthkit` uses
    the rounded integer ``level`` (see `_layer_bounds`). The correct
    coordinate is then made by `_apply_vertical_fixes`.

    :Parameters:

        spec: `NetCDFDataset`
            Modified in place.

        vdims: `tuple` of `str`
            The dimensions of the data variable.

        attrs: `dict`
            The attributes of the data variable, modified in place.

        tensor:
            The `earthkit` tensor of the data variable.

    :Returns:

        `None`

    """
    try:
        field = tensor.source[0]
        if (
            _field_meta(field, "edition") != 2
            or field.vertical.level_type() != "depth_below_land_layer"
        ):
            return
    except Exception:
        return

    coordinates = attrs.get("coordinates", "").split()
    for cname in list(coordinates):
        entry = spec.aux_vars.get(cname)
        if (
            entry is None
            or entry[0] != ()
            or entry[2].get("standard_name") != "depth"
        ):
            continue

        coordinates.remove(cname)
        # Other variables may share the coordinate
        if not any(
            cname in a.get("coordinates", "").split()
            for n, (_, _, a) in spec.data_vars.items()
            if a is not attrs
        ):
            del spec.aux_vars[cname]
            spec.aux_vars.pop(entry[2].get("bounds"), None)

    if coordinates:
        attrs["coordinates"] = " ".join(coordinates)
    else:
        attrs.pop("coordinates", None)


def _apply_vertical_fixes(spec, ds):
    """Fix up vertical coordinates that `earthkit` leaves wrong or out.

    * A variable with no vertical coordinate whose fields are all at
      one single level or layer of a type with a value, such as 2
      metre temperature or a soil layer, gets a scalar vertical
      coordinate (with bounds for a layer), since it can't have more
      than one level. The attributes come from `earthkit`.

    * GRIB1 soil depths are in centimetres, but `earthkit` labels
      them as metres.

    :Parameters:

        spec: `NetCDFDataset`
            The CF normalised specification, modified in place.

        ds: `earthkit.data.FieldList`
            The source of *spec*.

    :Returns:

        `NetCDFDataset`
            The modified *spec*.

    """
    spec = _drop_non_cf_scalar_levels(spec)
    used = set(spec.dimensions) | set(spec.coord_vars) | set(spec.aux_vars)
    used |= set(spec.data_vars)
    all_coords = {**spec.coord_vars, **spec.aux_vars}
    made = {}
    for vname, (vdims, data, attrs) in spec.data_vars.items():
        tensor = getattr(data, "tensor", None)
        if tensor is None:
            continue

        linked = set(vdims) | set(attrs.get("coordinates", "").split())
        _drop_rounded_scalar_depth(spec, vdims, attrs, tensor)
        linked = set(vdims) | set(attrs.get("coordinates", "").split())
        if linked & _VERTICAL_NAMES or any(
            coord_attrs.get("axis") == "Z"
            for cname, (_, _, coord_attrs) in all_coords.items()
            if cname in linked
        ):
            continue

        try:
            first, last = tensor.source[0], tensor.source[-1]
            vertical = [first.vertical, last.vertical]
            cf = vertical[0].cf()
            layers = [_layer_bounds(f) for f in (first, last)]
            is_layer = layers[0] is not None
            levels = {v.level() for v in vertical}
            is_single = layers[0] == layers[1] and not any(
                v.parametric() for v in vertical
            )
            same_type = len({v.level_type() for v in vertical}) == 1
        except Exception:
            continue

        std_name = cf.get("standard_name")
        if (
            not std_name
            or not is_single
            or not same_type
            or (not is_layer and (len(levels) != 1 or None in levels))
            or "units" not in cf
            or cf["units"] == "1"
        ):
            continue

        if std_name == "height_above_mean_sea_level":
            std_name = "altitude"

        coord_attrs = dict(cf)
        coord_attrs["standard_name"] = std_name
        coord_attrs["axis"] = "Z"
        # The value of a layer is its midpoint
        value = sum(layers[0]) / 2 if is_layer else levels.pop()

        # Variables on the same level or layer share a coordinate
        key = (tuple(sorted(coord_attrs.items())), float(value), layers[0])
        cname = made.get(key)
        if cname is None:
            cname = _unique_name(
                "height" if std_name == "height" else std_name, used
            )
            made[key] = cname
            if is_layer:
                bname = _unique_name(f"{cname}_bnds", used)
                coord_attrs["bounds"] = bname
                spec.dimensions.setdefault("bnds", 2)
                spec.aux_vars[bname] = (
                    ("bnds",),
                    np.array(layers[0], dtype=np.float64),
                    {},
                )

            spec.aux_vars[cname] = ((), np.array(value), coord_attrs)

        attrs["coordinates"] = " ".join(
            [*attrs.get("coordinates", "").split(), cname]
        )

    # earthkit gives depth layers the value of their top, but we use
    # the midpoint
    for container in (spec.coord_vars, spec.aux_vars):
        for cname, (cdims, cvalues, cattrs) in list(container.items()):
            bentry = {**spec.coord_vars, **spec.aux_vars}.get(
                cattrs.get("bounds")
            )
            if cattrs.get("standard_name") != "depth" or bentry is None:
                continue

            bvalues = np.asarray(bentry[1], dtype=np.float64)
            if bvalues.shape == (*np.shape(cvalues), 2):
                container[cname] = (
                    cdims,
                    np.asarray(bvalues.mean(axis=-1)),
                    cattrs,
                )

    # GRIB1 depths below the land surface
    if len(ds) and _field_meta(ds[0], "edition") == 1:
        for container in (spec.coord_vars, spec.aux_vars):
            for cattrs in (a for _, _, a in container.values()):
                if (
                    cattrs.get("standard_name") == "depth"
                    and cattrs.get("units") == "m"
                    and "soil" in str(cattrs.get("long_name", ""))
                ):
                    cattrs["units"] = "cm"

    return spec


def _name_coordinates_after_standard_names(spec):
    """Name coordinates after their standard names, where listed.

    A coordinate whose ``standard_name`` is in
    `_STANDARD_NAMES_AS_VARIABLE_NAMES` (e.g. ``height``) is renamed
    to it, along with its dimension (if it is a dimension
    coordinate), its bounds variable, and all references to them.

    :Parameters:

        spec: `NetCDFDataset`
            The CF normalised specification, modified in place.

    :Returns:

        `NetCDFDataset`
            The modified *spec*.

    """
    used = (
        set(spec.dimensions)
        | set(spec.coord_vars)
        | set(spec.aux_vars)
        | set(spec.data_vars)
    )
    renames = {}
    for container in (spec.coord_vars, spec.aux_vars):
        for name, (dims, _, attrs) in container.items():
            std_name = attrs.get("standard_name")
            if (
                std_name in _STANDARD_NAMES_AS_VARIABLE_NAMES
                and name != std_name
                and std_name not in used
            ):
                used.add(std_name)
                renames[name] = std_name
                if std_name in ("height", "altitude", "depth"):
                    attrs.setdefault("axis", "Z")

                bounds = attrs.get("bounds")
                if bounds in spec.aux_vars:
                    new_bounds = _unique_name(f"{std_name}_bnds", used)
                    renames[bounds] = new_bounds
                    attrs["bounds"] = new_bounds

    if not renames:
        return spec

    def rename_tuple(dims):
        """Return *dims* with the dimension names renamed."""
        return tuple(renames.get(d, d) for d in dims)

    def rebuild(container, fix):
        """Rename the keys of *container* and fix each of its values."""
        items = [(renames.get(k, k), fix(v)) for k, v in container.items()]
        container.clear()
        container.update(items)

    dimensions = [(renames.get(k, k), v) for k, v in spec.dimensions.items()]
    spec.dimensions.clear()
    spec.dimensions.update(dimensions)
    rebuild(spec.coord_vars, lambda v: (rename_tuple(v[0]), v[1], v[2]))
    rebuild(spec.aux_vars, lambda v: (rename_tuple(v[0]), v[1], v[2]))

    def fix_data_var(entry):
        """Rename the dimensions and coordinates of a data variable."""
        dims, data, attrs = entry
        if "coordinates" in attrs:
            attrs["coordinates"] = " ".join(
                renames.get(c, c) for c in attrs["coordinates"].split()
            )

        return rename_tuple(dims), data, attrs

    rebuild(spec.data_vars, fix_data_var)
    return spec


_MAPPING_KEYS = (
    "calendar",
    "decreasing_atmos_pressure",
    "squeeze",
    "unstructured_grid_file",
    "derive_bounds",
)


def _options_section(options, name):
    """Return a copy of an options dictionary.

    :Parameters:

        options: `dict` or `None`
            The options. `None` is treated as an empty dictionary.

        name: `str`
            The name of the options parameter, for error messages.

    :Returns:

        `dict`
            A copy of *options*.

    """
    if options is None:
        return {}

    if not isinstance(options, dict):
        raise TypeError(f"{name} must be a dictionary. Got {options!r}")

    return dict(options)


def _parse_options(mapping, from_source_options, profile_options):
    """Validate and split the options of `grib_to_netcdf_dataset`.

    The inputs are never modified.

    :Parameters:

        mapping: `dict` or `None`
            The mapping options.

        from_source_options: `dict` or `None`
            The `earthkit.data.from_source` options.

        profile_options: `dict`, `str`, Profile or `None`
            The `earthkit.data` profile options.

    :Returns:

        `tuple`
            The mapping options (with defaults), the source type,
            the keywords for the source, the profile, and the
            keywords for the profile.

    """
    mapping = _options_section(mapping, "mapping")
    unknown = sorted(set(mapping).difference(_MAPPING_KEYS), key=str)
    if unknown:
        raise ValueError(
            f"Invalid mapping key(s) {unknown}. Valid keys are "
            f"{_MAPPING_KEYS}"
        )

    mapping = {
        "calendar": CF_CALENDAR,
        "decreasing_atmos_pressure": True,
        "squeeze": True,
        "unstructured_grid_file": None,
        "derive_bounds": True,
        **mapping,
    }

    source = _options_section(from_source_options, "from_source_options")
    source_type = source.pop("name", None)

    # A profile name or object may be given instead of a dictionary
    if profile_options is not None and not isinstance(profile_options, dict):
        profile_options = {"name": profile_options}

    profile = _options_section(profile_options, "profile_options")
    profile_name = profile.pop("name", "auto")
    if "squeeze" in profile:
        raise ValueError(
            "Set 'squeeze' in the mapping options, not in profile_options"
        )

    return mapping, source_type, source, profile_name, profile


def grib_to_netcdf_dataset(
    ds,
    mapping=None,
    from_source_options=None,
    profile_options=None,
):
    """Convert GRIB data into a CF compliant `NetCDFDataset`.

    The GRIB messages are read with `earthkit.data`. Variable data
    are not read until requested: each is a `LazyTensorArray` that
    reads only the fields that a slice needs. The metadata and
    coordinates are then made CF compliant (see the notes).

    :Parameters:

        ds: `str`, os.PathLike, bytes, file-like, FieldList, Source, or sequence of Field
            Input GRIB source. Accepts local paths, ``file://`` URIs,
            ``http(s)://`` or ``ftp://`` URLs, ``fsspec`` URIs or
            ``OpenFile`` objects, raw bytes, open binary streams, an
            existing `earthkit.data.FieldList`/``Source``, or a
            sequence of ``Field`` objects.

        mapping: `dict`, optional
            Options for the mapping to CF. Valid keys are:

            * ``'calendar'``: `str`, default ``'proleptic_gregorian'``.
              CF calendar name used when encoding datetime
              coordinates into numeric ``"<unit> since YYYY-01-01"``
              values. Non-default calendars use ``cftime`` for
              conversion.

            * ``'decreasing_atmos_pressure'``: `bool`, default True.
              If True, 1-d atmospheric pressure coordinates that are
              strictly increasing (e.g. ``300 -> 1000`` hPa) are
              reversed to decreasing order (surface-to-top, ``1000 ->
              300`` hPa), and all variables sharing that dimension are
              flipped lazily along the corresponding axis.

            * ``'squeeze'``: `bool` or `None`, default True. Whether
              to drop size 1, non-horizontal dimensions (such as
              ``forecast_reference_time``, ``step``, ``level``, or
              ``member``) and demote their coordinates to scalar
              entries in ``aux_vars``. Horizontal grid dimensions
              (e.g. ``latitude``, ``longitude``, ``x``, ``y``,
              ``values``) are never squeezed, even when of size 1. If
              `None`, resolves to False for the ``"earthkit"`` profile
              and True otherwise (e.g. for ``"grib"`` and
              ``"mars"``). Singleton ``level_type`` / ``levtype``
              dimensions are always squeezed and folded onto the
              vertical coordinate as a ``level_type`` attribute.

            * ``'derive_bounds'``: `bool`, default `True`. If `True`
              then cell bounds are derived for equally spaced 1-d
              horizontal coordinates (including projection and
              rotated-pole coordinates), as the mid-points between
              neighbouring points. GRIB defines grid points, not
              cells, so these bounds are an assumption. If `False`
              then no such bounds are created. Time and vertical
              bounds are described by the GRIB metadata, and are not
              affected.

            * ``'unstructured_grid_file'``: `str`, path-like or
              `None`, default `None`. For data on an unstructured ICON
              grid, the ICON horizontal grid file (netCDF) that has
              the same ``uuidOfHGrid`` as the GRIB. The GRIB only
              gives the cell centres, so the file is needed to create
              the UGRID mesh topology (node coordinates and face to node
              connectivity), which defines the cells. If it is not
              given then a warning is issued, and only the cell centre
              latitudes and longitudes are created. It is ignored for
              other grids.

            Setting to `None` (the default) is equivalent to
            providing an empty dictionary.

        from_source_options: `dict`, optional
            Options for `earthkit.data.from_source`. The special key
            ``'name'`` is its first positional argument, the source
            type (such as ``'file'`` or ``'stream'``), which bypasses
            automatic input type detection. All other keys are passed
            as keyword arguments. Setting to `None` (the default) is
            equivalent to providing an empty dictionary.

        profile_options: `dict`, `str` or Profile, optional
            Options for the `earthkit.data` profile. The special key
            ``'name'`` is the profile name or object (e.g.
            ``'auto'``, ``'grib'``, ``'mars'``, or ``'earthkit'``)
            that decides which GRIB keys become dimensions. When
            ``'auto'`` (the default), selects ``'mars'`` if MARS keys
            (``mars.class`` or ``levtype``) can be read from the
            first field, which is almost always the case, even for
            files not made with MARS, and ``'grib'`` otherwise. All
            other keys are passed as keyword arguments to the
            profile (for example ``lazy_load=False``,
            ``extra_dims=...``, ``allow_holes=True``,
            ``rename_dims=...``, or ``add_earthkit_attrs=True``,
            which defaults to False here). ``'squeeze'`` can't be
            set here, but in *mapping*. A profile name or object may
            be given instead of a dictionary. Setting to `None` (the
            default) is equivalent to providing an empty dictionary.

    :Returns:

        `NetCDFDataset`
            A description of the dataset as netCDF dimensions,
            coordinate, auxiliary and data variables, and global
            attributes. The data variables are lazy. It is a context
            manager that releases the data when it is closed.

    :Notes:

    The CF normalization pass performs the following transformations:

    * Encodes ``datetime64`` / ``datetime`` values as CF numeric time
      offsets (auto-selecting ``days``, ``hours``, or ``seconds``) and
      ``timedelta`` values as integer ``hours`` or ``seconds``. A
      ``time`` auxiliary coordinate for the validity time (forecast
      reference time plus step) is added when there is not already
      one.

    * Populates CF ``axis`` (``X``, ``Y``, ``Z``, ``T``) and vertical
      ``positive`` (``"down"`` for pressure/depth, ``"up"`` for
      height) attributes, and folds ``typeOfLevel`` / ``levtype`` onto
      vertical coordinates as ``level_type``.

    * Generates CF ``*_bnds`` boundary variables and ``bounds`` links
      for monotonic 1-d spatial axes, for the GRIB
      ``startStep``/``endStep`` intervals of each variable, and for
      layers (``topLevel``/``bottomLevel``, or the GRIB2 bounding
      surfaces). The value of a layer coordinate is the midpoint of
      its bounds. A single level or layer gets a scalar coordinate.
      A layer with a missing bound (e.g. the deepest GRIB1 ECMWF soil
      layer) gets no coordinate, since a CF coordinate variable can
      not contain missing values.

    * Makes the vertical coordinates CF compliant: GRIB2 soil layers
      get a ``depth`` coordinate in metres, GRIB1 soil depths are
      labelled in centimetres, and scalar ``level`` coordinates for
      named surfaces (the earth's surface, the tropopause, etc.) are
      dropped, since CF encodes those in the standard name.
      Coordinates whose standard name is listed in
      `_STANDARD_NAMES_AS_VARIABLE_NAMES` (such as ``height``) are
      named after it. Increasing pressure coordinates are reversed
      (see *decreasing_atmos_pressure*).

    * Infers ``cell_methods`` from GRIB ``stepType``,
      ``typeOfStatisticalProcessing``, and ``derivedForecast``
      metadata, and links applicable auxiliary coordinates via each
      variable's ``coordinates`` attribute.

    * Adds CF grid mappings for rotated latitude-longitude (regular
      and reduced Gaussian), projected (Lambert, Lambert azimuthal
      equal area, polar stereographic and Mercator) and HEALPix grids,
      in place of the computed latitude and longitude
      coordinates. Reduced Gaussian grids have a single horizontal
      ``values`` dimension, with latitude and longitude as auxiliary
      coordinates. Data on unstructured ICON grids also get a UGRID mesh
      topology, if the ICON grid file is provided (see *mapping*).

    * Sets a ``_FillValue``, and returns missing points as that value
      instead of NaN.

    :Examples:

    >>> with grib_to_netcdf_dataset(
    ...     "tuv_pl.grib", mapping={"squeeze": True}
    ... ) as spec:
    ...     spec.dimensions
    ...     t_dims, t_lazy, t_attrs = spec.data_vars["t"]
    ...     first_slice = t_lazy[0, 0]

    """
    (
        mapping,
        source_type,
        source_kwargs,
        profile,
        profile_kwargs,
    ) = _parse_options(mapping, from_source_options, profile_options)
    calendar = mapping["calendar"]
    decreasing_atmos_pressure = mapping["decreasing_atmos_pressure"]

    ds = _as_fieldlist(
        ds, source_type=source_type, source_kwargs=source_kwargs
    )

    profile_kwargs.setdefault("add_earthkit_attrs", False)
    profile_kwargs["squeeze"] = mapping["squeeze"]

    lock = _get_source_lock(ds)
    with lock:
        builder_cls = _get_dataset_builder_cls()
        try:
            builder = builder_cls(
                ds, profile=profile, backend_kwargs=profile_kwargs, lock=lock
            )
            result = builder.build()
        except _DroppedFieldsError:
            extra_dims = profile_kwargs.get("extra_dims") or []
            if isinstance(extra_dims, str):
                extra_dims = [extra_dims]

            key = f"metadata.{_LAND_LAYER_KEY}"
            if key in extra_dims or not _has_grib2_land_layers(ds):
                raise

            # GRIB2 land layers can't be told apart by the rounded
            # level, but can by their scaled surface values
            profile_kwargs["extra_dims"] = [*extra_dims, key]
            builder = builder_cls(
                ds, profile=profile, backend_kwargs=profile_kwargs, lock=lock
            )
            result = builder.build()
        except ValueError as error:
            if "metadata.typeOfLevel" not in str(error):
                raise

            raise ValueError(
                f"{error}\n\nThe file mixes level types (e.g. surface "
                f"and soil layers), which profile={profile!r} can't "
                "combine. Try earthkit_options={'profile_options': "
                "{'name': 'auto'}}, or read the level types "
                "separately."
            ) from error

        del builder

    spec = _apply_cf_metadata(
        *result,
        calendar=calendar,
        decreasing_atmos_pressure=decreasing_atmos_pressure,
        horizontal_bounds=(
            mapping["derive_bounds"]
            and _grid_type(ds[0]) in _MIDPOINT_BOUNDS_GRID_TYPES
        ),
    )
    spec = _layer_dimension_to_depth(spec)
    spec = _apply_vertical_fixes(spec, ds)
    spec = _name_coordinates_after_standard_names(spec)
    return _apply_grid_mapping(
        spec,
        ds,
        unstructured_grid_file=mapping["unstructured_grid_file"],
        derive_bounds=mapping["derive_bounds"],
    )
