"""Tests of `LazyTensorArray`, the lazy data arrays of GRIB variables."""

import datetime
import math
import pickle
from concurrent.futures import ThreadPoolExecutor

import earthkit.data as ekd
import numpy as np
import pytest

from xnetcdf.utils.gribfive.grib_to_netcdf import (
    LazyTensorArray,
    _field_meta,
    _PicklableLock,
    grib_to_netcdf_dataset,
)

_SPATIAL_DIMS = {"latitude", "longitude", "x", "y", "values"}
_UNIT_SECONDS = {"days": 86400, "hours": 3600, "seconds": 1}


def _field_index_for_dim(field, dim, coord_vals, coord_attrs):
    """Find the index in *coord_vals* corresponding to *field* along *dim*."""
    if dim in ("time", "valid_time"):
        unit_str, _, epoch_str = coord_attrs["units"].partition(" since ")
        origin = np.datetime64(epoch_str.strip(), "s")
        scale = _UNIT_SECONDS[unit_str.strip().lower()]
        coord_dt = origin + np.round(coord_vals * scale).astype(
            "timedelta64[s]"
        )

        dt_key = "valid_time" if dim == "valid_time" else "base_time"
        dt = field.datetime()[dt_key]
        if dt.tzinfo is not None:
            dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)

        matches = np.where(coord_dt == np.datetime64(dt, "s"))[0]
    elif dim == "step":
        step_val = _field_meta(field, "endStep")
        if step_val is None:
            step_val = _field_meta(field, "step")

        scale = 3600.0 if coord_attrs.get("units") == "seconds" else 1.0
        matches = np.where(np.isclose(coord_vals, float(step_val) * scale))[0]
    else:
        val = _field_meta(field, dim)
        if val is None and dim in (
            "level",
            "isobaricInhPa",
            "isobaricInPa",
            "levelist",
        ):
            val = _field_meta(field, "level")

        matches = np.where(np.isclose(coord_vals, float(val)))[0]

    assert len(matches) == 1, (
        f"Expected unique match for {dim} on field {field}, got {matches}"
    )
    return int(matches[0])


def _first_lazy(data_dir):
    """Return a dataset, its first lazy array, and that array's values."""
    ds = ekd.from_source("file", str(data_dir / "tuv_pl.grib")).to_fieldlist()
    spec = grib_to_netcdf_dataset(ds)
    arr = next(
        v[1]
        for v in spec.data_vars.values()
        if isinstance(v[1], LazyTensorArray)
    )
    return spec, arr, np.asarray(arr)


@pytest.mark.parametrize("decreasing_atmos_pressure", [True, False])
def test_lazy_tensor_array_t_matches_individual_fields(
    data_dir, decreasing_atmos_pressure
):
    """Verify LazyTensorArray.__getitem__ matches the individual 't' Fields."""
    dataset = data_dir / "tuv_pl.grib"
    ds = ekd.from_source("file", str(dataset)).to_fieldlist()
    t_fields = [
        f
        for f in ds
        if any(
            str(_field_meta(f, k) or "").lower() == "t"
            for k in ("param", "shortName", "cfVarName")
        )
    ]
    assert len(t_fields) == 6

    with grib_to_netcdf_dataset(
        ds,
        mapping={"decreasing_atmos_pressure": decreasing_atmos_pressure},
    ) as spec:
        t_dims, t_lazy, _ = spec.data_vars["t"]
        assert isinstance(t_lazy, LazyTensorArray)

        non_spatial_dims = [
            d
            for d in t_dims
            if d not in _SPATIAL_DIMS
            and spec.coord_vars.get(d, ((), None, {}))[2].get("axis")
            not in ("X", "Y")
        ]
        assert math.prod(t_lazy.shape[: len(non_spatial_dims)]) == len(
            t_fields
        )

        expected_full = np.empty(t_lazy.shape, dtype=t_lazy.dtype)
        seen_indices = set()

        for fld in t_fields:
            idx = tuple(
                _field_index_for_dim(
                    fld,
                    dim,
                    spec.coord_vars[dim][1],
                    spec.coord_vars[dim][2],
                )
                for dim in non_spatial_dims
            )
            seen_indices.add(idx)

            expected_field = fld.to_numpy()
            expected_full[idx] = expected_field

            # Single-field integer indexing via
            # LazyTensorArray.__getitem__
            actual_field = t_lazy[idx]
            assert actual_field.shape == expected_field.shape
            np.testing.assert_allclose(actual_field, expected_field)

            # Sub-slice indexing combining integer outer indices and
            # spatial slices
            if expected_field.ndim == 2:
                sub_key = (*idx, slice(1, 4), slice(2, 6))
                np.testing.assert_allclose(
                    t_lazy[sub_key], expected_field[1:4, 2:6]
                )
            elif expected_field.ndim == 1:
                sub_key = (*idx, slice(1, 5))
                np.testing.assert_allclose(
                    t_lazy[sub_key], expected_field[1:5]
                )

        assert len(seen_indices) == len(t_fields)

        # Full-array, __array__, and negative-step reversed slicing
        np.testing.assert_allclose(t_lazy[:], expected_full)
        np.testing.assert_allclose(np.asarray(t_lazy), expected_full)
        np.testing.assert_allclose(t_lazy[::-1], expected_full[::-1])
        np.testing.assert_allclose(t_lazy[..., ::-1], expected_full[..., ::-1])


def test_lazy_tensor_array_shared_file_lock_and_threads(data_dir):
    """Arrays from one source share a lock; threaded reads are correct."""
    ds = ekd.from_source("file", str(data_dir / "tuv_pl.grib")).to_fieldlist()
    with grib_to_netcdf_dataset(ds) as spec:
        arrays = {
            k: v[1]
            for k, v in spec.data_vars.items()
            if isinstance(v[1], LazyTensorArray)
        }
        assert len(arrays) > 1
        assert len({id(a.lock) for a in arrays.values()}) == 1

        # A second dataset from the same source reuses the same lock
        with grib_to_netcdf_dataset(ds) as spec2:
            other = next(
                v[1]
                for v in spec2.data_vars.values()
                if isinstance(v[1], LazyTensorArray)
            )
            assert other.lock is next(iter(arrays.values())).lock

        expected = {k: np.asarray(a) for k, a in arrays.items()}
        jobs = [
            (k, i) for k, a in arrays.items() for i in range(a.shape[0])
        ] * 8
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda j: arrays[j[0]][j[1]], jobs))

        for (k, i), r in zip(jobs, results):
            np.testing.assert_allclose(r, expected[k][i])


def test_lazy_tensor_array_lock_pickles():
    """Copies of a lock exclude each other, so are one lock."""
    lock = _PicklableLock()
    copy = pickle.loads(pickle.dumps(lock))
    with copy:
        # Another thread can't take the original while the copy is held
        with ThreadPoolExecutor(1) as pool:
            assert not pool.submit(lock.acquire, blocking=False).result()


def test_lazy_tensor_array_pickles(data_dir):
    """A whole LazyTensorArray survives pickling and reads the same."""
    spec, arr, full = _first_lazy(data_dir)
    with spec:
        copy = pickle.loads(pickle.dumps(arr))
        assert copy.shape == arr.shape
        assert copy.dtype == arr.dtype
        np.testing.assert_allclose(np.asarray(copy), full)
        np.testing.assert_allclose(copy[0], full[0])


@pytest.fixture(scope="module")
def process_pool():
    """One process pool for all computes, since dask would otherwise
    start a new one for each compute call (about a second each).
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(
        2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        yield pool


@pytest.mark.parametrize("scheduler", ["threads", "synchronous", "processes"])
def test_lazy_tensor_array_as_dask_array(data_dir, scheduler, request):
    """A dask array made from a LazyTensorArray computes correctly."""
    da = pytest.importorskip("dask.array")

    kwargs = {"scheduler": scheduler}
    if scheduler == "processes":
        kwargs["pool"] = request.getfixturevalue("process_pool")

    ds = ekd.from_source("file", str(data_dir / "example.grib"))
    with grib_to_netcdf_dataset(ds.to_fieldlist()) as spec:
        for _, arr, _ in spec.data_vars.values():
            full = np.asarray(arr)
            # Natural chunks, chunks that split fields, and one chunk
            for chunks in (
                arr.chunks,
                (1,) * (arr.ndim - 1) + (2,),
                arr.shape,
            ):
                d = da.from_array(arr, chunks=chunks)
                result = d.compute(**kwargs)
                np.testing.assert_array_equal(result, full)

            d = da.from_array(arr, chunks=(1,) * arr.ndim)
            np.testing.assert_array_equal(
                d[::-1].compute(**kwargs), full[::-1]
            )


def test_lazy_tensor_array_indexing_edge_cases(data_dir):
    """Unusual keys give the same answer as numpy, or an IndexError."""
    spec, a, full = _first_lazy(data_dir)
    with spec:
        n0 = a.shape[0]

        # Ellipsis alongside an array index
        np.testing.assert_allclose(a[[0, -1], ...], full[[0, -1], ...])
        np.testing.assert_allclose(
            a[np.array([0, -1]), ..., 1], full[[0, -1], ..., 1]
        )

        # Negative integer arrays
        np.testing.assert_allclose(a[np.array([-1, 0])], full[[-1, 0]])

        # Boolean mask
        mask = np.zeros(n0, dtype=bool)
        mask[[0, n0 - 1]] = True
        np.testing.assert_allclose(a[mask], full[mask])

        # Numpy integer scalar
        np.testing.assert_allclose(a[np.int64(-1)], full[-1])

        # Errors
        for bad in (n0, -n0 - 1):
            with pytest.raises(IndexError):
                a[bad]

        with pytest.raises(IndexError):
            a[[n0]]

        with pytest.raises(IndexError):
            a[np.zeros(n0 + 1, dtype=bool)]

        with pytest.raises(IndexError):
            a[None]

        with pytest.raises(IndexError):
            a[..., ...]

        with pytest.raises(IndexError):
            a[(0,) * (a.ndim + 1)]

        with pytest.raises(IndexError):
            a[1.5]


def test_lazy_tensor_array_indexing_flipped_axis(data_dir):
    """Indexing a pressure axis that was reversed gives the right values."""
    ds = ekd.from_source("file", str(data_dir / "tuv_pl.grib")).to_fieldlist()
    with grib_to_netcdf_dataset(
        ds, mapping={"decreasing_atmos_pressure": True}
    ) as spec:
        flipped = [
            a
            for _, a, _ in spec.data_vars.values()
            if isinstance(a, LazyTensorArray) and a.flip_axes
        ]
        # The data are on increasing pressure, so they are flipped
        assert flipped

        for a in flipped:
            full = np.asarray(a)
            # flip_axes are raw axes, so allow for squeezed axes
            raw = a.flip_axes[0]
            ax = raw - sum(i < raw for i in a.squeeze_axes)
            n = a.shape[ax]
            sel = [slice(None)] * a.ndim
            sel[ax] = np.array([-1, 0])
            np.testing.assert_allclose(a[tuple(sel)], full[tuple(sel)])
            sel[ax] = -1
            np.testing.assert_allclose(a[tuple(sel)], full[tuple(sel)])
            sel[ax] = n
            with pytest.raises(IndexError):
                a[tuple(sel)]


@pytest.mark.parametrize("squeeze", [True, False])
@pytest.mark.parametrize("decreasing_atmos_pressure", [True, False])
def test_lazy_tensor_array_chunks_are_message_aligned(
    data_dir, squeeze, decreasing_atmos_pressure
):
    """Each chunk is exactly one whole GRIB field."""
    ds = ekd.from_source("file", str(data_dir / "tuv_pl.grib")).to_fieldlist()
    field_shape = tuple(ds[0].shape)
    with grib_to_netcdf_dataset(
        ds,
        mapping={
            "squeeze": squeeze,
            "decreasing_atmos_pressure": decreasing_atmos_pressure,
        },
    ) as spec:
        for _, a, _ in spec.data_vars.values():
            assert len(a.chunks) == a.ndim
            assert a.chunks[-2:] == field_shape
            assert all(c == 1 for c in a.chunks[:-2])

            # Size 1 dimensions are kept only when not squeezed
            assert (a.ndim == 3) is squeeze
