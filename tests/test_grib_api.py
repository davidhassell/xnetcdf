"""Tests of the public GRIB API: `gribfive.File` and `xnetcdf.Dataset`."""

import io
import pathlib

import earthkit.data as ekd
import numpy as np
import pytest

import xnetcdf
from xnetcdf.utils.gribfive import File
from xnetcdf.utils.gribfive.grib_to_netcdf import _parse_options


@pytest.fixture
def tuv(data_dir):
    return str(data_dir / "tuv_pl.grib")


def _reference(path):
    with File(path) as f:
        return {n: np.asarray(f[n][...]) for n in ("t", "u", "v")}


def test_file_mapping_interface(tuv):
    """`File` is a read-only mapping of netCDF-like objects."""
    with File(tuv) as f:
        assert {"t", "u", "v", "level", "latitude", "longitude"} <= set(f)
        assert len(f) == len(list(f))
        assert f.attrs["Conventions"].startswith("CF-")
        assert f.attrs["institution"] == "ECMWF"

        t = f["t"]
        assert t.shape == (6, 7, 12)
        assert t.dimensions == ("level", "latitude", "longitude")
        assert t.attrs["standard_name"] == "air_temperature"
        assert t.dtype == np.dtype("float32") or t.dtype.kind == "f"

        level = f["level"]
        assert level.attrs["standard_name"] == "air_pressure"
        np.testing.assert_array_equal(
            level[...], [1000, 850, 700, 500, 400, 300]
        )

        with pytest.raises(KeyError):
            f["no_such_variable"]

        # Variables can be indexed without reading everything
        np.testing.assert_array_equal(t[1, 2:4, ::3], t[...][1, 2:4, ::3])

    # Reading is still possible after closing
    assert t[...].shape == (6, 7, 12)


def test_variable_array_dtype(tuv):
    """`np.asarray` on a variable honours the requested dtype."""
    with File(tuv) as f:
        for name in ("t", "level"):
            v = f[name]
            expected = v[...]
            assert np.asarray(v).dtype == expected.dtype
            np.testing.assert_array_equal(np.asarray(v), expected)

            out = np.asarray(v, dtype="float64")
            assert out.dtype == np.dtype("float64")
            np.testing.assert_array_equal(out, expected.astype("float64"))

            # The copy keyword is accepted (and ignored)
            out = np.asarray(v, dtype="float32", copy=True)
            assert out.dtype == np.dtype("float32")


def test_file_rejects_bad_arguments(tuv):
    """Writing and unknown keywords are errors."""
    with pytest.raises(ValueError):
        File(tuv, mode="w")

    with pytest.raises(TypeError):
        File(tuv, calendar="365_day")


def test_file_options_take_effect(tuv):
    """The sectioned options change the file that is made."""
    with File(tuv, mapping={"decreasing_atmos_pressure": False}) as f:
        np.testing.assert_array_equal(
            f["level"][...], [300, 400, 500, 700, 850, 1000]
        )

    with File(tuv, mapping={"squeeze": False}) as f:
        assert f["t"].shape == (1, 1, 1, 6, 7, 12)
        assert f["t"].dimensions[:3] == (
            "member",
            "forecast_reference_time",
            "step",
        )

    with File(tuv, mapping={"calendar": "365_day"}) as f:
        assert f["time"].attrs["calendar"] == "365_day"


def test_file_data_matches_earthkit(tuv):
    """Data are the earthkit field values at each level."""
    fields = ekd.from_source("file", tuv).to_fieldlist()
    with File(tuv) as f:
        levels = f["level"][...]
        for name, short in (("t", "t"), ("u", "u"), ("v", "v")):
            for field in fields.sel(shortName=short):
                (i,) = np.flatnonzero(levels == field.metadata("level"))
                np.testing.assert_array_equal(
                    f[name][i], field.to_numpy().astype(f[name].dtype)
                )


def _inputs(tuv):
    data = pathlib.Path(tuv).read_bytes()
    fields = ekd.from_source("file", tuv).to_fieldlist()
    import fsspec

    return {
        "path": tuv,
        "pathlib": pathlib.Path(tuv),
        "bytes": data,
        "bytearray": bytearray(data),
        "bytesio": io.BytesIO(data),
        "openfile": open(tuv, "rb"),
        "fsspec_openfile": fsspec.open(tuv, "rb"),
        "fsspec_uri": f"local://{tuv}",
        "fieldlist": fields,
        "source": ekd.from_source("file", tuv),
    }


@pytest.mark.parametrize(
    "kind",
    [
        "path",
        "pathlib",
        "bytes",
        "bytearray",
        "bytesio",
        "openfile",
        "fsspec_openfile",
        "fsspec_uri",
        "fieldlist",
        "source",
    ],
)
def test_file_input_types(tuv, kind):
    """All documented input types give identical data."""
    reference = _reference(tuv)
    obj = _inputs(tuv)[kind]
    try:
        with File(obj) as f:
            for name, expected in reference.items():
                np.testing.assert_array_equal(f[name][...], expected)
    finally:
        if hasattr(obj, "close"):
            obj.close()


@pytest.mark.parametrize("data", [b"", b"not a grib file"])
def test_file_without_grib_messages(data):
    """Input with no GRIB messages gives a clear error."""
    with pytest.raises(ValueError, match="No GRIB messages"):
        File(data)


def test_file_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        File(str(tmp_path / "missing.grib"))


def test_file_bad_source_name(tuv):
    with pytest.raises(NameError):
        File(tuv, from_source_options={"name": "no_such_source"})


def test_parse_options():
    """Sectioned options are validated strictly and not modified."""
    mapping = {"calendar": "365_day", "squeeze": False}
    source = {"name": "file", "x": 1}
    profile = {"name": "grib", "extra_dims": ["step"]}
    assert _parse_options(mapping, source, profile) == (
        {
            "calendar": "365_day",
            "decreasing_atmos_pressure": True,
            "squeeze": False,
            "unstructured_grid_file": None,
            "derive_bounds": True,
        },
        "file",
        {"x": 1},
        "grib",
        {"extra_dims": ["step"]},
    )
    assert source == {"name": "file", "x": 1}
    assert profile["name"] == "grib"

    assert _parse_options(None, None, "mars")[3] == "mars"
    assert _parse_options(None, None, None)[3] == "auto"

    for args in (
        ({"calender": "365_day"}, None, None),
        (None, None, {"squeeze": False}),
        ("365_day", None, None),
    ):
        with pytest.raises((ValueError, TypeError)):
            _parse_options(*args)


def test_dataset_autodetects_grib(tuv):
    """A GRIB path needs no backend to be given."""
    reference = _reference(tuv)
    for path in (tuv, pathlib.Path(tuv)):
        with xnetcdf.Dataset(path) as ds:
            assert ds.backend_library is ekd
            assert ds.dimensions["level"].size == 6
            assert ds.attrs["institution"] == "ECMWF"
            t = ds["t"]
            assert t.shape == (6, 7, 12)
            assert t.dimensions == ("level", "latitude", "longitude")
            assert t.attrs["standard_name"] == "air_temperature"
            np.testing.assert_array_equal(t[...], reference["t"])
            np.testing.assert_array_equal(t[2, 1:3], reference["t"][2, 1:3])
            assert set(ds.variables) >= {"t", "u", "v", "level"}


def test_dataset_earthkit_options(tuv):
    """`earthkit_options` reach the converter unchanged."""
    options = {
        "mapping": {"decreasing_atmos_pressure": False, "squeeze": False},
        "profile_options": {"name": "grib"},
    }
    with xnetcdf.Dataset(tuv, earthkit_options=options) as ds:
        np.testing.assert_array_equal(
            ds["level"][...], [300, 400, 500, 700, 850, 1000]
        )
        assert ds["t"].shape == (1, 1, 1, 6, 7, 12)


def test_dataset_bad_file(tmp_path):
    from xnetcdf.utils.utils_general import NetCDFError

    path = tmp_path / "junk.grib"
    path.write_bytes(b"junk" * 100)
    with pytest.raises(NetCDFError):
        xnetcdf.Dataset(str(path), backend="earthkit")


def test_earthkit_backend_library(tuv):
    """The backend library is `earthkit.data`."""
    with xnetcdf.Dataset(tuv, backend="earthkit") as ds:
        assert ds.backend_library is ekd

    fieldlist = ekd.from_source("file", tuv).to_fieldlist()
    with xnetcdf.Dataset(fieldlist, backend="earthkit") as ds:
        assert ds.backend_library is ekd

    # A subclass from another library
    class MyFieldList(type(fieldlist)):
        pass

    fieldlist.__class__ = MyFieldList
    with xnetcdf.Dataset(fieldlist, backend="earthkit") as ds:
        assert ds.backend_library is not ekd
        assert (
            ds.backend_library.__name__ == MyFieldList.__module__.split(".")[0]
        )
