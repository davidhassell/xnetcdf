"""Tests of the CF metadata (non-horizontal coordinates, bounds,
attributes) created from GRIB data.
"""

import math

import earthkit.data as ekd
import numpy as np
import pytest

from xnetcdf.utils.gribfive.grib_to_netcdf import (
    LazyTensorArray,
    grib_to_netcdf_dataset,
)


def test_ensemble_example_matches_fields(data_dir):
    """Every message of the ensemble example appears once in the data."""
    ds = ekd.from_source("file", str(data_dir / "example.grib")).to_fieldlist()
    with grib_to_netcdf_dataset(ds) as spec:
        total = 0
        for dims, lazy, _ in spec.data_vars.values():
            assert isinstance(lazy, LazyTensorArray)
            assert dims[0] == "member"
            full = np.asarray(lazy)
            assert not np.isnan(full).any()
            total += math.prod(lazy.shape[:-2])

        assert total == len(ds)

        # The member coordinate is the GRIB ensemble numbers
        numbers = sorted({int(f.metadata("number")) for f in ds})
        np.testing.assert_array_equal(
            spec.coord_vars["member"][1], numbers
        )


def test_variable_and_global_attributes(data_dir):
    """Variables and the dataset describe themselves with CF metadata."""
    with grib_to_netcdf_dataset(str(data_dir / "tuv_pl.grib")) as spec:
        attrs = spec.data_vars["t"][2]
        assert attrs["standard_name"] == "air_temperature"
        assert attrs["units"] == "kelvin"
        assert attrs["long_name"] == "Temperature"
        assert spec.data_vars["u"][2]["standard_name"] == "eastward_wind"
        assert spec.global_attrs["Conventions"].startswith("CF-")
        assert spec.global_attrs["institution"] == "ECMWF"

        level = spec.coord_vars["level"][2]
        assert level["standard_name"] == "air_pressure"
        assert level["units"] == "hPa"
        assert level["positive"] == "down"
        assert level["axis"] == "Z"


@pytest.mark.parametrize(
    "calendar", ["proleptic_gregorian", "365_day"]
)
def test_calendar_changes_time_values(data_dir, write_grib, calendar):
    """The calendar option sets the calendar used to encode times."""
    import cftime

    # 1 March of a leap year differs between the two calendars
    path = write_grib(
        data_dir / "tuv_pl.grib",
        "leap.grib",
        [[("dataDate", 20200301), ("dataTime", 0), ("stepRange", "6")]],
    )
    with grib_to_netcdf_dataset(
        str(path), mapping={"calendar": calendar}
    ) as spec:
        for name, hour in (("forecast_reference_time", 0), ("time", 6)):
            _, value, attrs = spec.aux_vars[name]
            assert attrs["calendar"] == calendar
            date = cftime.num2date(
                float(np.ravel(value)[0]),
                attrs["units"],
                calendar=calendar,
            )
            assert (date.year, date.month, date.day) == (2020, 3, 1)
            assert date.hour == hour


def test_calendar_changes_numeric_time_values(data_dir, write_grib):
    """Each calendar gives different numbers for the same date."""
    path = write_grib(
        data_dir / "tuv_pl.grib",
        "leap.grib",
        [[("dataDate", 20200301), ("dataTime", 0), ("stepRange", "6")]],
    )
    values = {}
    for calendar in ("proleptic_gregorian", "365_day"):
        with grib_to_netcdf_dataset(
            str(path), mapping={"calendar": calendar}
        ) as spec:
            values[calendar] = {
                n: float(np.ravel(spec.aux_vars[n][1])[0])
                for n in ("forecast_reference_time", "time")
            }

    # 2020 has a 29 February in one calendar, but not the other
    for name in ("forecast_reference_time", "time"):
        assert (
            values["proleptic_gregorian"][name] - values["365_day"][name]
            == 1
        )


def test_grib_cell_methods_use_existing_time_axis():
    """cell_methods never names the forecast reference time."""
    from xnetcdf.utils.gribfive.grib_cf_metadata import _format_cell_methods

    hints = ("sum", None)
    assert _format_cell_methods(("forecast_reference_time",), hints) is None
    assert _format_cell_methods(("y", "x"), hints, ["step"]) == "step: sum"
    assert _format_cell_methods(("time", "x"), hints, ["step"]) == "time: sum"


def test_surface_level_type_is_a_variable_attribute(data_dir):
    """Without a vertical coordinate, level_type goes on the variables."""
    ds = ekd.from_source(
        "file", str(data_dir / "rotated_wind_20x20.grib")
    ).to_fieldlist()
    with grib_to_netcdf_dataset(ds) as spec:
        assert "level_type" not in spec.aux_vars
        assert "levtype" not in spec.global_attrs
        assert "level_type" not in spec.global_attrs
        for _, _, attrs in spec.data_vars.values():
            assert attrs["level_type"] == "sfc"

    # With a vertical coordinate it stays on that coordinate
    ds = ekd.from_source("file", str(data_dir / "tuv_pl.grib")).to_fieldlist()
    with grib_to_netcdf_dataset(ds) as spec:
        assert "level_type" in spec.coord_vars["level"][2]
        for _, _, attrs in spec.data_vars.values():
            assert "level_type" not in attrs


def test_grib_step_bounds_with_zero_length_step(data_dir, write_grib):
    """Accumulations starting at step 0 still get step bounds."""
    path = write_grib(
        data_dir / "polar_stereographic_12x10.grib1",
        "accum.grib",
        [
            [("stepType", "accum"), ("startStep", 0), ("endStep", e)]
            for e in (0, 6, 12)
        ],
    )
    with grib_to_netcdf_dataset(str(path)) as spec:
        assert spec.coord_vars["step"][2]["bounds"] == "step_bnds"
        np.testing.assert_array_equal(
            spec.aux_vars["step_bnds"][1], [[0, 0], [0, 6], [0, 12]]
        )


def test_grib_valid_time_coordinate(data_dir, write_grib):
    """`time` is reference time plus step, with matching bounds."""
    path = write_grib(
        data_dir / "polar_stereographic_12x10.grib1",
        "accum.grib",
        [
            [("stepType", "accum"), ("startStep", 0), ("endStep", e)]
            for e in (6, 12)
        ],
    )
    with grib_to_netcdf_dataset(str(path)) as spec:
        dims, arr, attrs = spec.aux_vars["time"]
        frt = spec.aux_vars["forecast_reference_time"][1]
        assert dims == ("step",)
        np.testing.assert_allclose(arr, frt + np.array([6, 12]))
        assert attrs["standard_name"] == "time"
        assert attrs["bounds"] == "time_bnds"
        np.testing.assert_allclose(
            spec.aux_vars["time_bnds"][1],
            np.column_stack([arr - [6, 12], arr]),
        )
        (vname,) = spec.data_vars
        assert spec.data_vars[vname][2]["cell_methods"] == "time: sum"


def test_grib_variables_with_different_step_intervals(data_dir, write_grib):
    """Instantaneous and accumulated variables get separate bounds."""
    path = write_grib(
        data_dir / "polar_stereographic_12x10.grib1",
        "mixed.grib",
        [
            [
                ("shortName", name),
                ("stepType", st),
                ("startStep", 0),
                ("endStep", e),
            ]
            for name, st in (("2t", "instant"), ("tp", "accum"))
            for e in (6, 12)
        ],
    )
    with grib_to_netcdf_dataset(str(path)) as spec:
        coords = {
            n: spec.data_vars[n][2]["coordinates"].split()
            for n in spec.data_vars
        }
        every = {**spec.coord_vars, **spec.aux_vars}
        assert "bounds" not in every["step"][2]
        assert "bounds" not in every["time"][2]
        # "step" is a dimension; "step_1" is its copy with bounds
        assert "step" in spec.data_vars["tp"][0]
        assert "step_1" in coords["tp"]
        assert "step_1" not in coords["2t"]
        assert "time" in coords["2t"]
        assert "time_1" in coords["tp"]
        assert "time" not in coords["tp"]
        np.testing.assert_array_equal(
            every["step_1_bnds"][1], [[0, 6], [0, 12]]
        )
        assert every["time_1"][2]["bounds"] == "time_1_bnds"
        assert spec.data_vars["tp"][2]["cell_methods"] == "time_1: sum"
        assert "cell_methods" not in spec.data_vars["2t"][2]


def test_grib_conflicting_step_intervals_give_no_bounds(data_dir, write_grib):
    """One variable ending at one step but starting at different ones."""
    path = write_grib(
        data_dir / "polar_stereographic_12x10.grib1",
        "conflict.grib",
        [
            [
                ("dataDate", date),
                ("stepType", "accum"),
                ("startStep", start),
                ("endStep", 6),
            ]
            for date, start in ((20200101, 0), (20200102, 3))
        ],
    )
    with pytest.warns(UserWarning, match="different start steps"):
        spec = grib_to_netcdf_dataset(str(path))

    assert "bounds" not in spec.aux_vars["step"][2]
    assert "time_bnds" not in spec.aux_vars
    spec.close()


def test_grib_hybrid_level_has_no_hybrid_standard_name(data_dir, write_grib):
    """Model level numbers don't get the hybrid sigma standard name."""
    path = write_grib(
        data_dir / "lambert_12x10.grib1",
        "hybrid.grib",
        [[("typeOfLevel", "hybrid"), ("level", n)] for n in (1, 50, 137)],
    )
    with grib_to_netcdf_dataset(str(path)) as spec:
        attrs = spec.coord_vars["level"][2]
        assert "standard_name" not in attrs
        assert attrs["positive"] == "down"


def test_grib_single_height_gets_scalar_coordinate(data_dir):
    """2 metre fields get a scalar height coordinate."""
    with grib_to_netcdf_dataset(
        str(data_dir / "lambert_12x10.grib1")
    ) as spec:
        _, _, attrs = spec.data_vars["2t"]
        assert "height" in attrs["coordinates"].split()
        dims, value, hattrs = spec.aux_vars["height"]
        assert dims == ()
        assert value == 2
        assert hattrs["units"] == "m"
        assert hattrs["positive"] == "up"


def _surface(kind, surface_type, value, scale):
    prefix = f"{kind}FixedSurface"
    return [
        (f"typeOf{prefix}", surface_type),
        (f"scaleFactorOf{prefix}", scale),
        (f"scaledValueOf{prefix}", value),
    ]


def test_grib_single_altitude_gets_scalar_coordinate(data_dir, write_grib):
    """Other single levels with a value get a scalar coordinate too."""
    path = write_grib(
        data_dir / "example.grib",
        "asl.grib",
        [_surface("First", 102, 500, 0)],
    )
    with grib_to_netcdf_dataset(str(path)) as spec:
        dims, value, attrs = spec.aux_vars["altitude"]
        assert (dims, value) == ((), 500)
        assert attrs["standard_name"] == "altitude"
        assert "altitude" in spec.data_vars["z"][2]["coordinates"].split()


def test_grib_coordinates_named_after_standard_names(data_dir, write_grib):
    """earthkit's scalar `level` at a height is named `height`."""
    path = write_grib(
        data_dir / "example.grib",
        "h100.grib",
        [_surface("First", 103, 100, 0)],
    )
    with grib_to_netcdf_dataset(str(path)) as spec:
        assert "level" not in spec.aux_vars
        assert spec.aux_vars["height"][2]["axis"] == "Z"
        assert "height" in spec.data_vars["z"][2]["coordinates"].split()


def _soil_cm(layers):
    return [
        [
            ("indicatorOfTypeOfLevel", 112),
            ("topLevel", top),
            ("bottomLevel", bottom),
        ]
        for top, bottom in layers
    ]


def test_grib_dropped_fields_raise(data_dir, write_grib):
    """A profile that would silently drop fields is an error."""
    path = write_grib(
        data_dir / "lambert_12x10.grib1",
        "soil.grib",
        _soil_cm(((0, 7), (7, 28), (28, 100))),
    )
    with pytest.raises(ValueError, match="silently dropped"):
        grib_to_netcdf_dataset(str(path))

    with grib_to_netcdf_dataset(
        str(path), profile_options={"name": "grib"}
    ) as spec:
        assert spec.data_vars["t"][0] == ("depth", "y", "x")


def test_grib1_soil_depth_units_are_cm(data_dir, write_grib):
    """GRIB1 soil depths are in cm, not the m that earthkit assumes."""
    path = write_grib(
        data_dir / "lambert_12x10.grib1",
        "soil.grib",
        _soil_cm(((0, 7), (7, 28))),
    )
    with grib_to_netcdf_dataset(
        str(path), profile_options={"name": "grib"}
    ) as spec:
        assert spec.coord_vars["depth"][2]["units"] == "cm"
        bounds = spec.aux_vars[spec.coord_vars["depth"][2]["bounds"]][1]
        np.testing.assert_array_equal(bounds, [[0, 7], [7, 28]])


@pytest.mark.parametrize("profile", ["auto", "grib"])
def test_grib_single_soil_layer_gets_scalar_depth_with_bounds(
    data_dir, write_grib, profile
):
    """A single soil layer gets a scalar depth and its bounds."""
    grib1 = write_grib(
        data_dir / "lambert_12x10.grib1", "soil1.grib", _soil_cm(((7, 28),))
    )
    # GRIB2 depths are in metres, which eccodes rounds to integers
    grib2 = write_grib(
        data_dir / "example.grib",
        "soil2.grib",
        [_surface("First", 106, 7, 2) + _surface("Second", 106, 28, 2)],
    )
    for path, units, expected in (
        (grib1, "cm", [7, 28]),
        (grib2, "m", [0.07, 0.28]),
    ):
        with grib_to_netcdf_dataset(
            str(path), profile_options={"name": profile}
        ) as spec:
            dims, value, attrs = spec.aux_vars["depth"]
            assert dims == ()
            assert attrs["units"] == units
            assert attrs["axis"] == "Z"
            bounds = spec.aux_vars[attrs["bounds"]][1]
            np.testing.assert_allclose(bounds, expected)
            np.testing.assert_allclose(value, np.mean(expected))
            (vname,) = spec.data_vars
            assert "depth" in spec.data_vars[vname][2]["coordinates"].split()


def test_grib1_soil_layers_real_file(data_dir):
    """Per-layer soil variables share scalar depth coordinates.

    ``soil_layers.grib1`` (from cfgrib's test data) has ERA5-style
    ``stl1``-``stl4`` and ``swvl1``-``swvl4`` variables, one per layer.
    """
    with grib_to_netcdf_dataset(str(data_dir / "soil_layers.grib1")) as spec:
        coords = {
            n: v[2].get("coordinates", "").split()
            for n, v in spec.data_vars.items()
        }
        depths = {
            n: spec.aux_vars[n]
            for n in spec.aux_vars
            if spec.aux_vars[n][2].get("standard_name") == "depth"
        }
        assert len(depths) == 3
        for i, layer in enumerate(([0, 7], [7, 28], [28, 100]), 1):
            (name,) = {c for c in coords[f"stl{i}"] if c in depths}
            assert name in coords[f"swvl{i}"]
            assert depths[name][2]["units"] == "cm"
            np.testing.assert_array_equal(
                spec.aux_vars[depths[name][2]["bounds"]][1], layer
            )

        # The bottom layer has no lower bound in the file
        assert not {c for c in coords["stl4"] if c in depths}


@pytest.mark.parametrize("profile", ["auto", "grib"])
def test_grib2_gfs_soil_layers_real_file(data_dir, profile):
    """Real NCEP GFS soil temperature on three layers.

    ``gfs_soil_layers.grib2`` is a crop of the three ``TSOIL`` messages
    (0-0.1, 0.1-0.4 and 0.4-1 m) of a GFS 1 degree analysis, with the
    land-sea bitmap, and unaltered metadata. The layers are stored as
    scaled values in metres, so ecCodes' integer ``level`` can't tell
    them apart.
    """
    path = str(data_dir / "gfs_soil_layers.grib2")
    with grib_to_netcdf_dataset(
        path, profile_options={"name": profile}
    ) as spec:
        dims, data, attrs = spec.data_vars["st"]
        assert dims == ("depth", "latitude", "longitude")
        _, depth, dattrs = spec.coord_vars["depth"]
        np.testing.assert_allclose(depth, [0.05, 0.25, 0.7])
        assert dattrs["units"] == "m"
        assert dattrs["positive"] == "down"
        np.testing.assert_allclose(
            spec.aux_vars[dattrs["bounds"]][1],
            [[0, 0.1], [0.1, 0.4], [0.4, 1]],
        )

        fill = attrs["_FillValue"]
        fields = ekd.from_source("file", path).to_fieldlist()
        for i, field in enumerate(fields):
            values = field.to_numpy()
            expected = np.where(np.isnan(values), fill, values)
            np.testing.assert_array_equal(data[i], expected)


def test_grib_mixed_level_types_error_is_explained(data_dir):
    """The ``grib`` profile can't mix surface and soil-layer variables."""
    path = str(data_dir / "soil_layers.grib1")
    with pytest.raises(ValueError, match="mixes level types"):
        grib_to_netcdf_dataset(path, profile_options="grib")


def test_grib_profile_has_no_scalar_level_for_named_surface(data_dir):
    """The earth's surface is not a CF vertical coordinate."""
    path = str(data_dir / "lsm.N128.grib")
    with grib_to_netcdf_dataset(
        path, profile_options={"name": "grib"}
    ) as spec:
        assert "level" not in spec.aux_vars
        assert "level" not in spec.coord_vars
        for _, _, attrs in spec.data_vars.values():
            assert "level" not in attrs["coordinates"].split()


def test_grib_fractional_land_sea_mask_attrs(data_dir):
    """The fractional ECMWF ``lsm`` is not a CF binary mask."""
    path = str(data_dir / "lsm.N128.grib")
    with grib_to_netcdf_dataset(path) as spec:
        _, _, attrs = spec.data_vars["lsm"]
        assert attrs["standard_name"] == "land_area_fraction"
        assert attrs["units"] == "1"


def test_grib_fraction_units_not_percent(data_dir, tmp_path):
    """A ``(0 - 1)`` variable is not reported as a percentage."""
    import eccodes

    with open(data_dir / "lsm.N128.grib", "rb") as f:
        handle = eccodes.codes_grib_new_from_file(f)

    # Total cloud cover, which has GRIB units ``(0 - 1)``
    eccodes.codes_set(handle, "paramId", 164)
    path = tmp_path / "tcc.grib"
    with open(path, "wb") as f:
        eccodes.codes_write(handle, f)

    eccodes.codes_release(handle)
    with grib_to_netcdf_dataset(str(path)) as spec:
        _, _, attrs = spec.data_vars["tcc"]
        assert attrs["standard_name"] == "cloud_area_fraction"
        assert attrs["units"] == "1"


@pytest.mark.parametrize(
    "units, expected",
    [("(0 - 1)", "1"), ("percent", "0.01"), ("%", "0.01")],
)
def test_fix_land_fraction_attrs_units(units, expected):
    """Fractional and percentage land masks get the right CF units."""
    from xnetcdf.utils.gribfive.grib_to_netcdf import _fix_land_fraction_attrs

    attrs = {
        "paramId": 172,
        "standard_name": "land_binary_mask",
        "units": "percent",  # as earthkit reports both "(0 - 1)" and "%"
    }
    _fix_land_fraction_attrs(attrs, units)
    assert attrs["standard_name"] == "land_area_fraction"
    assert attrs["units"] == expected


def test_fix_fraction_units():
    """GRIB ``(0 - 1)`` units are ``1``, not earthkit's ``percent``."""
    from xnetcdf.utils.gribfive.grib_to_netcdf import _fix_fraction_units

    attrs = {"units": "percent"}
    _fix_fraction_units(attrs, "(0 - 1)")
    assert attrs["units"] == "1"

    attrs = {"units": "percent"}
    _fix_fraction_units(attrs, "%")
    assert attrs["units"] == "percent"


def test_fix_land_fraction_attrs_other_units_unchanged():
    """A mask with other units is left alone."""
    from xnetcdf.utils.gribfive.grib_to_netcdf import _fix_land_fraction_attrs

    attrs = {
        "paramId": 172,
        "standard_name": "land_binary_mask",
        "units": "K",
    }
    _fix_land_fraction_attrs(attrs, "K")
    assert attrs == {
        "paramId": 172,
        "standard_name": "land_binary_mask",
        "units": "K",
    }