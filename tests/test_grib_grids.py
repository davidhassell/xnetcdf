"""Tests of the horizontal grids of GRIB data: coordinates, bounds and
CF grid mappings.
"""

import earthkit.data as ekd
import numpy as np
import pytest

from xnetcdf.utils.gribfive.grib_grid_mapping import _cf_attrs_from_proj
from xnetcdf.utils.gribfive.grib_to_netcdf import (
    LazyTensorArray,
    _build_cell_bounds,
    _compute_1d_spatial_bounds,
    _field_meta,
    _projected_grid_definition,
    grib_to_netcdf_dataset,
)


@pytest.mark.parametrize("squeeze", [True, False])
def test_reduced_gaussian_grid_1d_horizontal(data_dir, squeeze):
    """A reduced Gaussian grid has a single 1-d horizontal axis."""
    ds = ekd.from_source("file", str(data_dir / "lsm.N128.grib")).to_fieldlist()
    expected = ds[0].to_numpy().reshape(-1)
    npts = expected.size

    with grib_to_netcdf_dataset(ds, mapping={"squeeze": squeeze}) as spec:
        dims, lazy, _ = spec.data_vars["lsm"]
        assert isinstance(lazy, LazyTensorArray)
        assert dims[-1] == "values"
        assert lazy.chunks == (1,) * (lazy.ndim - 1) + (npts,)

        if squeeze:
            assert dims == ("values",)
        else:
            # Size-1 outer axes are retained
            assert dims == ("forecast_reference_time", "step", "values")
            assert lazy.shape == (1, 1, npts)

        full = np.asarray(lazy)
        np.testing.assert_allclose(full.reshape(-1), expected)
        np.testing.assert_allclose(lazy[..., 10:20], full[..., 10:20])
        np.testing.assert_allclose(lazy[..., ::-1], full[..., ::-1])
        np.testing.assert_allclose(lazy[..., [-1, 0]], full[..., [-1, 0]])

        # The 2-d coordinates are earthkit's
        lat, lon = spec.aux_vars["latitude"], spec.aux_vars["longitude"]
        assert lat[0] == lon[0] == ("values",)
        np.testing.assert_allclose(lat[1], ds[0].geography.latitudes())
        np.testing.assert_allclose(lon[1], ds[0].geography.longitudes())
        assert lat[2]["units"] == "degrees_north"
        assert lon[2]["units"] == "degrees_east"


def test_rotated_ll_grid_mapping(data_dir):
    """Rotated lat/lon grids get CF rotated coordinates and a mapping."""
    import pyproj

    ds = ekd.from_source(
        "file", str(data_dir / "rotated_wind_20x20.grib")
    ).to_fieldlist()
    with grib_to_netcdf_dataset(ds) as spec:
        assert spec.dimensions == {
            "grid_latitude": 9,
            "grid_longitude": 18,
            "bnds": 2,
        }

        rlat = spec.coord_vars["grid_latitude"]
        rlon = spec.coord_vars["grid_longitude"]
        assert rlat[2]["standard_name"] == "grid_latitude"
        assert rlon[2]["standard_name"] == "grid_longitude"
        np.testing.assert_allclose(rlat[1], 80 - 20 * np.arange(9))
        np.testing.assert_allclose(rlon[1], 20 * np.arange(18))

        # Cell bounds are the mid-points between the grid points
        assert rlat[2]["bounds"] == "grid_latitude_bnds"
        assert rlon[2]["bounds"] == "grid_longitude_bnds"
        lat_bnds = spec.aux_vars["grid_latitude_bnds"]
        assert lat_bnds[0] == ("grid_latitude", "bnds")
        np.testing.assert_allclose(
            lat_bnds[1],
            np.column_stack([90 - 20 * np.arange(9), 70 - 20 * np.arange(9)]),
        )
        np.testing.assert_allclose(
            spec.aux_vars["grid_longitude_bnds"][1],
            np.column_stack(
                [20 * np.arange(18) - 10, 20 * np.arange(18) + 10]
            ),
        )

        gm_dims, _, gm = spec.aux_vars["rotated_latitude_longitude"]
        assert gm_dims == ()
        assert gm == {
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": 20.0,
            "grid_north_pole_longitude": 140.0,
            "north_pole_grid_longitude": 0.0,
        }

        # True lat/lon are not in the GRIB, so are not created
        assert "latitude" not in spec.aux_vars
        assert "longitude" not in spec.aux_vars

        for dims, lazy, attrs in spec.data_vars.values():
            assert dims == ("grid_latitude", "grid_longitude")
            assert attrs["grid_mapping"] == "rotated_latitude_longitude"
            assert "latitude" not in attrs["coordinates"].split()
            assert "longitude" not in attrs["coordinates"].split()
            assert lazy.chunks == lazy.shape

        # The mapping reproduces the GRIB's true lat/lon, apart from
        # the longitude at the geographic poles (which is arbitrary)
        crs = pyproj.CRS.from_cf(gm)
        x, y = np.meshgrid(rlon[1], rlat[1])
        tlon, tlat = pyproj.Transformer.from_crs(
            crs, "EPSG:4326", always_xy=True
        ).transform(x, y)
        true_lat = ds[0].geography.latitudes()
        # Loose tolerance, as the reference values are only stored to ~7
        # significant digits and PROJ versions differ in the last digits
        np.testing.assert_allclose(tlat, true_lat, rtol=1e-5)
        dlon = (tlon - ds[0].geography.longitudes() + 180) % 360 - 180
        wrong = np.abs(dlon) > 1e-4
        assert wrong.sum() <= 2
        assert np.all(np.abs(true_lat[wrong]) == 90)


@pytest.mark.parametrize(
    "name",
    [
        "lambert_12x10.grib1",
        "lambert_azimuthal_equal_area_12x10.grib2",
        "polar_stereographic_12x10.grib1",
        "mercator.grib",
    ],
)
def test_projected_grids_read(data_dir, name):
    """Projected grids give lazy (y, x) data with a grid mapping."""
    ds = ekd.from_source("file", str(data_dir / name)).to_fieldlist()
    with grib_to_netcdf_dataset(ds) as spec:
        ((dims, lazy, attrs),) = spec.data_vars.values()
        assert dims == ("y", "x")
        assert spec.dimensions["y"] == lazy.shape[0]
        assert spec.dimensions["x"] == lazy.shape[1]
        assert "grid_mapping" in attrs
        expected = ds[0].to_numpy()
        expected = np.where(np.isnan(expected), attrs["_FillValue"], expected)
        np.testing.assert_allclose(np.asarray(lazy), expected)


# CF attributes of each projection, from the GRIB keys that define it
# (a string) or the WMO code table 3.2 earth shape (a number)
_EXPECTED_MAPPINGS = {
    "lambert_12x10.grib1": {
        "grid_mapping_name": "lambert_conformal_conic",
        "standard_parallel": ["Latin1InDegrees", "Latin2InDegrees"],
        "longitude_of_central_meridian": "LoVInDegrees",
        "semi_major_axis": 6378160.0,
    },
    "lambert_azimuthal_equal_area_12x10.grib2": {
        "grid_mapping_name": "lambert_azimuthal_equal_area",
        "latitude_of_projection_origin": "standardParallelInDegrees",
        "longitude_of_projection_origin": "centralLongitudeInDegrees",
        "semi_major_axis": 6378137.0,
    },
    "polar_stereographic_12x10.grib1": {
        "grid_mapping_name": "polar_stereographic",
        "standard_parallel": "LaDInDegrees",
        "straight_vertical_longitude_from_pole": (
            "orientationOfTheGridInDegrees"
        ),
        "latitude_of_projection_origin": 90.0,
        "semi_major_axis": 6367470.0,
    },
    "mercator.grib": {
        "grid_mapping_name": "mercator",
        "standard_parallel": "LaDInDegrees",
        "longitude_of_projection_origin": "orientationOfTheGridInDegrees",
        "semi_major_axis": 6371200.0,
    },
}


@pytest.mark.parametrize("name", list(_EXPECTED_MAPPINGS))
def test_projected_grid_mapping(data_dir, name):
    """Projected grids get x/y coordinates with bounds and a mapping."""
    import pyproj

    dataset = data_dir / name
    field = ekd.from_source("file", str(dataset)).to_fieldlist()[0]
    spec = grib_to_netcdf_dataset(str(dataset))

    expected = _EXPECTED_MAPPINGS[name]
    gm_name = expected["grid_mapping_name"]
    assert "latitude" not in spec.aux_vars
    assert "longitude" not in spec.aux_vars
    gm = spec.aux_vars[gm_name][2]
    for attr, want in expected.items():
        if isinstance(want, str) and attr != "grid_mapping_name":
            want = _field_meta(field, want)
        elif isinstance(want, list):
            want = [_field_meta(field, key) for key in want]

        assert gm[attr] == pytest.approx(want), attr

    y, x = spec.coord_vars["y"], spec.coord_vars["x"]
    assert y[2]["standard_name"] == "projection_y_coordinate"
    assert x[2]["standard_name"] == "projection_x_coordinate"
    assert x[2]["units"] == y[2]["units"] == "m"
    assert spec.aux_vars[x[2]["bounds"]][1].shape == (x[1].size, 2)
    assert spec.aux_vars[y[2]["bounds"]][1].shape == (y[1].size, 2)
    assert spec.dimensions["x"] == x[1].size
    assert spec.dimensions["y"] == y[1].size

    for _, _, a in spec.data_vars.values():
        assert a["grid_mapping"] == gm_name
        assert "latitude" not in a.get("coordinates", "").split()

    # The coordinates reproduce earthkit's computed lat/lon
    _, proj = _projected_grid_definition(field)
    crs = pyproj.CRS.from_proj4(proj)
    t = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
    X, Y = np.meshgrid(x[1], y[1])
    lon, lat = t.transform(X, Y)
    np.testing.assert_allclose(
        lat, field.geography.latitudes().reshape(lat.shape), atol=1e-6
    )
    dlon = (lon - field.geography.longitudes().reshape(lon.shape) + 180) % 360
    np.testing.assert_allclose(dlon - 180, 0, atol=1e-6)

    # The CF attributes alone are enough to rebuild the same CRS
    cf_crs = pyproj.CRS.from_cf(gm)
    cf_t = pyproj.Transformer.from_crs(
        cf_crs, cf_crs.geodetic_crs, always_xy=True
    )
    lon_cf, lat_cf = cf_t.transform(X, Y)
    np.testing.assert_allclose(lat_cf, lat, atol=1e-6)


def test_healpix_grid_mapping(data_dir):
    """HEALPix gets a CF grid mapping and no computed lat/lon."""
    spec = grib_to_netcdf_dataset(str(data_dir / "healpix_H8.grib2"))
    assert "latitude" not in spec.aux_vars
    assert "longitude" not in spec.aux_vars
    attrs = spec.aux_vars["healpix"][2]
    assert attrs == {
        "grid_mapping_name": "healpix",
        "indexing_scheme": "ring",
        "refinement_level": 3,
    }
    assert spec.dimensions["healpix_index"] == 12 * 8**2
    idx = spec.coord_vars["healpix_index"]
    assert idx[0] == ("healpix_index",)
    assert idx[2]["standard_name"] == "healpix_index"
    np.testing.assert_array_equal(idx[1], np.arange(768))
    for _, _, a in spec.data_vars.values():
        assert a["grid_mapping"] == "healpix"
        assert "latitude" not in a["coordinates"].split()

    assert not any(n.endswith("bnds") for n in spec.aux_vars)
    spec.close()


def test_reduced_rotated_gg_grid_mapping(data_dir):
    """Reduced rotated Gaussian: a mapping and the true lat/lon."""
    import eccodes

    path = str(data_dir / "rotated_N32_subarea.grib")
    spec = grib_to_netcdf_dataset(path)
    attrs = spec.aux_vars["rotated_latitude_longitude"][2]
    assert attrs["grid_north_pole_latitude"] == 22.0
    assert attrs["grid_north_pole_longitude"] == 140.0
    assert "grid_latitude" not in spec.coord_vars
    assert not any(n.endswith("bnds") for n in spec.aux_vars)

    # With no rotated coordinates, the true lat/lon locate the data
    lat, lon = spec.aux_vars["latitude"], spec.aux_vars["longitude"]
    assert lat[0] == lon[0] == ("values",)
    with open(path, "rb") as f:
        h = eccodes.codes_grib_new_from_file(f)
        want_lat = eccodes.codes_get_array(h, "latitudes")
        want_lon = eccodes.codes_get_array(h, "longitudes")
        eccodes.codes_release(h)

    np.testing.assert_allclose(lat[1], want_lat, atol=1e-6)
    dlon = (lon[1] - want_lon + 180) % 360 - 180
    np.testing.assert_allclose(dlon, 0, atol=1e-6)

    for _, _, a in spec.data_vars.values():
        assert a["grid_mapping"] == "rotated_latitude_longitude"
        assert {"latitude", "longitude"} <= set(a["coordinates"].split())

    spec.close()


@pytest.mark.parametrize(
    "name", ["rotated_wind_20x20.grib", "rotated_N32_subarea.grib"]
)
def test_rotated_grid_with_rotation_angle_is_unchanged(
    data_dir, tmp_path, name
):
    """Earthkit ignores angleOfRotation, so no mapping is created."""
    import eccodes

    out = tmp_path / "angle.grib"
    with open(data_dir / name, "rb") as f, open(out, "wb") as o:
        h = eccodes.codes_grib_new_from_file(f)
        eccodes.codes_set(h, "angleOfRotation", 30.0)
        eccodes.codes_write(h, o)
        eccodes.codes_release(h)

    spec = grib_to_netcdf_dataset(str(out))
    assert "rotated_latitude_longitude" not in spec.aux_vars
    assert "grid_latitude" not in spec.coord_vars
    assert "latitude" in {**spec.aux_vars, **spec.coord_vars}
    for _, _, a in spec.data_vars.values():
        assert "grid_mapping" not in a

    spec.close()


def test_compute_1d_spatial_bounds():
    """Bounds are mid-points, clipped at the poles, or not made at all."""
    f = _compute_1d_spatial_bounds
    np.testing.assert_allclose(
        f("longitude", np.array([0.0, 10.0, 20.0])),
        [[-5, 5], [5, 15], [15, 25]],
    )
    # Decreasing
    np.testing.assert_allclose(
        f("x", np.array([20.0, 10.0, 0.0])), [[25, 15], [15, 5], [5, -5]]
    )
    # Latitude-like bounds are clipped to the poles
    for name in ("latitude", "grid_latitude"):
        np.testing.assert_allclose(
            f(name, np.array([-90.0, 0.0, 90.0])),
            [[-90, -45], [-45, 45], [45, 90]],
        )

    # Not monotonic (such as longitudes that cross the wrap), too
    # short, or not numeric, so no bounds
    assert f("longitude", np.array([350.0, 0.0, 10.0])) is None
    assert f("longitude", np.array([0.0])) is None
    assert f("longitude", np.array(["a", "b"])) is None
    assert f("longitude", np.array([0.0, np.nan, 2.0])) is None

    # Rounding noise is allowed, but gradually varying spacing is not
    noisy = np.arange(10.0) * 0.1 + np.array([1e-12, -1e-12] * 5)
    assert f("x", noisy) is not None
    assert f("x", np.array([0.0, 10.0, 20.01, 30.04])) is None

def _horizontal_bounds_vars(spec):
    """Names of horizontal coordinates that have bounds."""
    horiz = {"longitude", "latitude", "grid_longitude", "grid_latitude"}
    horiz |= {"x", "y"}
    return {
        n
        for n, (_, _, a) in {**spec.coord_vars, **spec.aux_vars}.items()
        if n in horiz and "bounds" in a
    }


def test_derive_bounds_option(data_dir):
    """derive_bounds=False omits assumed horizontal bounds only."""
    for name in (
        "tuv_pl.grib",
        "rotated_wind_20x20.grib",
        "mercator.grib",
        "lambert_12x10.grib1",
    ):
        path = str(data_dir / name)
        on = grib_to_netcdf_dataset(path)
        off = grib_to_netcdf_dataset(path, mapping={"derive_bounds": False})
        assert _horizontal_bounds_vars(on), name
        assert not _horizontal_bounds_vars(off), name

        # Only the horizontal bounds variables are removed
        removed = set(on.aux_vars) - set(off.aux_vars)
        assert removed
        assert all(
            n.removesuffix("_bnds") in _horizontal_bounds_vars(on)
            for n in removed
        ), name
        on.close()
        off.close()


def test_horizontal_bounds_only_where_midpoints_are_valid(data_dir):
    """Cell bounds are made only for evenly spaced 1-d axes."""
    # Unequally spaced points (e.g. Gaussian or Mercator latitudes)
    assert (
        _compute_1d_spatial_bounds("latitude", np.array([0.0, 1.0, 3.0, 6.0]))
        is None
    )

    dims = {"longitude": 3}
    coords = {"longitude": (("longitude",), np.array([0.0, 10.0, 20.0]), {})}
    _, bnds, _ = _build_cell_bounds(dims, coords, {}, None)
    assert "longitude_bnds" in bnds

    coords = {"longitude": (("longitude",), np.array([0.0, 10.0, 20.0]), {})}
    _, bnds, _ = _build_cell_bounds(
        dims, coords, {}, None, horizontal_bounds=False
    )
    assert not bnds
    assert "bounds" not in coords["longitude"][2]

    # Regular lat/lon grids get bounds; reduced grids have no 1-d axes
    for name, expected in (("tuv_pl.grib", True), ("lsm.N128.grib", False)):
        ds = ekd.from_source("file", str(data_dir / name)).to_fieldlist()
        with grib_to_netcdf_dataset(ds) as spec:
            assert ("latitude_bnds" in spec.aux_vars) is expected


def test_grib_missing_points_use_fill_value(data_dir):
    """Missing points are returned as the declared _FillValue."""
    path = str(data_dir / "gfs_soil_layers.grib2")
    fields = ekd.from_source("file", path).to_fieldlist()
    with grib_to_netcdf_dataset(path) as spec:
        _, data, attrs = spec.data_vars["st"]
        fill = attrs["_FillValue"]
        arr = np.asarray(data)

    assert not np.isnan(arr).any()
    for i, field in enumerate(fields):
        values = field.to_numpy()
        missing = np.isnan(values)
        # Some, but not all, points are missing (a land-sea mask)
        assert 0 < missing.sum() < missing.size
        assert (arr[i][missing] == fill).all()
        np.testing.assert_array_equal(arr[i][~missing], values[~missing])


def test_cf_attrs_from_proj():
    """CF grid mapping attributes are derived from the PROJ definition."""
    attrs = _cf_attrs_from_proj(
        "+proj=lcc +lat_0=40 +lon_0=-100 +lat_1=33 +lat_2=45 "
        "+a=6371229 +b=6371229 +units=m"
    )
    assert attrs["grid_mapping_name"] == "lambert_conformal_conic"
    assert attrs["standard_parallel"] == [33.0, 45.0]
    assert attrs["longitude_of_central_meridian"] == -100.0
    assert attrs["latitude_of_projection_origin"] == 40.0
    # No names, WKT or inverse flattening for a sphere
    assert "crs_wkt" not in attrs
    assert "inverse_flattening" not in attrs

    attrs = _cf_attrs_from_proj(
        "+proj=stere +lat_0=90 +lat_ts=60 +lon_0=-105 "
        "+a=6367470 +b=6367470 +units=m"
    )
    assert attrs["grid_mapping_name"] == "polar_stereographic"
    assert attrs["standard_parallel"] == 60.0
    assert attrs["straight_vertical_longitude_from_pole"] == -105.0

    # pyproj can't describe a spherical LAEA, so the caller falls back
    assert (
        _cf_attrs_from_proj(
            "+proj=laea +lat_0=52 +lon_0=10 +a=6371229 +b=6371229 +units=m"
        )
        is None
    )


class _IconField:
    """A stand-in for a field on an ICON grid."""

    def __init__(self, uuid):
        self.uuid = uuid

    def get(self, key, default=None):
        return self.uuid if key == "uuidOfHGrid" else default


_ICON_UUID = "a27b8de6-18c4-11e4-820a-b5b098c6a5c0"


def _icon_spec():
    """Cell-centre data on a 4-cell grid, as the converter makes it."""
    from xnetcdf.utils.gribfive.netcdf_dataset import NetCDFDataset

    return NetCDFDataset(
        dimensions={"values": 4},
        coord_vars={},
        data_vars={
            "2t": (("values",), np.arange(4.0), {"units": "K"}),
            "scalar": ((), np.array(1.0), {}),
        },
        aux_vars={
            "latitude": (("values",), np.zeros(4), {}),
            "longitude": (("values",), np.zeros(4), {}),
        },
        global_attrs={},
    )


@pytest.fixture
def icon_grid_file(tmp_path):
    """The smallest closed ICON grid: a tetrahedron."""
    import netCDF4

    path = tmp_path / "icon_grid.nc"
    with netCDF4.Dataset(path, "w") as nc:
        nc.uuidOfHGrid = _ICON_UUID.replace("-", "").upper()
        nc.createDimension("cell", 4)
        nc.createDimension("vertex", 4)
        nc.createDimension("nv", 3)
        lon = nc.createVariable("vlon", "f8", ("vertex",))
        lon.units = "radian"
        lon[:] = np.deg2rad([0.0, 120.0, -120.0, 0.0])
        lat = nc.createVariable("vlat", "f8", ("vertex",))
        lat.units = "radian"
        lat[:] = np.deg2rad([-19.5, -19.5, -19.5, 90.0])
        # ICON stores the vertices of each cell as (nv, cell), 1-based
        faces = nc.createVariable("vertex_of_cell", "i4", ("nv", "cell"))
        faces[:] = np.array([[1, 1, 2, 1], [2, 3, 3, 2], [3, 4, 4, 4]])

    return path


def test_icon_mesh_from_grid_file(icon_grid_file):
    """An ICON grid file makes a UGRID mesh topology."""
    from xnetcdf.utils.gribfive.grib_mesh import _apply_icon_mesh

    spec = _apply_icon_mesh(
        _icon_spec(), _IconField(_ICON_UUID.replace("-", "")), icon_grid_file
    )
    assert spec.dimensions == {"values": 4, "mesh_node": 4, "mesh_nv": 3}

    mesh = spec.aux_vars["mesh"]
    assert mesh[0] == ()
    assert mesh[2]["cf_role"] == "mesh_topology"
    assert mesh[2]["topology_dimension"] == 2
    assert mesh[2]["node_coordinates"] == "mesh_node_x mesh_node_y"
    assert mesh[2]["face_node_connectivity"] == "mesh_face_nodes"
    assert mesh[2]["face_coordinates"] == "longitude latitude"

    # Nodes are in degrees, not radians
    x, y = spec.aux_vars["mesh_node_x"], spec.aux_vars["mesh_node_y"]
    assert x[0] == y[0] == ("mesh_node",)
    assert x[2]["units"] == "degrees_east"
    assert y[2]["units"] == "degrees_north"
    np.testing.assert_allclose(x[1], [0, 120, -120, 0])
    np.testing.assert_allclose(y[1], [-19.5, -19.5, -19.5, 90])

    # Each cell has its own three nodes, as (cell, nv)
    dims, faces, attrs = spec.aux_vars["mesh_face_nodes"]
    assert dims == ("values", "mesh_nv")
    assert attrs["start_index"] == 1
    assert attrs["cf_role"] == "face_node_connectivity"
    np.testing.assert_array_equal(
        faces, [[1, 2, 3], [1, 3, 4], [2, 3, 4], [1, 2, 4]]
    )

    # Only variables on the cells are on the mesh
    assert spec.data_vars["2t"][2] == {
        "units": "K",
        "mesh": "mesh",
        "location": "face",
    }
    assert spec.data_vars["scalar"][2] == {}


def test_icon_mesh_wrong_grid_file(icon_grid_file):
    """A grid file for different data is an error."""
    from xnetcdf.utils.gribfive.grib_mesh import _apply_icon_mesh

    with pytest.raises(ValueError, match="uuidOfHGrid"):
        _apply_icon_mesh(
            _icon_spec(), _IconField("0123456789abcdef" * 2), icon_grid_file
        )

    spec = _icon_spec()
    spec.dimensions["values"] = 5
    spec.aux_vars["latitude"] = (("values",), np.zeros(5), {})
    with pytest.raises(ValueError, match="4 cells"):
        _apply_icon_mesh(spec, _IconField(_ICON_UUID), icon_grid_file)


def test_icon_mesh_without_grid_file_warns():
    """No grid file means centres only, with a warning that says so."""
    from xnetcdf.utils.gribfive.grib_mesh import _apply_icon_mesh

    spec = _icon_spec()
    with pytest.warns(UserWarning, match="cell bounds and connectivity"):
        assert _apply_icon_mesh(spec, _IconField(_ICON_UUID), None) is spec

    assert "mesh" not in spec.aux_vars
