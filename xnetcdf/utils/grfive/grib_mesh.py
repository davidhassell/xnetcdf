"""UGRID mesh topology for GRIB data on unstructured (ICON) grids.

The GRIB messages only give the cell centres of an ICON grid (via
`earthkit`), not the cell vertices that CF needs to define the
cells. Those are in the ICON horizontal grid file that the GRIB's
``uuidOfHGrid`` identifies, and which the caller has to provide.

"""

from __future__ import annotations

import os

import numpy as np

from .grib_utils import _field_meta, _unique_name, _warn_user
from .netcdf_dataset import NetCDFDataset


def _normalise_uuid(uuid):
    """Return a UUID as lower-case hexadecimal digits.

    :Parameters:

        uuid: `str` or `bytes`
            A UUID, with or without hyphens.

    :Returns:

        `str`

    """
    if isinstance(uuid, bytes):
        uuid = uuid.decode()

    return str(uuid).replace("-", "").strip().lower()


def _read_icon_grid_file(path, ncells, uuid):
    """Read the mesh of an ICON horizontal grid file.

    :Parameters:

        path: `str` or path-like
            The ICON grid file (netCDF).

        ncells: `int`
            The number of cells that the GRIB data have.

        uuid: `str` or `None`
            The GRIB ``uuidOfHGrid``, which is checked against the
            file's attribute of the same name when both are known.

    :Returns:

        `tuple`
            The node longitudes and latitudes in degrees, and the
            ``(ncells, nv)`` array of 1-based node indices of each
            cell.

    """
    import netCDF4

    with netCDF4.Dataset(os.fspath(path), "r") as nc:
        nc.set_auto_maskandscale(False)

        file_uuid = getattr(nc, "uuidOfHGrid", None)
        if uuid and file_uuid:
            if _normalise_uuid(uuid) != _normalise_uuid(file_uuid):
                raise ValueError(
                    f"The ICON grid file {path!r} (uuidOfHGrid="
                    f"{file_uuid}) is not the grid of the GRIB data "
                    f"(uuidOfHGrid={uuid})"
                )
        else:
            _warn_user(
                f"Can't check that the ICON grid file {path!r} is the "
                "grid of the GRIB data, because the uuidOfHGrid is "
                "missing from one of them"
            )

        missing = [
            n for n in ("vlon", "vlat", "vertex_of_cell") if n not in nc.variables
        ]
        if missing:
            raise ValueError(
                f"The ICON grid file {path!r} has no variable(s) {missing}"
            )

        # ICON stores the vertices of each cell as (nv, cell)
        cells = np.ascontiguousarray(nc["vertex_of_cell"][...].T)
        if cells.shape[0] != ncells:
            raise ValueError(
                f"The ICON grid file {path!r} has {cells.shape[0]} cells, "
                f"but the GRIB data have {ncells}"
            )

        nodes = []
        for name in ("vlon", "vlat"):
            var = nc[name]
            values = np.asarray(var[...], dtype="f8")
            if "rad" in str(getattr(var, "units", "radian")):
                values = np.rad2deg(values)

            nodes.append(values)

    lon, lat = nodes
    if cells.min() < 1 or cells.max() > lon.size:
        raise ValueError(
            f"The ICON grid file {path!r} has cell vertex indices "
            "outside the range of its vertices"
        )

    return lon, lat, cells.astype("i4")


def _warn_no_grid_file(uuid):
    """Warn that the mesh topology can't be made.

    :Parameters:

        uuid: `str`
            The ``uuidOfHGrid`` of the GRIB data, which identifies the
            ICON horizontal grid file that is needed.

    :Returns:

        `None`

    """
    _warn_user(
        "The GRIB data are on an unstructured ICON grid, for which only "
        "the cell centre latitudes and longitudes are available. The "
        "cell bounds and connectivity (a UGRID mesh topology) are "
        "not, so operations that need them, such as area weighting, "
        "are not possible. To create them when opening the GRIB "
        "dataset, in the 'earthkit_options' set the "
        "'unstructured_grid_file' mapping option to the "
        f"ICON horizontal grid file (uuidOfHGrid={uuid})."
    )


def _apply_icon_mesh(spec, field, grid_file):
    """Add a UGRID mesh topology for data on an ICON grid.

    The data are taken to be at the cell centres (faces) of the
    triangular mesh. A ``mesh`` topology variable is created, with the
    mesh node coordinates and the face to node connectivity read from
    the ICON grid file, and each variable on the grid gets ``mesh``
    and ``location="face"`` attributes. The cell centre latitudes and
    longitudes are kept as the face coordinates.

    If no grid file is given then a warning is issued and *spec* is
    returned unchanged.

    :Parameters:

        spec: `NetCDFDataset`
            The dataset.

        field: `earthkit.data.Field`
            A GRIB field on the ICON grid.

        grid_file: `str`, path-like or `None`
            The ICON horizontal grid file.

    :Returns:

        `NetCDFDataset`
            A new dataset with the mesh, or *spec* itself if there is
            no grid file or the grid has no single horizontal
            dimension.

    """
    uuid = _field_meta(field, "uuidOfHGrid")
    if grid_file is None:
        _warn_no_grid_file(uuid)
        return spec

    lat_dims = spec.aux_vars.get("latitude", ((),))[0]
    if len(lat_dims) != 1:
        return spec

    (hdim,) = lat_dims
    lon, lat, faces = _read_icon_grid_file(
        grid_file, spec.dimensions[hdim], uuid
    )

    used = {*spec.coord_vars, *spec.aux_vars, *spec.data_vars}
    mesh = _unique_name("mesh", used)
    node_x = _unique_name(f"{mesh}_node_x", used)
    node_y = _unique_name(f"{mesh}_node_y", used)
    face_nodes = _unique_name(f"{mesh}_face_nodes", used)
    node_dim = _unique_name(f"{mesh}_node", set(spec.dimensions))
    nv_dim = _unique_name(f"{mesh}_nv", set(spec.dimensions))

    dimensions = {
        **spec.dimensions,
        node_dim: lon.size,
        nv_dim: faces.shape[1],
    }

    aux_vars = dict(spec.aux_vars)
    aux_vars[mesh] = (
        (),
        np.array(0, dtype="i4"),
        {
            "cf_role": "mesh_topology",
            "long_name": "Topology of the ICON triangular mesh",
            "topology_dimension": 2,
            "node_coordinates": f"{node_x} {node_y}",
            "face_node_connectivity": face_nodes,
            "face_dimension": hdim,
            "face_coordinates": "longitude latitude",
        },
    )
    aux_vars[node_x] = (
        (node_dim,),
        lon,
        {
            "standard_name": "longitude",
            "long_name": "longitude of mesh nodes",
            "units": "degrees_east",
        },
    )
    aux_vars[node_y] = (
        (node_dim,),
        lat,
        {
            "standard_name": "latitude",
            "long_name": "latitude of mesh nodes",
            "units": "degrees_north",
        },
    )
    aux_vars[face_nodes] = (
        (hdim, nv_dim),
        faces,
        {
            "cf_role": "face_node_connectivity",
            "long_name": "Maps each face to its nodes",
            "start_index": 1,
        },
    )

    data_vars = {}
    for name, (dims, data, attrs) in spec.data_vars.items():
        if hdim in dims:
            attrs = {**attrs, "mesh": mesh, "location": "face"}

        data_vars[name] = (dims, data, attrs)

    return NetCDFDataset(
        dimensions=dimensions,
        coord_vars=spec.coord_vars,
        data_vars=data_vars,
        aux_vars=aux_vars,
        global_attrs=spec.global_attrs,
    )
