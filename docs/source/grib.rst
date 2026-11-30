.. _GRIB:

GRIB datasets
=============

GRIB edition 1 and 2 datasets are read with the ``earthkit`` backend,
which uses `earthkit-data <https://earthkit-data.readthedocs.io>`_.
The fields of the GRIB dataset are combined into N-d variables and
described with CF metadata, so that the result is a netCDF-view of the
GRIB.

Nothing needs to be specified to open a GRIB dataset, since the
backends that can't read it will fail and `earthkit` will then be
tried. To skip the other backends, use the ``backend='earthkit'`` as
an option to `xnetcdf.Dataset`.

CF metadata
-----------

The coordinates, bounds, cell methods, grid mappings, valid time and
time encoding are created by `xnetcdf` from the GRIB metadata, so that
they follow the CF conventions as far as possible. Coordinates and
bounds are not guessed, with one exception: GRIB defines grid points,
not cells, so the cell bounds of equally spaced 1-d horizontal
coordinates are assumed to be the mid-points between neighbouring
points (latitude bounds are clipped to the poles). No bounds are
created for unequally spaced coordinates, and the ``derive_bounds``
mapping option can be set to `False` to omit the assumed bounds
altogether. Time and vertical bounds are described by the GRIB
metadata, and are always created.

Options
-------

Options for reading GRIB are provided with the ``earthkit_options``
parameter of `xnetcdf.Dataset`, in separate sections for
`earthkit.data.from_source` (``'from_source_options'``), for the
`earthkit.data` xarray engine profile that decides which GRIB keys
define the dimensions (``'profile_options'``), and for the mapping to
CF (``'mapping'``). For example:

.. code-block:: python

   >>> nc = xnetcdf.Dataset(
   ...     "era5.grib",
   ...     earthkit_options={
   ...         "profile_options": {"name": "mars", "extra_dims": ["step"]},
   ...         "mapping": {"calendar": "365_day"},
   ...     },
   ... )

See `xnetcdf.Dataset` for all of the options.

Using `gribfive` directly
-------------------------

The conversion of GRIB to a netCDFpview is provided by the internal
`xnetcdf.gribfive` package (which calls `earthkit.data`), whose
`xnetcdf.gribfive.File` class has the same read-only API as
`pyfive.File` and `umfive.File`. It can be used on its own, without
`xnetcdf.Dataset`, and takes the ``earthkit_options`` sections as
keyword arguments:

.. code-block:: python

   >>> f = xnetcdf.gribfive.File(
   ...     "era5.grib", mapping={"calendar": "365_day"}
   ... )
   >>> f["t"].shape

Unstructured grids
------------------

A GRIB message on an unstructured grid does not contain the cell
centres, only the identifier of the grid (``uuidOfHGrid``).
`earthkit` can find the centre latitudes and longitudes of the ICON-DWD,
ICON-CH, ICON-MPIM, FESOM and ORCA grids by looking up that identifier
in its registry of grids, and downloading the grid's centres from ECMWF
the first time that they are needed. Only ICON is currently supported by
`xnetcdf`. The data are assumed to be at the cell centres (not the
edges or vertices), because the GRIB message does not say where on the
mesh they are, and `earthkit` only knows the cell centres of ICON
grids. The registry has the cell centres only: the cell vertices,
which a UGRID mesh topology needs, are only in the ICON horizontal grid
file for that ``uuidOfHGrid``, which has to be provided with the
``unstructured_grid_file`` mapping option:

.. code-block:: python

   >>> nc = xnetcdf.Dataset(
   ...     "icon.grib2",
   ...     earthkit_options={
   ...         "mapping": {
   ...             "unstructured_grid_file": "icon_grid_0026_R03B07_G.nc"
   ...         }
   ...     },
   ... )

The data then have ``mesh`` and ``location="face"`` attributes, and a
``mesh`` topology variable defines the nodes and the connectivity of
each cell. The grid file is checked against the GRIB's ``uuidOfHGrid``.

Without the grid file a warning is issued, and the data have only the
cell centre latitudes and longitudes. That is enough for many
purposes, such as taking a maximum, but not for anything that needs
the cells or their neighbours, such as area weighting. The
connectivity is not guessed.

Limitations
-----------

* GRIB1 is supported on a best-effort basis, since it has less
  metadata to build CF from.

* A soil layer whose message has no lower bound (``bottomLevel``
  missing) gets no depth coordinate or bounds, and its variable has
  no depth in its ``coordinates`` attribute. This happens in GRIB1
  ECMWF data for the deepest layer (e.g. 100-289 cm), whose bound
  does not fit in GRIB1. It is deliberate: a CF coordinate variable
  can not contain missing values.

* Unstructured grids other than ICON (such as FESOM or ORCA) get the
  cell centre latitudes and longitudes that `earthkit` finds, but no
  mesh topology. For ICON, the data are assumed to be at the cell
  centres (not the edges or vertices of the mesh), and only the face
  to node connectivity is created. `earthkit` also provides mesh
  connectivity for FESOM grids, but this is not used.

* The reduced Gaussian structure of the grid is not described, because
  it awaits CF-1.14. Reduced Gaussian data have only the latitudes and
  longitudes that `earthkit` computes, on a single ``values``
  dimension. Reduced rotated Gaussian data also get a
  ``rotated_latitude_longitude`` grid mapping, which records the
  rotation but not the Gaussian structure (CF has no combined grid
  mapping).
