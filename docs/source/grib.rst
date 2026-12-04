.. _GRIB:

GRIB datasets
=============

GRIB edition 1 and 2 datasets are read with the ``grfive`` backend,
which uses the `grfive <https://github.com/NCAS-CMS/grfive>`_
library. The fields of the GRIB dataset are combined into N-d
variables and described with CF metadata, so that the result is a
netCDF-view of the GRIB.

Nothing needs to be specified to open a GRIB dataset, since the
backends that can't read it will fail and `grfive` will then be
tried. To skip the other backends, use ``backend='grfive'`` as an
option to `xnetcdf.Dataset`.

Options
-------

Options for reading GRIB are provided with the ``grfive_options``
parameter of `xnetcdf.Dataset`, and are passed unchanged as keyword
arguments to `grfive.File`. They are in separate sections for
`earthkit.data.from_source` (``'from_source_options'``), for the
`earthkit.data` xarray engine profile that decides which GRIB keys
define the dimensions (``'profile_options'``), and for the mapping to
CF (``'mapping'``). For example:

.. code-block:: python

   >>> nc = xnetcdf.Dataset(
   ...     "era5.grib",
   ...     grfive_options={
   ...         "profile_options": {"name": "mars", "extra_dims": ["step"]},
   ...         "mapping": {"calendar": "365_day"},
   ...     },
   ... )

See `xnetcdf.Dataset` for all of the options.

Using `grfive` directly
-----------------------

A `grfive.File` has the same read-only API as `pyfive.File` and
`umfive.File`, so it can be used on its own, without
`xnetcdf.Dataset`, and takes the ``grfive_options`` sections as
keyword arguments. It can also be passed to `xnetcdf.Dataset`:

.. code-block:: python

   >>> import grfive
   >>> f = grfive.File("era5.grib", mapping={"calendar": "365_day"})
   >>> f["t"].shape
   >>> nc = xnetcdf.Dataset(f)

Details of how the GRIB metadata are mapped to CF, how unstructured
grids are described, and the limitations of the conversion, are in
the documentation of `grfive`.
