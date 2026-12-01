.. _Installation:

Installation
============

The only library needed to import `xnetcdf`, besides Python, is
`numpy` (version 2.0.0 or later). Each of the backend libraries
`pyfive`, `netCDF4`, `zarr`, `umfive`, `scipy`, `earthkit-data`,
`xarray`, and `h5py` is only imported when that backend is used to
read a dataset, so it is not a problem, in general, if a backend
library is not importable it just reduces the size of the pool of
backends that are available for reading a dataset.

Two further libraries are used when reading GRIB datasets with the
`earthkit-data` backend, and are installed with `xnetcdf`: `pyproj`,
which is needed to describe projected grids with CF grid mappings,
and `cftime`, which is needed to encode times in non-default
calendars.

Nonetheless, installing `xnetcdf` also installs all of the backend
libraries, so that any supported format can be read without further
steps. `xnetcdf` can be installed using ``pip`` using the command:

.. code-block:: console

    $ pip install xnetcdf

A ``conda`` package, which also installs all of the backend
libraries, is available from conda-forge:

.. code-block:: console

    $ conda install -c conda-forge xnetcdf

The library can also be imported directly from the `xnetcdf` source
root directory:

.. code-block:: console

    $ cd xnetcdf
    $ pip install -e . 
