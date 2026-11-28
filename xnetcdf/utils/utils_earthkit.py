"""Utilities for the `earthkit` backend."""

from .utils_general import get_dataset_name_and_protocol, get_library


def earthkit_read(dataset, options):
    """Read a dataset with `earthkit`.

    :Parameters:

        dataset:
            The definition of the dataset to be read. One of:

            * string-like (such as `str` or `pathlib.Path`)
            * file-like (such as `io.BufferedReader` or the result
                         of an `fsspec` file system open)

             An exception is raised if the *dataset* can't be
             interpreted.

        options: `dict`
            The ``earthkit_options`` of `xnetcdf.Dataset`, which are
            passed unchanged as keyword arguments to `gribfive.File`.

    :Returns:

        (`gribfive.File`, `dict`, library)
            The opened dataset, the dataset's global attributes, and
            the `earthkit.data` library itself.

    """
    import earthkit.data as ekd

    from .gribfive import File

    # The options are passed unchanged to gribfive.File, which
    # validates them
    kwargs = dict(options or {})

    dataset_name = ""
    protocol = -1

    if isinstance(dataset, ekd.FieldList):
        nc = File(dataset, **kwargs)
        # A subclass of FieldList may be provided by another library
        if type(dataset).__module__.startswith("earthkit.data"):
            library = ekd
        else:
            library = get_library(dataset)
        # Not all field lists have a file name
        dataset_name = getattr(dataset, "path", None) or ""
        owns_accessor = False

        # Attempt to get the dataset name and file system protocol
        try:
            # fsspec file-like
            dataset_name = dataset._fh.path
        except AttributeError:
            try:
                # BinaryIO
                dataset_name = dataset._fh.name
            except AttributeError:
                pass
            else:
                # BinaryIO
                protocol = "file"
        else:
            try:
                # fsspec file-like
                protocol = dataset._fh.fs.protocol
            except AttributeError:
                pass

        if not dataset_name:
            dataset_name = "<earthkit-like>"

    else:
        dataset, dataset_name, protocol = get_dataset_name_and_protocol(
            dataset
        )
        nc = File(dataset, **kwargs)

        library = ekd
        owns_accessor = True

    return {
        "dataset_name": dataset_name,
        "protocol": protocol,
        "nc": nc,
        "attrs": nc.attrs,
        "backend_api": "pyfive",
        "library": library,
        "owns_accessor": owns_accessor,
    }
