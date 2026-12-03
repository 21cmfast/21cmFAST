
Install as a Developer
======================

First clone the repository from GitHub::

    git clone git@github.com:21cmfast/21cmFAST.git
    cd 21cmFAST

``21cmFAST`` is built with ``meson-python``. An editable install keeps the compiled code
in a build directory inside the repository (``build/cp312`` for Python 3.12, for
example), and rebuilds it whenever ``py21cmfast`` is imported after a change, with the
``meson`` and ``ninja`` that made the first build. These must stay installed in your
environment, so first install the build requirements, and then install ``21cmFAST`` in
"editable" or "development" mode without build isolation, with a choice of package
manager:

.. tab-set::

    .. tab-item:: uv (rec. for linux)
        :sync: uv

        .. code-block:: bash

            uv pip install meson-python meson ninja nanobind setuptools-scm
            [COMPILE OPTIONS] uv pip install --no-build-isolation -e ".[dev]"

    .. tab-item:: conda/pip
        :sync: conda

        .. code-block:: bash

            pip install meson-python meson ninja nanobind setuptools-scm
            [COMPILE OPTIONS] pip install --no-build-isolation -e ".[dev]"

Without ``--no-build-isolation``, the build requirements are installed in a temporary
environment that is deleted once the install is done, and the first rebuild then fails
when ``py21cmfast`` is imported. The compile options (see
:ref:`installation:Installation`) take effect when the build directory is set up: to
change them, delete the ``build`` directory and install again. Do the same after
switching to a branch without a ``meson.build`` file, such as ``release-v4.3.x``, which
still builds with setuptools and CFFI.

The ``[dev]`` "extra" here installs all development dependencies. You can instead use
``[tests]`` if you only want dependencies for testing, or ``[docs]`` to be able to
compile the documentation.

Finally, install pre-commit hooks to ensure code quality::

    pre-commit install
