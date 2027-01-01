# The version comes from setuptools-scm, run within the project() call, which must come
# first. Its command line, run in the source directory (where meson runs run_command()
# for this file), reads [tool.setuptools_scm] in pyproject.toml, which get_version()
# would ignore. So a source tree without git data, such as the output of git archive
# or GitHub's source archive, gets its version from the directory name (21cmFAST-X.Y.Z)
# or else the fallback version 0.0.0, as with the setuptools build; an sdist carries its
# version in PKG-INFO. (setuptools-scm 8.1 finds the fallback only when run from the
# source directory without --root or --config, so neither is passed.)
# The interpreter is looked up as 'python' first: meson-python names the interpreter that
# is running the build as 'python' in its native file, and that interpreter is the one
# with setuptools-scm installed. 'python3' first would take whichever python3 is first on
# PATH, which upstream's macOS Homebrew jobs make Apple's own Python.
project('21cmFAST', ['c', 'cpp'],
   version : run_command(find_program('python', 'python3'), '-m', 'setuptools_scm',
                         check: true).stdout().strip(),
   # the oldest meson that meson-python 0.18 (pyproject.toml) accepts on Python 3.12
   meson_version : '>= 1.2.3',
   # nanobind and robin-map always come from the pinned wraps in subprojects/, never
   # from copies that happen to be installed, so that every build compiles the same
   # binding library and the licence files named in pyproject.toml are always there.
   default_options : ['cpp_std=c++17', 'force_fallback_for=nanobind,tsl-robin-map'],
)

# The C code and the C++ binding (_wrapper.cpp) are linked into one module by the C++
# compiler, and the C code uses OpenMP. Code compiled by clang calls LLVM's OpenMP runtime
# (libomp), which g++ does not link, so clang with g++ builds a module that fails at
# import with undefined symbols such as __kmpc_for_static_init_8. Meson takes the C++
# compiler from CXX (default c++), never from CC, so CC=clang alone gives clang and g++
# on most Linux systems: stop here with a clear message instead.
# The opposite pair, gcc with clang++, is allowed with a warning: the runtime that
# clang++ links also serves code compiled by gcc. It is the pair that CC=gcc gives in a
# conda environment on macOS, where conda supplies gcc but g++ is Apple's clang.
cc = meson.get_compiler('c')
cxx = meson.get_compiler('cpp')
if cc.get_id() != cxx.get_id()
  if cc.get_id() == 'gcc' and cxx.get_id() == 'clang'
    warning('The C compiler is gcc ' + cc.version() + ' but the C++ compiler is clang '
            + cxx.version() + '. This pair can work, because clang links an OpenMP runtime '
            + 'that also serves code compiled by gcc. If the module fails to build or to '
            + 'import, set CC and CXX to compilers of the same family.')
  else
    error('The C compiler is ' + cc.get_id() + ' ' + cc.version() + ' but the C++ compiler is '
          + cxx.get_id() + ' ' + cxx.version() + '. 21cmFAST needs a C and a C++ compiler of '
          + 'the same family: set CXX to match CC, for example CC=gcc CXX=g++ or '
          + 'CC=clang CXX=clang++.')
  endif
elif cc.version() != cxx.version()
  warning('The C compiler (' + cc.get_id() + ' ' + cc.version() + ') and the C++ compiler ('
          + cxx.get_id() + ' ' + cxx.version() + ') are different versions. If the module '
          + 'fails to import, set CC and CXX to compilers of the same version.')
endif

# DEBUG set to any value, as with the earlier setuptools build, asks for a debug build
# (-O0 -g, and log level DEBUG unless LOG_LEVEL is set). It is read here and used in
# src/py21cmfast/src/meson.build.
py21c_debug_flag = run_command('printenv', 'DEBUG', check: false).returncode() == 0

py = import('python').find_installation(pure: false)

subdir('src')
