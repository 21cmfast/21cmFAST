# The version comes from setuptools-scm, run within the project() call, which must come
# first. Its command line, run in the source directory (where meson runs run_command()
# for this file), reads [tool.setuptools_scm] in pyproject.toml, which get_version()
# would ignore. So a source tree without git data, such as the output of git archive
# or GitHub's source archive, gets its version from the directory name (21cmFAST-X.Y.Z)
# or else the fallback version 0.0.0, as with the setuptools build; an sdist carries its
# version in PKG-INFO. (setuptools-scm 8.1 finds the fallback only when run from the
# source directory without --root or --config, so neither is passed.)
project('21cmFAST', ['c', 'cpp'],
   version : run_command(find_program('python3', 'python'), '-m', 'setuptools_scm',
                         check: true).stdout().strip(),
   # meson.options, which holds the log_level option, needs meson 1.1
   meson_version : '>= 1.1',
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

# ==============================================================================
# Environment Variable Handling
# ==============================================================================
# DEBUG and PY21C_OPT_LEVEL are read here and passed to src/py21cmfast/src/meson.build
# through variables

# DEBUG set to any value, as with the earlier setuptools build, asks for a debug build
# (-O0 -g, and log level DEBUG unless LOG_LEVEL is set)
py21c_debug_flag = run_command('printenv', 'DEBUG', check: false).returncode() == 0

# PY21C_OPT_LEVEL: standard (default), debug, release, fast
#   standard: -Ofast, as the earlier setuptools/CFFI build compiled for every user
#   debug:    -O0 -g
#   release:  -O3 without fast maths
#   fast:     -O3 -march=native -ffast-math -flto (this machine only)
env_py21c_opt_level = run_command('printenv', 'PY21C_OPT_LEVEL', check: false).stdout().strip()
if env_py21c_opt_level == ''
    py21c_opt_level = 'standard'
else
    py21c_opt_level = env_py21c_opt_level
endif
if py21c_opt_level not in ['standard', 'debug', 'release', 'fast']
    error('PY21C_OPT_LEVEL must be standard, debug, release or fast, not ' + py21c_opt_level)
endif

# DEBUG overrides PY21C_OPT_LEVEL
if py21c_debug_flag
    if py21c_opt_level != 'debug' and py21c_opt_level != 'release'
        warning('A debug build (DEBUG is set) overrides PY21C_OPT_LEVEL=' + py21c_opt_level)
    endif
    py21c_opt_level = 'debug'
endif

message('Optimization level: ' + py21c_opt_level)

py = import('python').find_installation(pure: false)

subdir('src')
