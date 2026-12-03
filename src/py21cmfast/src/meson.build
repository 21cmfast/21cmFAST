# Define the C source files
c_source_files = files([
  'BrightnessTemperatureBox.c',
  'Constants.c',
  'EmissivityFields.c',
  'HaloCatalog.c',
  'InitialConditions.c',
  'InputParameters.c',
  'IonisationBox.c',
  'LuminosityFunction.c',
  'PerturbedField.c',
  'PerturbedHaloCatalog.c',
  'RadiationFields.c',
  'RadiationFieldsSetup.c',
  'SpinTemperatureBox.c',
  'Stochasticity.c',
  'bubble_helper_progs.c',
  'cosmology.c',
  'debugging.c',
  'dft.c',
  'elec_interp.c',
  'filtering.c',
  'heating_helper_progs.c',
  'hmf.c',
  'indexing.c',
  'integral_wrappers.c',
  'interp_tables.c',
  'interpolation.c',
  'photoncons.c',
  'recombinations.c',
  'rng.c',
  'scaling_relations.c',
  'thermochem.c',
  'map_mass.c',
])

cpp_source_files = files(['_wrapper.cpp'])

# Define the 21cmFast dependencies
cc = meson.get_compiler('c')
fs = import('fs')

# OMP_INC and OMP_LIB name the directories of the OpenMP runtime's header (omp.h) and
# library (libomp) for a compiler that does not find them by itself, such as Ubuntu's
# clang with libomp in /usr/lib/llvm-<version>/lib, or Homebrew's libomp, which is not
# linked into Homebrew's prefix. They go on the search paths as in the CFFI build, but
# only for compilers other than GCC: GCC always uses its own omp.h and libgomp, and
# putting LLVM's omp.h in front of GCC's, as the CFFI build did, could only do harm.
env_omp_inc = run_command('printenv', 'OMP_INC', check: false).stdout().strip()
env_omp_lib = run_command('printenv', 'OMP_LIB', check: false).stdout().strip()
omp_env_inc_dirs = []
omp_env_lib_dirs = []
if cc.get_id() == 'gcc'
  if env_omp_inc != '' or env_omp_lib != ''
    message('OMP_INC and OMP_LIB are not used with gcc, which has its own OpenMP runtime')
  endif
else
  if env_omp_inc != ''
    if fs.is_dir(env_omp_inc)
      omp_env_inc_dirs += env_omp_inc
      message('OpenMP header search path from OMP_INC=' + env_omp_inc)
    else
      warning('OMP_INC=' + env_omp_inc + ' is not a directory, so it is not used')
    endif
  endif
  if env_omp_lib != ''
    if fs.is_dir(env_omp_lib)
      omp_env_lib_dirs += env_omp_lib
      message('OpenMP library search path from OMP_LIB=' + env_omp_lib)
    else
      warning('OMP_LIB=' + env_omp_lib + ' is not a directory, so it is not used')
    endif
  endif
endif

omp = dependency('openmp', required: false)
if omp.found()
  if omp_env_inc_dirs.length() > 0 or omp_env_lib_dirs.length() > 0
    omp_env_link_args = []
    foreach path : omp_env_lib_dirs
      omp_env_link_args += '-L' + path
    endforeach
    if omp_env_inc_dirs.length() > 0
      omp = declare_dependency(
        dependencies: [omp],
        include_directories: include_directories(omp_env_inc_dirs, is_system: true),
        link_args: omp_env_link_args,
      )
    else
      omp = declare_dependency(dependencies: [omp], link_args: omp_env_link_args)
    endif
  endif
else
  # Apple clang does not expose OpenMP via `dependency('openmp')`, even when
  # libomp is available from conda (llvm-openmp) or Homebrew. Fall back to
  # locating libomp directly and wiring it up with `-Xpreprocessor -fopenmp`,
  # looking first in OMP_LIB and OMP_INC.
  conda_prefix_omp = run_command('sh', '-c', 'printf %s "$CONDA_PREFIX"',
                                 check: false).stdout()
  omp_search_paths = omp_env_lib_dirs
  foreach path : ['/usr/lib', '/usr/local/lib', '/opt/homebrew/lib']
    if fs.is_dir(path)
      omp_search_paths += path
    endif
  endforeach
  omp_include_dirs = omp_env_inc_dirs
  foreach path : ['/usr/local/include', '/opt/homebrew/include']
    if fs.is_dir(path)
      omp_include_dirs += path
    endif
  endforeach
  if conda_prefix_omp != ''
    if fs.is_dir(conda_prefix_omp + '/lib')
      omp_search_paths += conda_prefix_omp + '/lib'
    endif
    if fs.is_dir(conda_prefix_omp + '/include')
      omp_include_dirs += conda_prefix_omp + '/include'
    endif
  endif
  libomp = cc.find_library('omp', dirs: omp_search_paths, required: true)
  if omp_include_dirs.length() > 0
    omp = declare_dependency(
      compile_args: ['-Xpreprocessor', '-fopenmp'],
      dependencies: [libomp],
      include_directories: include_directories(omp_include_dirs, is_system: true),
    )
  else
    omp = declare_dependency(
      compile_args: ['-Xpreprocessor', '-fopenmp'],
      dependencies: [libomp],
    )
  endif
endif
# Library locations may be given explicitly, as upstream's CI does on macOS with
# Homebrew (GSL_INC, GSL_LIB, FFTW_INC, FFTW_LIB, as the CFFI build read them).
# When GSL_LIB is set it wins over pkg-config; FFTW_LIB is searched first.
# These four and OMP_INC and OMP_LIB (above) are the only variables read: the CFFI
# build's habit of adding every variable whose name contains "inc" or "lib" to the
# search paths is not carried over, since it picks up unrelated variables (such as
# LD_LIBRARY_PATH, a list) and meson rejects missing include directories.
env_gsl_inc = run_command('printenv', 'GSL_INC', check: false).stdout().strip()
env_gsl_lib = run_command('printenv', 'GSL_LIB', check: false).stdout().strip()
env_fftw_inc = run_command('printenv', 'FFTW_INC', check: false).stdout().strip()
env_fftw_lib = run_command('printenv', 'FFTW_LIB', check: false).stdout().strip()
if env_gsl_lib != ''
  message('GSL from GSL_LIB=' + env_gsl_lib + (env_gsl_inc != '' ? ' and GSL_INC=' + env_gsl_inc : ''))
  gsl_inc = []
  if env_gsl_inc != ''
    gsl_inc = include_directories(env_gsl_inc, is_system: true)
  endif
  gsl = declare_dependency(
    dependencies: [cc.find_library('gsl', dirs: [env_gsl_lib], required: true),
                   cc.find_library('gslcblas', dirs: [env_gsl_lib], required: true)],
    include_directories: gsl_inc,
  )
else
  if env_gsl_inc != ''
    warning('GSL_INC is used only together with GSL_LIB; without GSL_LIB, GSL is found with pkg-config')
  endif
  gsl = dependency('gsl')
endif
# nanobind's wrap gives the module linker flags that strip it of its symbols (-Wl,-s,
# or -Wl,-x -Wl,-S on macOS) unless meson's debug option is on, and meson-python always
# configures a release build. The setuptools build never stripped, and a stripped
# module is of no use to gdb, valgrind or a profiler, whatever DEBUG, PROFILE or
# CFLAGS=-g ask for. So take nanobind as it is, but without those flags. (nanobind_dep
# and dep_link_args are names in the wrap's meson.build: check them when the wrap is
# updated.)
nanobind_proj = subproject('nanobind')
nanobind_link_args = []
foreach arg : nanobind_proj.get_variable('dep_link_args')
  if arg not in ['-Wl,-s', '-Wl,-x', '-Wl,-S']
    nanobind_link_args += arg
  endif
endforeach
nanobind = declare_dependency(
  dependencies: nanobind_proj.get_variable('nanobind_dep').partial_dependency(
    compile_args: true, includes: true, sources: true, links: true),
  link_args: nanobind_link_args,
)

# FFTW in single precision, with threads. The C code calls fftwf_init_threads(), which
# both of FFTW's threading libraries provide. Link the OpenMP one (fftw3f_omp), as the
# CFFI build did, so that FFTW's threads come from OpenMP like the rest of the code, and
# fall back to the POSIX-threads one (fftw3f_threads) only when fftw3f_omp is missing.
# FFTW's own build, and conda-forge's, install fftw3f.pc but no .pc file for either
# threading library, so these are mostly found by name: in FFTW_LIB when it is set, and
# otherwise first beside the fftw3f that pkg-config found, then in the usual places.
if env_fftw_lib != ''
  message('FFTW from FFTW_LIB=' + env_fftw_lib + (env_fftw_inc != '' ? ' and FFTW_INC=' + env_fftw_inc : ''))
  fftw_search_paths = [env_fftw_lib]
  fftw = cc.find_library('fftw3f', dirs: fftw_search_paths, required: true)
else
  fftw = dependency('fftw3f', required: false)
  fftw_search_paths = []
  fftw3f_libdir = run_command('pkg-config', '--variable=libdir', 'fftw3f',
                              check: false).stdout().strip()
  if fftw3f_libdir != ''
    fftw_search_paths += fftw3f_libdir
  endif
  fftw_search_paths += ['/usr/lib', '/usr/local/lib', '/opt/homebrew/lib']
  conda_prefix = run_command('sh', '-c', 'printf %s "$CONDA_PREFIX"',
                             check: false).stdout()
  if conda_prefix != ''
    fftw_search_paths += conda_prefix + '/lib'
  endif
  if not fftw.found()
    fftw = cc.find_library('fftw3f', required: true, dirs: fftw_search_paths)
  endif
endif
fftw_threads = dependency('', required: false)
foreach fftw_threads_name : ['fftw3f_omp', 'fftw3f_threads']
  if not fftw_threads.found()
    if env_fftw_lib == ''
      fftw_threads = dependency(fftw_threads_name, required: false)
    endif
    if not fftw_threads.found()
      fftw_threads = cc.find_library(fftw_threads_name, required: false, dirs: fftw_search_paths)
    endif
    if fftw_threads.found()
      message('FFTW threads from ' + fftw_threads_name)
    endif
  endif
endforeach
if not fftw_threads.found()
  error('Neither of FFTW\'s threading libraries (fftw3f_omp, fftw3f_threads) was found: '
        + 'build FFTW with --enable-float and --enable-openmp, or give its location with FFTW_LIB.')
endif

# Base dependencies (always needed)
deps = [omp, gsl, nanobind, fftw, fftw_threads]
if env_fftw_inc != ''
  deps += declare_dependency(include_directories: include_directories(env_fftw_inc, is_system: true))
endif


# ==============================================================================
# Optimization Flags based on PY21C_* environment variables
# ==============================================================================
# py21c_opt_level, py21c_debug_flag, py21c_pgo_phase
# are set in the root meson.build

# Export all symbols to ensure visibility for profiling
add_project_arguments('-fvisibility=default', language: ['c', 'cpp'])

# Apply optimization level. The flags are given to the extension module itself (its
# c_args, cpp_args and link_args below), which meson places after CFLAGS, CPPFLAGS and
# CXXFLAGS, so that they win over any optimisation flags given there, as they did in the
# CFFI build (whose extra_compile_args came after CFLAGS). Project arguments would come
# before CFLAGS, and CFLAGS=-O2 would then silently replace -Ofast.
opt_args = []
opt_link_args = []
if py21c_opt_level == 'debug'
    message('Applying debug optimization flags: -O0 -g')
    opt_args = ['-O0', '-g']
elif py21c_opt_level == 'fast'
    message('Applying fast optimization flags: -O3 -march=native -ffast-math -flto')
    opt_args = ['-O3', '-march=native', '-ffast-math', '-flto']
    opt_link_args = ['-flto']
elif py21c_opt_level == 'release'
    message('Applying release optimization flags: -O3')
    opt_args = ['-O3']
else
    # 'standard' is the default: the flags of the earlier setuptools/CFFI build
    message('Applying standard optimization flags: -Ofast')
    opt_args = ['-Ofast']
endif

# Apply PGO flags with explicit profile directory
# py21c_pgo_dir is set in root meson.build (default: ./pgo_profiles)
if py21c_pgo_phase == 'generate'
    # Create profile directory if it doesn't exist
    run_command('mkdir', '-p', py21c_pgo_dir, check: false)
    message('Applying PGO generate flags: -fprofile-generate=' + py21c_pgo_dir)
    add_project_arguments('-fprofile-generate=' + py21c_pgo_dir, language: ['c', 'cpp'])
    add_project_link_arguments('-fprofile-generate=' + py21c_pgo_dir, language: ['c', 'cpp'])
elif py21c_pgo_phase == 'use'
    message('Applying PGO use flags: -fprofile-use=' + py21c_pgo_dir + ' -fprofile-correction')
    add_project_arguments('-fprofile-use=' + py21c_pgo_dir, '-fprofile-correction', language: ['c', 'cpp'])
    add_project_link_arguments('-fprofile-use=' + py21c_pgo_dir, language: ['c', 'cpp'])
endif

all_source_files = c_source_files + cpp_source_files

# The C code's log level, as with the earlier setuptools build: LOG_LEVEL may be a
# non-negative integer or a level name in any case; without it the level is DEBUG for
# a debug build and the meson option log_level (ERROR) otherwise.
log_level_map = {
  'NONE': 0,
  'NO_LOG': 0,
  'ERROR': 1,
  'WARNING': 2,
  'INFO': 3,
  'DEBUG': 4,
  'SUPER_DEBUG': 5,
  'ULTRA_DEBUG': 6,
}
env_log_level = run_command('printenv', 'LOG_LEVEL', check: false).stdout().strip()
if env_log_level != ''
  log_level_str = env_log_level
elif py21c_debug_flag
  log_level_str = 'DEBUG'
else
  log_level_str = get_option('log_level')
endif
if log_level_str.to_upper() in log_level_map
  log_level = log_level_map[log_level_str.to_upper()]
elif log_level_str.strip('0123456789') == ''
  log_level = log_level_str.to_int()
else
  error('LOG_LEVEL must be a non-negative integer or one of NONE, ERROR, WARNING, INFO, DEBUG, SUPER_DEBUG, ULTRA_DEBUG, not ' + log_level_str)
endif
message('Selected log level: ' + log_level.to_string())

# PROFILE (any value), as with the earlier setuptools build: link gperftools'
# profiler and tcmalloc, and keep debugging information
if run_command('printenv', 'PROFILE', check: false).returncode() == 0
  message('PROFILE set: linking profiler and tcmalloc, with -g')
  add_project_arguments('-g', language: ['c', 'cpp'])
  deps += [meson.get_compiler('c').find_library('profiler', required: true),
           meson.get_compiler('c').find_library('tcmalloc', required: true)]
endif

add_project_arguments('-DLOG_LEVEL=' + log_level.to_string(), language: 'c')

# Every CPython build has -fno-strict-overflow (or -fwrapv) among the flags that
# setuptools passed on to extension modules, so this code has always been compiled with
# signed integer overflow defined to wrap. meson-python does not pass Python's flags
# on. Keep this one, because it changes what the optimiser may assume.
opt_args += cc.get_supported_arguments('-fno-strict-overflow')

# Define the Python extension module
py.extension_module(
  'c_21cmfast',
  all_source_files,
  dependencies: deps,
  c_args: opt_args,
  cpp_args: opt_args,
  link_args: opt_link_args,
  install: true,
  subdir:'py21cmfast',
)
