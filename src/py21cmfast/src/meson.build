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
omp = dependency('openmp', required: false)
if not omp.found()
  # Apple clang does not expose OpenMP via `dependency('openmp')`, even when
  # libomp is available from conda (llvm-openmp) or Homebrew. Fall back to
  # locating libomp directly and wiring it up with `-Xpreprocessor -fopenmp`.
  conda_prefix_omp = run_command('sh', '-c', 'printf %s "$CONDA_PREFIX"',
                                 check: false).stdout()
  fs = import('fs')
  omp_search_paths = []
  foreach path : ['/usr/lib', '/usr/local/lib', '/opt/homebrew/lib']
    if fs.is_dir(path)
      omp_search_paths += path
    endif
  endforeach
  omp_include_dirs = []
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
  gsl = dependency('gsl')
endif
nanobind = dependency('nanobind', static: true)

# FFTW single-precision with threading support.
# Try pkg-config first, then cc.find_library with manual search paths.
# Conda-forge fftw ships fftw3f.pc but often omits fftw3f_threads.pc;
# it provides fftw3f_omp instead (OpenMP threading).
if env_fftw_lib != ''
  message('FFTW from FFTW_LIB=' + env_fftw_lib + (env_fftw_inc != '' ? ' and FFTW_INC=' + env_fftw_inc : ''))
  fftw = cc.find_library('fftw3f', dirs: [env_fftw_lib], required: true)
  fftw_threads = cc.find_library('fftw3f_threads', dirs: [env_fftw_lib], required: false)
  if not fftw_threads.found()
    fftw_threads = cc.find_library('fftw3f_omp', dirs: [env_fftw_lib], required: true)
  endif
else
  fftw = dependency('fftw3f', required: false)
  fftw_threads = dependency('fftw3f_threads', required: false)
endif
if not fftw_threads.found()
    fftw_threads = dependency('fftw3f_omp', required: false)
endif
if not fftw.found() or not fftw_threads.found()
    search_paths = ['/usr/lib', '/usr/local/lib', '/opt/homebrew/lib']
    conda_prefix = run_command('sh', '-c', 'printf %s "$CONDA_PREFIX"',
                               check: false).stdout()
    if conda_prefix != ''
        search_paths += conda_prefix + '/lib'
    endif
    fftw3f_libdir = run_command('pkg-config', '--variable=libdir', 'fftw3f',
                                check: false).stdout().strip()
    if fftw3f_libdir != ''
        search_paths += fftw3f_libdir
    endif
    if not fftw.found()
        fftw = cc.find_library('fftw3f', required: true, dirs: search_paths)
    endif
    if not fftw_threads.found()
        fftw_threads = cc.find_library('fftw3f_threads', required: false, dirs: search_paths)
        if not fftw_threads.found()
            fftw_threads = cc.find_library('fftw3f_omp', required: true, dirs: search_paths)
        endif
    endif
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

# Apply optimization level
if py21c_opt_level == 'debug'
    message('Applying debug optimization flags: -O0 -g')
    add_project_arguments('-O0', '-g', language: ['c', 'cpp'])
elif py21c_opt_level == 'fast'
    message('Applying fast optimization flags: -O3 -march=native -ffast-math -flto')
    add_project_arguments('-O3', '-march=native', '-ffast-math', '-flto', language: ['c', 'cpp'])
    add_project_link_arguments('-flto', language: ['c', 'cpp'])
elif py21c_opt_level == 'release'
    message('Applying release optimization flags: -O3')
    add_project_arguments('-O3', language: ['c', 'cpp'])
else
    # 'standard' is the default: the flags of the earlier setuptools/CFFI build
    message('Applying standard optimization flags: -Ofast')
    add_project_arguments('-Ofast', language: ['c', 'cpp'])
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

# Define the Python extension module
py.extension_module(
  'c_21cmfast',
  all_source_files,
  dependencies: deps,
  install: true,
  subdir:'py21cmfast',
)
