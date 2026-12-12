#!/usr/bin/env bash
# Execute a command with a matching local Geant4/ROOT/GCC environment.
#
# Two layouts are supported:
#   1. The self-contained conda-forge environment created by
#      scripts/setup_environment.sh (default prefix ~/opt/tao-env).
#   2. Explicit prefixes for native GCC, Geant4 and ROOT installations.
# Select one explicitly with TAO_ENV_PREFIX (conda) or TAO_G4_PREFIX /
# TAO_ROOT_PREFIX / TAO_GCC_PREFIX (native installations).
set -euo pipefail

if (( $# == 0 )); then
    printf 'Usage: bash %s COMMAND [ARG ...]\n' "$0" >&2
    exit 2
fi

use_conda=0
if [[ -n ${TAO_ENV_PREFIX:-} ]]; then
    use_conda=1
elif [[ -n ${TAO_GCC_PREFIX:-} || -n ${TAO_G4_PREFIX:-} || -n ${TAO_ROOT_PREFIX:-} ]]; then
    use_conda=0
elif [[ -x ${HOME}/opt/tao-env/bin/x86_64-conda-linux-gnu-c++ ]]; then
    use_conda=1
else
    printf 'No Geant4/ROOT toolchain found.\n' >&2
    printf 'Run scripts/setup_environment.sh or set the native installation prefixes.\n' >&2
    exit 1
fi

if (( use_conda )); then
    root_prefix=${TAO_ENV_PREFIX:-${HOME}/opt/tao-env}
    g4_prefix=$root_prefix
    gcc_prefix=$root_prefix
    root_gcc_prefix=$root_prefix
    compiler=${TAO_CXX:-$gcc_prefix/bin/x86_64-conda-linux-gnu-c++}
    c_compiler=${TAO_CC:-$gcc_prefix/bin/x86_64-conda-linux-gnu-gcc}
    export CONDA_PREFIX="$root_prefix"
else
    gcc_prefix=${TAO_GCC_PREFIX:?set the GCC installation prefix}
    g4_prefix=${TAO_G4_PREFIX:?set the Geant4 installation prefix}
    root_prefix=${TAO_ROOT_PREFIX:?set the ROOT installation prefix}
    root_gcc_prefix=${TAO_ROOT_GCC_PREFIX:-$gcc_prefix}
    compiler=${TAO_CXX:-$gcc_prefix/bin/g++}
    c_compiler=${TAO_CC:-$gcc_prefix/bin/gcc}
fi

for executable in "$compiler" "$c_compiler" "$g4_prefix/bin/geant4-config" "$root_prefix/bin/root-config"; do
    if [[ ! -x $executable ]]; then
        printf 'Required executable not found: %s\n' "$executable" >&2
        exit 1
    fi
done

export CC="$c_compiler" CXX="$compiler"
export ROOTSYS="$root_prefix"
export Geant4_DIR="$g4_prefix/lib/cmake/Geant4"
export ROOT_DIR="$root_prefix/cmake"
export GEANT4_DATA_DIR="$g4_prefix/share/Geant4/data"
# Keep the selected GCC runtime ahead of the system libstdc++.
export PATH="$gcc_prefix/bin:$root_prefix/bin:$g4_prefix/bin:$root_gcc_prefix/bin:$PATH"
export LD_LIBRARY_PATH="$gcc_prefix/lib64:$root_prefix/lib:$g4_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CMAKE_PREFIX_PATH="$root_prefix:$g4_prefix${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"

# Do not depend on interactive shell startup or silently inherit old G4 data.
datasets=$("$g4_prefix/bin/geant4-config" --datasets)
if [[ -z $datasets ]]; then
    printf 'Geant4 did not report any dataset locations.\n' >&2
    exit 1
fi
while read -r dataset variable directory; do
    # conda-forge relocates the data directories without the "G4" prefix
    # (G4NDL4.7.1 -> NDL4.7.1); accept that layout when present.
    if [[ ! -d $directory ]]; then
        alternative="${directory%/*}/${directory##*/G4}"
        if [[ -d $alternative ]]; then
            directory=$alternative
        fi
    fi
    if [[ ! -d $directory ]]; then
        printf 'Missing Geant4 dataset %s: %s\n' "$dataset" "$directory" >&2
        exit 1
    fi
    export "$variable=$directory"
done <<< "$datasets"

if [[ $1 == --check ]]; then
    "$compiler" --version
    "$root_prefix/bin/root-config" --version --cxx --cflags
    "$g4_prefix/bin/geant4-config" --version --features
    printf 'ROOT_DIR=%s\nGeant4_DIR=%s\nGEANT4_DATA_DIR=%s\n' "$ROOT_DIR" "$Geant4_DIR" "$GEANT4_DATA_DIR"
    exit 0
fi

exec "$@"
