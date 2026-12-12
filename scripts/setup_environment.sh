#!/usr/bin/env bash
# Create the self-contained Geant4 11.4.3 + ROOT 6.36 toolchain used by the
# build. Installs micromamba (when missing) and a conda-forge environment at
# $TAO_ENV_PREFIX (default: ~/opt/tao-env). The two physics packages are pinned
# to the versions named in the README; the compiler is the matching conda-forge
# GCC generation.
set -euo pipefail

env_prefix=${TAO_ENV_PREFIX:-${HOME}/opt/tao-env}
mamba=${MAMBA_EXE:-${HOME}/.local/bin/micromamba}
root_prefix=${MAMBA_ROOT_PREFIX:-${HOME}/opt/mamba-root}

if [[ ! -x $mamba ]]; then
    printf 'Installing micromamba to %s\n' "$mamba"
    mkdir -p "$(dirname "$mamba")" "$root_prefix"
    tmp=$(mktemp -d)
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest -o "$tmp/micromamba.tar.bz2"
    tar -x -f "$tmp/micromamba.tar.bz2" -C "$tmp" bin/micromamba
    install -m 755 "$tmp/bin/micromamba" "$mamba"
    rm -rf "$tmp"
fi

export MAMBA_ROOT_PREFIX="$root_prefix"
action=create
[[ -d $env_prefix ]] && action=install
"$mamba" "$action" -y -p "$env_prefix" -c conda-forge --strict-channel-priority \
    geant4=11.4.3 \
    root=6.36.10 \
    gxx_linux-64 \
    expat \
    cmake \
    ninja \
    make \
    python=3.12 \
    numpy \
    scipy \
    matplotlib \
    uproot

printf '\nEnvironment ready: %s\n' "$env_prefix"
printf 'Build with: bash scripts/with_environment.sh cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release\n'
