#!/usr/bin/env bash
# Stage a private, revision-checked copy. Nothing outside the build tree is patched.
set -euo pipefail
dest=$1
vrev=d19e3c4998f36150ee1f793cebb4aa4c8249871f
krev=62d2b6c879b74b6ae7bd06eb3e5e80139c4708e6
if [[ -f "$dest/.deltaf-sources" ]];then
  [[ "$(cat "$dest/.deltaf-sources")" == "$vrev $krev" ]] || { echo "Stale dependencies under $dest" >&2; exit 1; }
  exit 0
fi
[[ ! -e "$dest" ]] || { echo "Refusing to modify an existing checkout at $dest" >&2; exit 1; }
stage=$(mktemp -d "$dest.stage.XXXXXX")
if [[ -n ${VPIC_ARCHIVES:-} ]];then
  # Use local git archives (no prefix on VPIC, one prefix directory on Kokkos).
  file="$VPIC_ARCHIVES/vpic.tar.gz"
  sub="$VPIC_ARCHIVES/kokkos.tgz"
  [[ $(gzip -dc "$file" | git get-tar-commit-id || true) == "$vrev" ]] || { echo 'Wrong VPIC archive revision'; exit 1; }
  [[ $(gzip -dc "$sub" | git get-tar-commit-id || true) == "$krev" ]] || { echo 'Wrong Kokkos archive revision'; exit 1; }
  tar -xzf "$file" -C "$stage"
  mkdir -p "$stage/kokkos"
  tar -xzf "$sub" -C "$stage/kokkos" --strip-components=1
else
  git -C "$stage" init -q
  git -C "$stage" remote add origin https://github.com/lanl/vpic-kokkos.git
  git -C "$stage" fetch --depth 1 origin "$vrev"
  git -C "$stage" checkout --detach "$vrev"
  git -C "$stage" submodule update --init --depth 1 kokkos
  [[ $(git -C "$stage/kokkos" rev-parse HEAD) == "$krev" ]]
fi
test -f "$stage/src/species_advance/standard/advance_p.cc"
test -f "$stage/kokkos/CMakeLists.txt"
printf '\ninclude("${DELTAF_ROOT}/scripts/targets.cmake")\n' >> "$stage/CMakeLists.txt"
echo "$vrev $krev" > "$stage/.deltaf-sources"
mv "$stage" "$dest"
