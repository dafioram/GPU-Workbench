#!/usr/bin/env bash
# Check the executables themselves, rather than inferring their ABI from the
# host runner label. Debian 12 provides glibc 2.36.
set -euo pipefail
export LC_ALL=C

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 BINARY [BINARY ...]" >&2
  exit 2
fi

limit=2.36
versions=$(mktemp)
trap 'rm -f "$versions"' EXIT

for binary in "$@"; do
  readelf --version-info --wide "$binary" > "$versions"
  highest=$(grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' "$versions" |
    sed 's/^GLIBC_//' | sort -Vu | tail -n 1) || {
      echo "$binary: cannot determine required GLIBC versions" >&2
      exit 1
    }
  if [ -z "$highest" ]; then
    echo "$binary: no GLIBC version requirements found" >&2
    exit 1
  fi
  if [ "$(printf '%s\n' "$limit" "$highest" | sort -V | tail -n 1)" != "$limit" ]; then
    echo "$binary: requires GLIBC_$highest, newer than the GLIBC_$limit baseline" >&2
    exit 1
  fi
  echo "$binary: maximum required GLIBC_$highest (baseline GLIBC_$limit)"
done
