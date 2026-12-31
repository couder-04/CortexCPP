#!/usr/bin/env bash
# Builds the library, then builds and runs every test that has code in it.
# Usage: tests/run_all.sh   (set CXX to pick a compiler)
set -euo pipefail
cd "$(dirname "$0")/.."
export CXX="${CXX:-c++}" OUT="${OUT:-build/tests}"
export FLAGS="${CXXFLAGS:--std=c++17 -O1} -Iinclude"
mkdir -p "$OUT/obj"

compile() { $CXX $FLAGS -c "$1" -o "$OUT/obj/$(echo "$1" | tr / _).o"; }
run() {
  local name log
  name="$(basename "$1" .cpp)"; log="$OUT/$name.log"
  if [ ! -s "$1" ]; then echo "skip  $name (empty file)"; return 0; fi
  if ! $CXX $FLAGS "$1" "$OUT"/obj/*.o -o "$OUT/$name" 2>"$log"; then echo "FAIL  $name (build)"; cat "$log"; return 1; fi
  if (cd "$OUT" && "./$name" </dev/null) >"$log" 2>&1 && ! grep -q '\bFAIL\b' "$log"; then echo "ok    $name"; else echo "FAIL  $name"; tail -20 "$log"; return 1; fi
}
export -f compile run

JOBS="$(getconf _NPROCESSORS_ONLN)"
find src -name '*.cpp' -size +0 -print0 | xargs -0 -P "$JOBS" -I{} bash -c 'compile "$1"' _ {}
find tests -maxdepth 1 -name '*.cpp' -print0 | sort -z | xargs -0 -P "$JOBS" -I{} bash -c 'run "$1"' _ {}
echo "All tests passed."
