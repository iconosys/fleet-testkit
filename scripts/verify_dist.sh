#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf '%s\n' \
    "usage: verify_dist.sh [DIST_DIR]" \
    "Verify the package's release files: one sdist and one pure-Python wheel, an sdist" \
    "holding only source, tests, examples and the open-source files with no private" \
    "content, each file installed alone into a fresh venv importing every module and" \
    "running the example project, and the package suite passing against the wheel." \
    "With no DIST_DIR it builds them first with uv build." >&2
}

package="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

fail() {
  printf 'verify_dist: FAIL: %s\n' "$*" >&2
  exit 1
}

if [[ $# -gt 1 || "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 2
fi

work="$(mktemp -d)"
trap 'rm -r -- "$work"' EXIT

if [[ $# -eq 1 ]]; then
  dist="$(cd "$1" && pwd -P)"
else
  dist="$work/dist"
  uv build --quiet --out-dir "$dist" "$package"
fi

shopt -s nullglob
sdists=("$dist"/*.tar.gz)
wheels=("$dist"/*.whl)
others=()
for path in "$dist"/*; do
  case "$path" in
    *.tar.gz | *.whl) ;;
    *) others+=("$(basename "$path")") ;;
  esac
done
shopt -u nullglob
[[ ${#sdists[@]} -eq 1 ]] || fail "expected one sdist in $dist, found ${#sdists[@]}"
[[ ${#wheels[@]} -eq 1 ]] || fail "expected one wheel in $dist, found ${#wheels[@]}"
[[ ${#others[@]} -eq 0 ]] || fail "unexpected file in $dist: ${others[*]}"
sdist="${sdists[0]}"
wheel="${wheels[0]}"
case "$(basename "$wheel")" in
  *-py3-none-any.whl) ;;
  *) fail "$(basename "$wheel") is not a pure-Python wheel" ;;
esac
printf 'verify_dist: checking %s and %s\n' "$(basename "$sdist")" "$(basename "$wheel")"

mkdir "$work/sdist"
tar -xzf "$sdist" -C "$work/sdist"
roots=("$work/sdist"/*)
[[ ${#roots[@]} -eq 1 && -d "${roots[0]}" ]] || fail "$(basename "$sdist") has no single top directory"
tree="${roots[0]}"

allowed='^(src/fleet_testkit/|tests/|examples/|scripts/|\.github/)'
allowed+='|^(PKG-INFO|pyproject\.toml|pyproject\.toml\.orig|README\.md|LICENSE|CONTRIBUTING\.md|SECURITY\.md|CHANGELOG\.md|pytest\.ini|\.fleet-testkit-baseline\.txt)$'
outside="$(cd "$tree" && find . -type f -o -type l | sed 's|^\./||' | LC_ALL=C sort | { grep -Ev "$allowed" || true; })"
if [[ -n "$outside" ]]; then
  printf 'verify_dist: outside the allowlist:\n%s\n' "$outside" >&2
  fail "$(basename "$sdist") holds files outside the package's source, tests, examples and open-source files"
fi

if ! found="$(python3 -I "$tree/tests/_private_content.py" "$tree")"; then
  printf 'verify_dist: private content:\n%s\n' "$found" >&2
  fail "$(basename "$sdist") holds private content"
fi

check_installed() {
  local label="$1" artifact="$2" venv="$work/venv-$1"
  local interpreter="$venv/bin/python"
  uv venv --quiet "$venv"
  uv pip install --quiet --python "$interpreter" "$artifact"
  env -u PYTHONPATH -u VIRTUAL_ENV "$interpreter" -I - "$venv" <<'EOF' || fail "the $label install does not import every module from the venv"
import importlib
import pkgutil
import sys
from pathlib import Path

import fleet_testkit

venv = Path(sys.argv[1]).resolve()
location = Path(fleet_testkit.__file__).resolve().parent
if not location.is_relative_to(venv):
    sys.exit(f"verify_dist: FAIL: fleet_testkit imported from {location}, not the venv")
for module in pkgutil.walk_packages(fleet_testkit.__path__, "fleet_testkit."):
    importlib.import_module(module.name)
print(f"verify_dist: imported every fleet_testkit module from {location}")
EOF
  local project="$work/example-$label" scratch="$work/scratch-$label"
  mkdir -p "$scratch"
  cp -R "$tree/examples/basic-project" "$project"
  (
    cd "$project"
    env -u PYTHONPATH -u VIRTUAL_ENV \
      FLEET_TESTKIT_SCRATCH_ROOT="$scratch" \
      FLEET_TESTKIT_STATE_DIR="$work/state-$label" \
      BASIC_PROJECT_TMP_RECORD="$project/tmp-path.txt" \
      "$interpreter" -m pytest -q
  ) || fail "the example project failed against the $label install"
  "$interpreter" -I - "$project/tmp-path.txt" "$scratch" <<'EOF' || fail "the example project's run root was not managed by the $label install"
import sys
from pathlib import Path

record, scratch = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
tmp_path = Path(record.read_text(encoding="utf-8")).resolve()
family = scratch / "fleet-testkit-runs"
relative = tmp_path.relative_to(family)
if not relative.parts[0].startswith("run-"):
    sys.exit(f"verify_dist: FAIL: {tmp_path} is not under a run root of {family}")
if (family / relative.parts[0]).exists():
    sys.exit(f"verify_dist: FAIL: the run root {family / relative.parts[0]} outlived the session")
print(f"verify_dist: the example ran under {family / relative.parts[0]} and removed it")
EOF
}

check_installed wheel "$wheel"
check_installed sdist "$sdist"

venv="$work/venv-wheel"
python="$venv/bin/python"
uv pip install --quiet --python "$python" --group "$tree/pyproject.toml:dev"

mkdir "$work/run"
tar -C "$tree" --exclude=./src -cf - . | tar -C "$work/run" -xf -
cd "$work/run"
"$python" -I - "$tree" "$wheel" <<'EOF' || fail "the installed wheel does not match the release files"
import email.parser
import importlib.metadata
import sys
import zipfile
from pathlib import Path

import fleet_testkit

tree, wheel = (Path(arg) for arg in sys.argv[1:])
parse = email.parser.HeaderParser().parsestr
sdist_version = parse((tree / "PKG-INFO").read_text(encoding="utf-8"))["Version"]
with zipfile.ZipFile(wheel) as archive:
    (name,) = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
    wheel_version = parse(archive.read(name).decode("utf-8"))["Version"]
versions = {
    "sdist": sdist_version,
    "wheel": wheel_version,
    "metadata": importlib.metadata.version("fleet-testkit"),
    "fleet_testkit.__version__": fleet_testkit.__version__,
}
if len(set(versions.values())) != 1:
    sys.exit(f"verify_dist: FAIL: versions differ: {versions}")
print(f"verify_dist: installed fleet_testkit {sdist_version}")
EOF

env -u PYTHONPATH -u VIRTUAL_ENV "$python" -m pytest -q -p no:cacheprovider \
  || fail "the package suite failed against the installed wheel"
printf 'verify_dist: PASS\n'
