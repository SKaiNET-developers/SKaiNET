#!/usr/bin/env bash
# Fails the build if any published SKaiNET POM contains invalid coordinates.
#
# Catches the class of bug shipped in 0.19.0, where `skainet-backend-cpu`'s POM
# declared `sk.ainet:skainet-backend-api-jvm:unspecified` because
# `skainet-backend-api` was not configured to publish and the root
# `allprojects { group = "sk.ainet" }` disagreed with `GROUP=sk.ainet.core`.
#
# Two checks per generated POM under ~/.m2/repository/sk/ainet/core/**:
#   1. No `<version>unspecified</version>` anywhere in the POM.
#   2. Every `<dependency>` whose `<artifactId>` starts with `skainet-` uses
#      `<groupId>sk.ainet.core</groupId>` — `project(...)` deps on sibling
#      modules must resolve to the same publish group.

set -euo pipefail

# SKAINET_M2_ROOT names another Maven repository, for example a fresh directory that
# `./gradlew -Dmaven.repo.local=<dir> publishToMavenLocal` filled.
M2_ROOT="${SKAINET_M2_ROOT:-${HOME}/.m2/repository}"
REPO_ROOT="${M2_ROOT}/sk/ainet/core"
BOM_ROOT="${M2_ROOT}/sk/ainet/skainet-bom"

# Modules that left core. The version being published must not contain them: no artifact
# directory, and no POM or Gradle .module file that names one as a dependency. A name stands
# for the module and its platform variants (`<name>-jvm`, ...), not for modules that merely
# start alike (`skainet-compile-core`). Older versions in the repository are left alone.
REMOVED_MODULES=(skainet-compile-c skainet-compile-minerva skainet-io-image skainet-data-media)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_VERSION="${SKAINET_CANDIDATE_VERSION:-$(sed -n 's/^VERSION_NAME=//p' "${SCRIPT_DIR}/../../gradle.properties")}"

if [[ ! -d "${REPO_ROOT}" ]]; then
  echo "ERROR: no published artifacts found under ${REPO_ROOT}" >&2
  echo "Did ./gradlew publishToMavenLocal run successfully?" >&2
  exit 1
fi

# The umbrella BOM must publish at sk.ainet:skainet-bom — downstream
# BOMs (e.g. sk.ainet.transformers:skainet-transformers-bom) import it
# with that group. Catching this here prevents the 0.22.1 regression
# where the BOM landed at sk.ainet.core:skainet-bom and was effectively
# unresolvable by consumers following the standard BOM pattern.
if [[ ! -d "${BOM_ROOT}" ]]; then
  echo "ERROR: skainet-bom not published at sk.ainet:skainet-bom" >&2
  echo "Expected directory: ${BOM_ROOT}" >&2
  echo "Check skainet-bom/build.gradle.kts mavenPublishing { coordinates(...) }." >&2
  exit 1
fi

mapfile -t POMS < <(find "${REPO_ROOT}" -type f -name '*.pom' | sort)

if [[ ${#POMS[@]} -eq 0 ]]; then
  echo "ERROR: no .pom files under ${REPO_ROOT}" >&2
  exit 1
fi

echo "Scanning ${#POMS[@]} published POMs..."

report_file="$(mktemp)"
trap 'rm -f "${report_file}"' EXIT

for pom in "${POMS[@]}"; do
  rel="${pom#${REPO_ROOT}/}"

  if grep -Fq '<version>unspecified</version>' "${pom}"; then
    {
      echo "FAIL  ${rel}: contains <version>unspecified</version>"
      grep -n '<version>unspecified</version>' "${pom}" | sed 's/^/      /'
    } >> "${report_file}"
  fi

  bad_deps="$(awk '
    /<dependency>/                          { inDep=1; block=""; next }
    inDep                                   { block = block "\n" $0 }
    /<\/dependency>/ {
      inDep=0
      if (block ~ /<artifactId>skainet-/ && block !~ /<groupId>sk\.ainet\.core<\/groupId>/) {
        print block
      }
    }
  ' "${pom}")"

  if [[ -n "${bad_deps}" ]]; then
    {
      echo "FAIL  ${rel}: skainet-* dependency with non-sk.ainet.core group"
      printf '%s\n' "${bad_deps}" | sed 's/^/      /'
    } >> "${report_file}"
  fi
done

if [[ -z "${CANDIDATE_VERSION}" ]]; then
  echo "ERROR: no candidate version: set SKAINET_CANDIDATE_VERSION or VERSION_NAME in gradle.properties" >&2
  exit 1
fi
for removed in "${REMOVED_MODULES[@]}"; do
  for dir in "${REPO_ROOT}/${removed}" "${REPO_ROOT}/${removed}"-*; do
    if [[ -d "${dir}/${CANDIDATE_VERSION}" ]]; then
      echo "FAIL  ${dir#${REPO_ROOT}/}/${CANDIDATE_VERSION}: ${removed} left core and must not be published" >> "${report_file}"
    fi
  done
  while IFS= read -r file; do
    if grep -Eq "<artifactId>${removed}(-[a-z0-9-]+)?</artifactId>|\"module\": *\"${removed}(-[a-z0-9-]+)?\"" "${file}"; then
      echo "FAIL  ${file#${M2_ROOT}/}: names ${removed}, which left core" >> "${report_file}"
    fi
  done < <(find "${REPO_ROOT}" "${BOM_ROOT}" -type f \( -name "*-${CANDIDATE_VERSION}.pom" -o -name "*-${CANDIDATE_VERSION}.module" \) | sort)
done
echo "Checked version ${CANDIDATE_VERSION} for removed modules: ${REMOVED_MODULES[*]}"

if [[ -s "${report_file}" ]]; then
  cat "${report_file}" >&2
  echo "" >&2
  echo "POM validation failed. See the 0.19.1 CHANGELOG entry for the regression this check prevents." >&2
  exit 1
fi

echo "All ${#POMS[@]} POMs look good."
