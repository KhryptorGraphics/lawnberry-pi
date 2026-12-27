#!/usr/bin/env bash
# Sourced by the installers here: addresses from this property's site file
# (config/site.env.example). It takes and refuses the same lines as backend/src/core/site.py
# (tests/unit/test_site_file.py).
SITE_FILE="${LAWNBERRY_SITE_FILE:-/etc/lawnberry/site.env}"

# site_address KEY [BUILT_IN]: the address KEY holds; of an access point ("name,address,SSID") the
# one in the middle. Not set: BUILT_IN. Set but not usable: a warning and BUILT_IN, or status 1
# when none is given.
site_address() {
  local key="$1" line text value="" address="" typo=""
  if [ -e "${SITE_FILE}" ] && { [ -d "${SITE_FILE}" ] || [ ! -r "${SITE_FILE}" ]; }; then
    echo "WARNING: cannot read ${SITE_FILE}: ${key} is the built-in value" >&2
    typo=1
  fi
  while IFS= read -r line || [ -n "${line}" ]; do
    [[ "${line%$'\r'}" =~ ^[[:space:]]*"${key}"[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
    text="${BASH_REMATCH[1]}"
    if [[ "${text}" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ ]]; then
      text="${BASH_REMATCH[1]}"
    elif [[ "${text}" == \"* ]]; then
      echo "WARNING: ${SITE_FILE}: a line of ${key} cannot be read: ignored" >&2
      typo=1
      continue
    else
      [[ "${text}" != \#* ]] || text=""
      text="${text%%[[:space:]]#*}"
      text="${text%"${text##*[![:space:]]}"}"
    fi
    [ -z "${text}" ] || value="${text}"
  done < <(cat -- "${SITE_FILE}" 2>/dev/null)

  if [[ "${key}" != *_ACCESS_POINT ]]; then
    address="${value}"
  elif [[ "${value}" =~ ^[^,]*,[[:space:]]*([^,]*[^,[:space:]])[[:space:]]*,[^,]*$ ]]; then
    address="${BASH_REMATCH[1]}"
  fi
  if [[ "${address}" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
    echo "${address}"
  elif [ -z "${value}${typo}" ]; then
    echo "${2:-}"
  else
    [ -z "${value}" ] || echo "WARNING: ${SITE_FILE}: ${key} is not usable: ignored" >&2
    [ $# -gt 1 ] && echo "$2"
  fi
}
