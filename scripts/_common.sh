# Sourced by the launchers. Model paths in Wan are relative to the repository.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python}
dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

run() {
    if [[ $dry_run == true ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

check_positive_int() {
    [[ $2 =~ ^[1-9][0-9]*$ ]] || fail "$1 must be a positive integer"
}

preflight() {
    local entry=$1 arg
    shift
    for arg in "$@"; do
        if [[ $arg == --help || $arg == -h ]]; then
            run "$PYTHON" "$entry.py" --help
            exit 0
        fi
    done
    if [[ $dry_run == false ]]; then
        "$PYTHON" -m scripts.resources "$entry" "$@"
    fi
}
