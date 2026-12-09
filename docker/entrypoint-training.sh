#!/usr/bin/env sh
set -eu

if [ "$#" -eq 0 ]; then
    set -- --help
fi

exec python /app/train.py "$@"
