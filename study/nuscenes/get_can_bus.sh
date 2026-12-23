#!/bin/bash
set -eu
cd "$(dirname "$0")"

valid() {
    unzip -tqq "$1" >/dev/null 2>&1 &&
        unzip -Z1 "$1" | grep -Eq '(^|/)scene-[0-9]+_vehicle_monitor\.json$'
}

if [[ ! -f can_bus.zip ]]; then
    tmp=$(mktemp ./can_bus.part.XXXXXXXX)
    trap 'rm -f "$tmp"' EXIT
    if [[ $# == 0 ]]; then
        set -- https://www.nuscenes.org/data/expansion/can_bus.zip \
            https://motional-nuscenes.s3.amazonaws.com/public/v1.0/can_bus.zip \
            https://motional-nuscenes.s3.amazonaws.com/public/v1.0/expansion/can_bus.zip
    fi
    for url in "$@"; do
        if curl -fL --proto '=https' --connect-timeout 15 -o "$tmp" "$url" && valid "$tmp"; then
            mv -n "$tmp" can_bus.zip
            break
        fi
    done
fi
if [[ ! -f can_bus.zip ]] || ! valid can_bus.zip; then
    echo 'No valid CAN bus archive. Download CAN bus expansion at https://www.nuscenes.org/download' >&2
    exit 1
fi
unzip -nq can_bus.zip
echo 'CAN bus ZIP verified and extracted.'
