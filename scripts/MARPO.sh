#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec "${PYTHON:-python3}" -m verl.trainer.main_ppo \
    --config-dir "$PWD/configs" --config-name marpo "$@"
