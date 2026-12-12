#!/usr/bin/env bash
set -euo pipefail

# Retain the same reward and RLOO estimator. Use verl's shuffled sampler.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/MARPO.sh" \
    data.sampler.class_path=null trainer.experiment_name=marpo_wo_macl "$@"
