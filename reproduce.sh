#!/usr/bin/env bash
# Always resolve inputs relative to this checkout, including when called from elsewhere.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/third_party/supervisualmimic/src"
if [[ $(uname -s) == Linux ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-egl}" PYTHONPATH="$PYTHONPATH:$PWD/third_party/mjlab/src"
fi
if [[ -n "${BOTLAB_SRC:-}" ]]; then
    export PYTHONPATH="$PYTHONPATH:$BOTLAB_SRC"
fi
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    if [[ -x .venv-pi-svm/bin/python ]]; then
        export PATH="$PWD/.venv-pi-svm/bin:$PATH"
    elif [[ -x .venv/bin/python ]]; then
        export PATH="$PWD/.venv/bin:$PATH"
    fi
fi

actor=artifacts/bc/261228/refine/actor.pt
command="${1:-check}"
if (( $# )); then shift; fi
# Native tools use loose assets. BotLab itself opens the bundled ZIP directly.
case "$command" in
    check|replay|motions|feedback|train|validate|botlab|export|export-v2)
        python3 scripts/prepare_botlab.py ;;
    web)
        if compgen -G "deploy/v2/validation/v2-*.npz" > /dev/null; then
            python3 scripts/prepare_botlab.py
        fi ;;
esac
case "$command" in
    check)
        python3 scripts/assets.py check
        python3 scripts/verify.py
        bash scripts/pretrain.sh check ;;
    test)      python3 -m unittest discover -s tests -v ;;
    replay)    python3 -m piplus_bc.reference --verify "$@" ;;
    motions)   python3 -m piplus_bc.authoring.generate --finalize "$@" ;;
    feedback)  bash scripts/pretrain.sh feedback ;;
    train)     bash scripts/pretrain.sh 261228 ;;
    validate)  python3 -m piplus_bc.audit "${1:-$actor}" --out "${2:-outputs/validation_native.json}" ;;
    botlab)    python3 -m piplus_bc.deployment.verify_bc ;;
    v2)        python3 -m piplus_bc.deployment.verify_v2 "$@" ;;
    web)       python3 -m piplus_bc.deployment.verify_web ;;
    export)
        export PI_BOTLAB_RESULTS="${PI_BOTLAB_RESULTS:-$PWD/outputs/bc}"
        python3 -m piplus_bc.deployment.export_bc
        python3 -m piplus_bc.deployment.verify_bc ;;
    export-v2) python3 -m piplus_bc.deployment.export_v2 ;;
    *)
        echo "Usage: $0 {check|test|replay|motions|feedback|train|validate [actor.pt [out.json]]|botlab|v2 [args]|web|export|export-v2}"
        [[ "$command" == --help || "$command" == -h ]] || exit 2 ;;
esac
