#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin=${1:?Укажи абсолютный путь к Python из geoVenv}
shift

if [[ "${1:-}" == --ranked-regressors ]]; then
    shift
    experiment=6p_ranked_regressors_NO3_Cu
    mkdir -p "logs/$experiment"
    exec 7>"logs/$experiment/queue.lock"
    flock -n 7 || { printf '%s\n' 'Сравнение моделей уже работает.' >&2; exit 1; }
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
    printf '%s: начало сравнения Ridge, XGBoost и SGD на NO3 и Cu\n' "$(date -Is)"
    "$python_bin" run_6p_ranked_regressors.py "$@"
    archive="${experiment}_results.tar.gz"
    tar -czf "$archive.tmp" "experiments/$experiment"
    mv -- "$archive.tmp" "$archive"
    printf '%s: архив готов: %s/%s\n' "$(date -Is)" "$PWD" "$archive"
    exit 0
fi

if [[ "${1:-}" == --xgb-bsbs-other-prefilters ]]; then
    shift
    experiment=6p_xgb_bsbs_other_prefilters
    mkdir -p "logs/$experiment"
    exec 7>"logs/$experiment/queue.lock"
    flock -n 7 || { printf '%s\n' 'Очередь NO3 → Cu уже работает.' >&2; exit 1; }
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
    for ion in NO3 Cu; do
        directory="experiments/$experiment/$ion"
        archive="${experiment}_${ion}_results.tar.gz"
        if [[ -s "$archive" && -s "$directory/metrics.csv" ]]; then
            printf '%s: архив %s уже готов: %s/%s\n' "$(date -Is)" "$ion" "$PWD" "$archive"
            continue
        fi
        printf '%s: начало %s · три исходных рейтинга\n' "$(date -Is)" "$ion"
        "$python_bin" run_6p_xgb_bsbs_other_prefilters.py "$@" --ion "$ion"
        tar -czf "$archive.tmp" "$directory"
        mv -- "$archive.tmp" "$archive"
        printf '%s: архив %s готов: %s/%s\n' "$(date -Is)" "$ion" "$PWD" "$archive"
    done
    printf '%s: NO3 и Cu завершены, оба архива готовы\n' "$(date -Is)"
    exit 0
fi

if [[ "${1:-}" == --sgd-xgb-bsbs-cv1 ]]; then
    shift
    mkdir -p logs/6p_sgd_xgb_bsbs_cv1
    exec 7>logs/6p_sgd_xgb_bsbs_cv1/queue.lock
    flock -n 7 || { printf '%s\n' 'Полная очередь CV1 уже работает.' >&2; exit 1; }
    printf '%s: этап 1/2 · сравнение отборов с SGD\n' "$(date -Is)"
    bash "${BASH_SOURCE[0]}" "$python_bin" --sgd-cv1 "$@"
    printf '%s: этап 2/2 · BSBS с XGBoost на 750 каналах победителя\n' "$(date -Is)"
    bash "${BASH_SOURCE[0]}" "$python_bin" --xgb-bsbs-cv1 "$@"
    printf '%s: оба эксперимента завершены, оба архива готовы\n' "$(date -Is)"
    exit 0
fi

if [[ "${1:-}" == --sgd-cv1 ]]; then
    shift
    experiment=6p_sgd_cv1_rayleigh_7nm_rfe_step1
    mkdir -p "logs/$experiment"
    exec 8>"logs/$experiment/queue.lock"
    flock 8
    archive="${experiment}_results.tar.gz"
    if [[ -s "$archive" && -s "experiments/$experiment/metrics.csv" ]]; then
        printf '%s: архив первого эксперимента уже готов: %s/%s\n' "$(date -Is)" "$PWD" "$archive"
        exit 0
    fi
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
    printf '%s: начало CV1 · SGD\n' "$(date -Is)"
    "$python_bin" run_6p_sgd_comparison.py "$@"
    tar -czf "$archive.tmp" "experiments/$experiment"
    mv -- "$archive.tmp" "$archive"
    printf '%s: архив готов: %s/%s\n' "$(date -Is)" "$PWD" "$archive"
    exit 0
fi

if [[ "${1:-}" == --xgb-bsbs-cv1 ]]; then
    shift
    experiment=6p_xgb_bsbs_cv1_top750_step20
    mkdir -p "logs/$experiment"
    exec 8>"logs/$experiment/queue.lock"
    flock -n 8 || { printf '%s\n' 'Очередь CV1 · BSBS с XGBoost уже работает.' >&2; exit 1; }
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
    if [[ "${1:-}" == --benchmark ]]; then
        "$python_bin" run_6p_xgb_bsbs.py "$@"
        exit 0
    fi
    printf '%s: начало CV1 · BSBS с XGBoost · пакет 20%%\n' "$(date -Is)"
    "$python_bin" run_6p_xgb_bsbs.py "$@"
    archive="${experiment}_results.tar.gz"
    tar -czf "$archive.tmp" "experiments/$experiment"
    mv -- "$archive.tmp" "$archive"
    printf '%s: архив готов: %s/%s\n' "$(date -Is)" "$PWD" "$archive"
    exit 0
fi

if [[ "${1:-}" == --compare-rayleigh ]]; then
    shift
    mkdir -p logs/6p_selector_rayleigh
    exec 8>logs/6p_selector_rayleigh/queue.lock
    flock -n 8 || { printf '%s\n' 'Парная очередь уже работает.' >&2; exit 1; }
    printf '%s: этап 1/2 · максимум вне полос Рэлея\n' "$(date -Is)"
    bash "${BASH_SOURCE[0]}" "$python_bin" --max-only "$@"
    printf '%s: этап 2/2 · максимум по всей матрице\n' "$(date -Is)"
    bash "${BASH_SOURCE[0]}" "$python_bin" --max-including-rayleigh "$@"
    printf '%s: оба этапа завершены\n' "$(date -Is)"
    exit 0
fi

experiment=6p_selector_comparison
analysis_flag=
for arg in "$@"; do
    case "$arg" in
        --max-only) experiment=6p_selector_comparison_max_only; analysis_flag=$arg ;;
        --max-including-rayleigh) experiment=6p_selector_comparison_max_all; analysis_flag=$arg ;;
        --max-excluding-raman) experiment=6p_selector_comparison_max_no_raman; analysis_flag=$arg ;;
        --max-rayleigh-7nm) experiment=6p_selector_comparison_max_rayleigh_7nm; analysis_flag=$arg ;;
    esac
done
mkdir -p "logs/$experiment"
exec 9>"logs/$experiment/queue.lock"
flock -n 9 || { printf '%s\n' 'Очередь уже работает.' >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

printf '%s: начало сравнения методов отбора 6P\n' "$(date -Is)"
"$python_bin" run_6p_selector_comparison.py --project "$PWD" "$@"
if [[ -n "$analysis_flag" ]]; then
    "$python_bin" analyze_6p_selector_comparison.py "$analysis_flag"
fi
archive="${experiment}_results.tar.gz"
tar -czf "$archive.tmp" "experiments/$experiment"
mv -- "$archive.tmp" "$archive"
printf '%s: архив готов: %s/%s\n' "$(date -Is)" "$PWD" "$archive"
