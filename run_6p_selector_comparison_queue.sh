#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin=${1:?Укажи абсолютный путь к Python из geoVenv}
shift

mkdir -p logs/6p_selector_comparison
exec 9>logs/6p_selector_comparison/queue.lock
flock -n 9 || { printf '%s\n' 'Очередь уже работает.' >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

printf '%s: начало сравнения методов отбора 6P\n' "$(date -Is)"
"$python_bin" run_6p_selector_comparison.py --project "$PWD" "$@"
archive=6p_selector_comparison_results.tar.gz
tar -czf "$archive.tmp" experiments/6p_selector_comparison
mv -- "$archive.tmp" "$archive"
printf '%s: архив готов: %s/%s\n' "$(date -Is)" "$PWD" "$archive"
