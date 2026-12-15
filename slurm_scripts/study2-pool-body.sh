#!/bin/bash
# Body for the Study 2 reruns (Paper A) with the new personas: 10 relevant personas, each with a generic
# and a placebo persona drawn from the 331-persona pool (personas_dfs/personas_refined_age/
# select_generics.py, make_placebos.py -> chunks_controls_pool/, 30 personas). NOT an sbatch script:
# like amoc-min-persona-modularity-body.sh, it is started by run_<model>_persona_modularity.sh, which
# carries the #SBATCH header, sets MODEL and TP, and execs ${BODY}. ONE job per model: vLLM is started
# once and every run below uses it, back to back.
#
# Runs (RUNS, in this order; LLM decay = the llm_score rule):
#   strict  : generation mode, strict judge, temperature 0 -> controlspool_genonly_llm_score
#   loose   : generation mode, loose judge,  temperature 0 -> controlspool_genonly_loose_llm_score
#             (reuses the strict run's story analysis, so the two runs differ by the judge only)
#   t07_r1  : generation mode, loose judge,  temperature 0.7, run 1 -> controlspool_genonly_loose_t07_r1_llm_score
#   t07_r2  : generation mode, loose judge,  temperature 0.7, run 2 -> controlspool_genonly_loose_t07_r2_llm_score
#             (each temperature-0.7 run builds its own story analysis)
#   nojudge (optional): generation mode, NO judge (--no-judge), temperature 0
#             -> controlspool_genonly_nojudge_llm_score; reuses the strict run's story analysis
#             (from this job, or ${BASE}/controlspool_genonly_llm_score/story_analysis.json), so it
#             differs from the strict and loose runs by the judge only (Paper A judge-off ablation)
#   selection (optional): selection mode, temperature 0, score and LLM decay sharing one story analysis
#             -> controlspool_selection_text, controlspool_selection_llm_score (Landscape check in the
#             Study 1 setup)
# All under ${OUTPUT_ROOT}/amoc_min/<model slug>/.
#
# Required from the caller:  MODEL, TP
# Optional:  RUNS (default "strict loose t07_r1 t07_r2"; add "nojudge" for the judge-off ablation)  WORKERS (default 30, one per persona)
#            CHUNKS_DIR  OUTPUT_ROOT  LIMIT
#
# Submit one job per model from the repository on fep10 (log and working directory off /export/home):
#   D=/export/projects/nlp/daria_amoc_output
#   sbatch --chdir=$D --output=$D/logs/%x_%j.out --error=$D/logs/%x_%j.err --nodelist=dgxa100-ncit-wn03 \
#       --job-name=s2pool_llama70b \
#       --export=ALL,BODY=$PWD/slurm_scripts/study2-pool-body.sh slurm_scripts/run_llama70b_persona_modularity.sh

set -euo pipefail

export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME="/export/projects/nlp/.cache"

PROJECT_ROOT="/export/home/acs/stud/a/ana_daria.zahaleanu/to_transfer/amoc-v4-persona-age-experiments"
CHUNKS_DIR="${CHUNKS_DIR:-${PROJECT_ROOT}/personas_dfs/personas_refined_age/chunks_controls_pool}"
: "${MODEL:?set MODEL in the calling script}"
: "${TP:?set TP (tensor-parallel size) in the calling script}"

OUTPUT_ROOT="${OUTPUT_ROOT:-/export/projects/nlp/daria_amoc_output}"
export OUTPUT_DIR="${OUTPUT_ROOT}"
MODEL_SLUG="$(basename "${MODEL}" | tr '[:upper:]' '[:lower:]')"
BASE="${OUTPUT_ROOT}/amoc_min/${MODEL_SLUG}"
RUNS="${RUNS:-strict loose t07_r1 t07_r2}"
WORKERS="${WORKERS:-30}"
mkdir -p "${BASE}" "${OUTPUT_ROOT}/logs"

mapfile -t PERSONA_FILES < <(ls "${CHUNKS_DIR}"/*.csv | sort)
[[ ${#PERSONA_FILES[@]} -eq 3 ]] || { echo "ERROR: expected 3 persona CSVs in ${CHUNKS_DIR}, found ${#PERSONA_FILES[@]}"; exit 1; }

echo "study2 pool | ${MODEL} | TP=${TP} | ${#PERSONA_FILES[@]} persona files in ${CHUNKS_DIR}"
echo "workers: ${WORKERS} | runs: ${RUNS} | out: ${BASE}/controlspool_* | node $(hostname)"
nvidia-smi -L || { echo "ERROR: nvidia-smi failed"; exit 2; }
apptainer exec --nv /export/projects/nlp/containers/daria-vllm-updated.sif nvidia-smi -L \
    || { echo "ERROR: GPUs not visible inside container"; exit 3; }

PORT_BASE=$((20000 + (SLURM_JOB_ID % 1000) * 40))
VLLM_PORT=""
for p in $(seq "${PORT_BASE}" $((PORT_BASE + 39))); do
    if ! (echo > "/dev/tcp/127.0.0.1/${p}") 2>/dev/null; then VLLM_PORT="${p}"; break; fi
done
[[ -n "${VLLM_PORT}" ]] || { echo "ERROR: no free port"; exit 4; }
VLLM_URL="http://127.0.0.1:${VLLM_PORT}"
VLLM_LOG="${OUTPUT_ROOT}/logs/vllm_s2pool_${SLURM_JOB_ID}.log"

echo "starting vLLM on ${VLLM_URL} (log: ${VLLM_LOG})"
bash "${PROJECT_ROOT}/slurm_scripts/vllm-serve.sh" "${MODEL}" "${VLLM_PORT}" "${TP}" > "${VLLM_LOG}" 2>&1 &
VLLM_PID=$!
trap 'kill ${VLLM_PID} 2>/dev/null || true; wait ${VLLM_PID} 2>/dev/null || true' EXIT

for _ in $(seq 1 360); do
    curl -sf "${VLLM_URL}/health" > /dev/null && break
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "ERROR: vLLM exited during startup; tail of ${VLLM_LOG}:"; tail -n 50 "${VLLM_LOG}"; exit 4
    fi
    sleep 10
done
curl -sf "${VLLM_URL}/health" > /dev/null || { echo "ERROR: vLLM unhealthy after 60m"; exit 4; }
MODELS_JSON="$(curl -sf "${VLLM_URL}/v1/models" || true)"
[[ "${MODELS_JSON}" == *"\"${MODEL}\""* ]] || { echo "ERROR: ${MODEL} not served"; exit 4; }
echo "vLLM ready"

# One knight-story pass. Args: out_dir temperature generates(0/1) loose(0/1) llm_score(0/1) [story_analysis] [nojudge(0/1)]
run_knight() {
    local out="$1" temp="$2" gen="$3" loose="$4" score="$5" story="${6:-}" nojudge="${7:-0}"
    local flags=()
    [[ "${gen}" == 1 ]] && flags+=(--persona-generates)
    [[ "${loose}" == 1 ]] && flags+=(--loose-license)
    [[ "${nojudge}" == 1 ]] && flags+=(--no-judge)
    [[ "${score}" == 1 ]] && flags+=(--llm-score)
    [[ -n "${story}" ]] && flags+=(--story-analysis "${story}")
    mkdir -p "${out}"
    echo "==== $(date '+%F %T') ${out} | temperature ${temp} | ${flags[*]:-(selection, text decay)}"
    OMP_NUM_THREADS=1 bash "${PROJECT_ROOT}/slurm_scripts/amoc-min-run.sh" \
        --server-url "${VLLM_URL}" \
        --model "${MODEL}" \
        --personas "${PERSONA_FILES[@]}" \
        --out "${out}" \
        --temperature "${temp}" \
        --graphs \
        --workers "${WORKERS}" \
        ${LIMIT:+--limit ${LIMIT}} \
        ${flags[@]+"${flags[@]}"} \
        --score
}

STRICT_STORY=""
for run in ${RUNS}; do
    case "${run}" in
        strict)
            out="${BASE}/controlspool_genonly_llm_score"
            run_knight "${out}" 0.0 1 0 1
            STRICT_STORY="${out}/story_analysis.json" ;;
        loose)
            out="${BASE}/controlspool_genonly_loose_llm_score"
            run_knight "${out}" 0.0 1 1 1 "${STRICT_STORY}" ;;
        t07_r1|t07_r2)
            run_knight "${BASE}/controlspool_genonly_loose_${run}_llm_score" 0.7 1 1 1 ;;
        nojudge)
            story="${STRICT_STORY:-${BASE}/controlspool_genonly_llm_score/story_analysis.json}"
            [[ -f "${story}" ]] || { echo "ERROR: nojudge needs the strict run's story analysis (${story}); run strict first"; exit 6; }
            run_knight "${BASE}/controlspool_genonly_nojudge_llm_score" 0.0 1 0 1 "${story}" 1 ;;
        selection)
            out="${BASE}/controlspool_selection_text"
            run_knight "${out}" 0.0 0 0 0
            run_knight "${BASE}/controlspool_selection_llm_score" 0.0 0 0 1 "${out}/story_analysis.json" ;;
        *) echo "ERROR: unknown run '${run}' (strict|loose|t07_r1|t07_r2|nojudge|selection)"; exit 5 ;;
    esac
done
echo "==== $(date '+%F %T') done: ${RUNS}"
