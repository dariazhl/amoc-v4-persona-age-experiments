#!/bin/bash
#SBATCH --job-name=s2pool_submit
#SBATCH --partition=dgxa100
#SBATCH --nodelist=dgxa100-ncit-wn03
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --chdir=/export/projects/nlp/daria_amoc_output
#SBATCH --output=/export/projects/nlp/daria_amoc_output/logs/%x_%j.out
#SBATCH --error=/export/projects/nlp/daria_amoc_output/logs/%x_%j.err
# Study 2 (Paper A) reruns with the new personas: 10 relevant personas, each with a generic and a
# placebo persona drawn from the 331-persona pool (personas_dfs/personas_refined_age/select_generics.py,
# make_placebos.py -> chunks_controls_pool/, 30 personas). Generation mode, LLM decay only.
#
# Four runs per model (20 jobs for five models):
#   strict  : strict judge, temperature 0          -> <slug>/controlspool_genonly_llm_score
#   loose   : loose judge, temperature 0           -> <slug>/controlspool_genonly_loose_llm_score
#   t07_r1  : loose judge, temperature 0.7, run 1  -> <slug>/controlspool_genonly_loose_t07_r1_llm_score
#   t07_r2  : loose judge, temperature 0.7, run 2  -> <slug>/controlspool_genonly_loose_t07_r2_llm_score
# Optional (not in the default RUNS): selection mode, as in Study 1, both decay rules in one job, to check the
# 30 personas' Landscape agreement under the Study 1 setup (5 more jobs):
#   selection : selection mode, temperature 0      -> <slug>/controlspool_selection_text and ..._llm_score
#
# At most two jobs run at once: the jobs are split into two chains, and each job waits for the
# previous one in its chain (--dependency=afterany). All jobs go to dgxa100-ncit-wn03 (the only node that starts jobs reliably), and logs are written to
# ${OUTPUT_ROOT}/logs, not to the home directory (jobs whose log or working directory is in
# /export/home fail at once on the compute node).
#
# Submit it with sbatch (it runs as a tiny job that submits the real jobs and exits; the #SBATCH lines
# above), or run it directly with bash on the login node; both work. Pass settings with --export:
#   sbatch slurm_scripts/submit_study2_pool.sh
#   sbatch --export=ALL,DRY_RUN=1 slurm_scripts/submit_study2_pool.sh     # print the commands into the log only
#   sbatch --export=ALL,RUNS=selection slurm_scripts/submit_study2_pool.sh
# or on the login node:
#   bash slurm_scripts/submit_study2_pool.sh
#   MODELS="llama70b" bash slurm_scripts/submit_study2_pool.sh           # one model
#   RUNS="strict loose" bash slurm_scripts/submit_study2_pool.sh         # some runs
#   RUNS="selection" bash slurm_scripts/submit_study2_pool.sh            # selection mode only
#   DRY_RUN=1 bash slurm_scripts/submit_study2_pool.sh                   # print, submit nothing
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/export/home/acs/stud/a/ana_daria.zahaleanu/to_transfer/amoc-v4-persona-age-experiments}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/export/projects/nlp/daria_amoc_output}"
CHUNKS_DIR="${CHUNKS_DIR:-${PROJECT_ROOT}/personas_dfs/personas_refined_age/chunks_controls_pool}"
MODELS="${MODELS:-gemma4_31b qwen38_27b llama70b phi4 llama4scout}"
RUNS="${RUNS:-strict loose t07_r1 t07_r2}"
NODE="${NODE:-dgxa100-ncit-wn03}"
LOGS="${OUTPUT_ROOT}/logs"

declare -A HF_ID=(
    [gemma4_31b]="google/gemma-4-31B-it"
    [qwen38_27b]="Qwen/Qwen3.8-27B"
    [llama70b]="meta-llama/Llama-3.3-70B-Instruct"
    [phi4]="microsoft/phi-4"
    [llama4scout]="meta-llama/Llama-4-Scout-17B-16E-Instruct"
)
declare -A SUFFIX=([strict]="" [loose]="_loose" [t07_r1]="_loose_t07_r1" [t07_r2]="_loose_t07_r2" [selection]="")

n=$(ls "${CHUNKS_DIR}"/*.csv 2>/dev/null | wc -l)
[[ "${n}" -eq 3 ]] || { echo "ERROR: expected 3 persona files in ${CHUNKS_DIR}, found ${n}"; exit 1; }
mkdir -p "${LOGS}"

prev=("" "")
k=0
for m in ${MODELS}; do
    [[ -n "${HF_ID[$m]:-}" ]] || { echo "ERROR: unknown model key '$m'"; exit 1; }
    script="${PROJECT_ROOT}/slurm_scripts/run_${m}_persona_modularity.sh"
    [[ -f "${script}" ]] || { echo "ERROR: missing ${script}"; exit 1; }
    slug="$(basename "${HF_ID[$m]}" | tr '[:upper:]' '[:lower:]')"
    for run in ${RUNS}; do
        [[ -n "${SUFFIX[$run]+x}" ]] || { echo "ERROR: unknown run '$run'"; exit 1; }
        if [[ "${run}" == "selection" ]]; then
            base="${OUTPUT_ROOT}/amoc_min/${slug}/controlspool_selection"
            env=(CHUNKS_DIR="${CHUNKS_DIR}" DECAY_RULES="text llm_score" RUN_OUTPUT_DIR="${base}")
        else
            base="${OUTPUT_ROOT}/amoc_min/${slug}/controlspool_genonly${SUFFIX[$run]}"
            env=(CHUNKS_DIR="${CHUNKS_DIR}" PERSONA_GENERATES=1 DECAY_RULES="llm_score" RUN_OUTPUT_DIR="${base}")
            [[ "${run}" == "strict" ]] || env+=(LOOSE_LICENSE=1)
        fi
        [[ "${run}" == t07_* ]] && env+=(TEMPERATURE=0.7)
        chain=$((k % 2))
        dep=()
        [[ -n "${prev[$chain]}" ]] && dep=(--dependency=afterany:"${prev[$chain]}")
        cmd=(sbatch --parsable --job-name="s2pool_${m}_${run}" --nodelist="${NODE}" --chdir="${OUTPUT_ROOT}"
             --output="${LOGS}/%x_%j.out" --error="${LOGS}/%x_%j.err" ${dep[@]+"${dep[@]}"} "${script}")
        if [[ -n "${DRY_RUN:-}" ]]; then
            echo "${env[*]} ${cmd[*]}"
            job="dry${k}"
        else
            job=$(env "${env[@]}" "${cmd[@]}")
        fi
        echo "${m} ${run}: job=${job} chain=${chain} -> ${base}_<rule>"
        prev[$chain]="${job}"
        k=$((k + 1))
    done
done
