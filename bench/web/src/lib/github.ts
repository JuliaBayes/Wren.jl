import type { RunMeta } from "./types";

const REPO_URL = "https://github.com/JuliaBayes/Wren.jl";

/**
 * The commit that a run's code is at, or null if it's unknown. Runs with uncommitted
 * changes count as unknown, since no commit has their code. (These can only be local
 * files, because `run.jl` refuses to save them.)
 */
export function runSha(meta: RunMeta): string | null {
    return meta.dirty ? null : meta.git_sha;
}

export function commitUrl(sha: string): string {
    return `${REPO_URL}/commit/${sha}`;
}

export function compareUrl(baseSha: string, tipSha: string): string {
    return `${REPO_URL}/compare/${baseSha}...${tipSha}`;
}

// The file defining each model in the benchmark results. The names here must match the
// names in `MODELS` in `bench/suite/run.jl`.
const MODEL_DIR = "WrenCore/ext/WrenCorePosteriorDBExt/models";
const MODEL_FILES = new Map<string, string>([
    ["ArK", `${MODEL_DIR}/ark.jl`],
    ["EightSchoolsCentered", `${MODEL_DIR}/eight_schools.jl`],
    ["Garch11", `${MODEL_DIR}/garch.jl`],
    ["GLMBinomial", `${MODEL_DIR}/glm_binomial.jl`],
    ["GLMPoisson", `${MODEL_DIR}/glm_poisson.jl`],
    ["GLMMPoisson", `${MODEL_DIR}/glmm_poisson.jl`],
    ["GPRegr", `${MODEL_DIR}/gp_regr.jl`],
    ["KidscoreInteraction", `${MODEL_DIR}/kidscore.jl`],
    ["LDAThreeMen1", `${MODEL_DIR}/lda.jl`],
    ["LogisticRHSOvarian", `${MODEL_DIR}/logistic_rhs.jl`],
    ["Mh", `${MODEL_DIR}/mh.jl`],
    ["PresidentialGP", `${MODEL_DIR}/presidential_gp.jl`],
    ["Rate1", `${MODEL_DIR}/rates.jl`],
    ["Rats", `${MODEL_DIR}/rats_model.jl`],
    ["SblriBLR", `${MODEL_DIR}/sblri_blr.jl`],
    ["WellsDaeInter", `${MODEL_DIR}/wells.jl`],
]);

/**
 * Link to the definition of a model on main, or null if the model's file can't be found.
 *
 * This always links to main rather than to the commit of a run, because the models' 
 * definitions don't change with time (they're direct translations of Stan
 * models). Linking to main also means the model files can be moved or merged
 * without breaking links for old runs.
 */
export function modelUrl(name: string): string | null {
    const file = MODEL_FILES.get(name);
    return file === undefined ? null : `${REPO_URL}/blob/main/${file}`;
}
