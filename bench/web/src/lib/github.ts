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
const POSTERIORDB_MODEL_DIR = "WrenCore/ext/WrenCorePosteriorDBExt/models";
const MODEL_FILES = new Map<string, string>([
    ["ArK", `${POSTERIORDB_MODEL_DIR}/ark.jl`],
    ["EightSchoolsCentered", `${POSTERIORDB_MODEL_DIR}/eight_schools.jl`],
    ["Garch11", `${POSTERIORDB_MODEL_DIR}/garch.jl`],
    ["GLMBinomial", `${POSTERIORDB_MODEL_DIR}/glm_binomial.jl`],
    ["GLMPoisson", `${POSTERIORDB_MODEL_DIR}/glm_poisson.jl`],
    ["GLMMPoisson", `${POSTERIORDB_MODEL_DIR}/glmm_poisson.jl`],
    ["GPRegr", `${POSTERIORDB_MODEL_DIR}/gp_regr.jl`],
    ["KidscoreInteraction", `${POSTERIORDB_MODEL_DIR}/kidscore.jl`],
    ["LDAThreeMen1", `${POSTERIORDB_MODEL_DIR}/lda.jl`],
    ["LogisticRHSOvarian", `${POSTERIORDB_MODEL_DIR}/logistic_rhs.jl`],
    ["Mh", `${POSTERIORDB_MODEL_DIR}/mh.jl`],
    ["PresidentialGP", `${POSTERIORDB_MODEL_DIR}/presidential_gp.jl`],
    ["Rate1", `${POSTERIORDB_MODEL_DIR}/rates.jl`],
    ["Rats", `${POSTERIORDB_MODEL_DIR}/rats_model.jl`],
    ["SblriBLR", `${POSTERIORDB_MODEL_DIR}/sblri_blr.jl`],
    ["WellsDaeInter", `${POSTERIORDB_MODEL_DIR}/wells.jl`],
    ["Submodel", "bench/suite/submodel.jl"],
]);

/**
 * Link to the definition of a model on main, or null if the model's file can't be found.
 *
 * This always links to main rather than to the commit of a run, because the models' 
 * definitions don't change with time (most of them are direct translations of
 * Stan models). Linking to main also means the model files can be moved or merged
 * without breaking links for old runs.
 */
export function modelUrl(name: string): string | null {
    const file = MODEL_FILES.get(name);
    return file === undefined ? null : `${REPO_URL}/blob/main/${file}`;
}
