# PosteriorDB: state_wide_presidential_votes-hierarchical_gp
module PresidentialGP

using PosteriorDB
using LinearAlgebra: Symmetric, I, cholesky, issuccess
using WrenCore: @wren
using WrenDists: WrenDists as WD

const data = let
    pdb = PosteriorDB.database()
    PosteriorDB.load(
        PosteriorDB.dataset(
            PosteriorDB.posterior(pdb, "state_wide_presidential_votes-hierarchical_gp"),
        ),
    )
end

# `years_dist_sq[i, j]` is the squared distance between years i and j.
@wren function hierarchical_gp(
    y,
    state_region_ind,
    state_ind,
    region_ind,
    year_ind,
    years_dist_sq,
    N_regions,
    N_states,
    N_years_obs,
)
    N_years = size(years_dist_sq, 1)
    @iid GP_region_std ~ WD.Normal(0.0, 1.0) size=(N_years, N_regions)
    @iid GP_state_std ~ WD.Normal(0.0, 1.0) size=(N_years, N_states)
    @iid year_std ~ WD.Normal(0.0, 1.0) size=N_years_obs
    @iid state_std ~ WD.Normal(0.0, 1.0) size=N_states
    @iid region_std ~ WD.Normal(0.0, 1.0) size=N_regions
    tot_var ~ WD.Gamma(3.0, 1 / 3)
    prop_var ~ WD.Dirichlet(fill(2.0, 17))
    mu ~ WD.Normal(0.5, 0.5)
    length_GP_region_long ~ WD.Weibull(30.0, 8.0)
    length_GP_state_long ~ WD.Weibull(30.0, 8.0)
    length_GP_region_short ~ WD.Weibull(30.0, 3.0)
    length_GP_state_short ~ WD.Weibull(30.0, 3.0)

    vars = 17 .* prop_var .* tot_var
    @track sigma_year = sqrt(vars[1])
    @track sigma_region = sqrt(vars[2])
    @track sigma_state = sqrt.(vars[3:12])
    @track sigma_GP_region_long = sqrt(vars[13])
    @track sigma_GP_state_long = sqrt(vars[14])
    @track sigma_GP_region_short = sqrt(vars[15])
    @track sigma_GP_state_short = sqrt(vars[16])
    @track sigma_error_state_2 = sqrt(vars[17])
    @track region_re = sigma_region .* region_std
    @track year_re = sigma_year .* year_std
    @track state_re = sigma_state[state_region_ind] .* state_std

    cov_region =
        sigma_GP_region_long^2 .* exp.(-0.5 .* years_dist_sq ./ length_GP_region_long^2) .+
        sigma_GP_region_short^2 .* exp.(-0.5 .* years_dist_sq ./ length_GP_region_short^2) +
        1e-6 * I
    cov_state =
        sigma_GP_state_long^2 .* exp.(-0.5 .* years_dist_sq ./ length_GP_state_long^2) .+
        sigma_GP_state_short^2 .* exp.(-0.5 .* years_dist_sq ./ length_GP_state_short^2) +
        1e-6 * I
    # Like Stan, give zero density to parameters whose covariance matrices aren't
    # numerically positive definite.
    chol_region = cholesky(Symmetric(cov_region); check=false)
    chol_state = cholesky(Symmetric(cov_state); check=false)
    if issuccess(chol_region) && issuccess(chol_state)
        @track GP_region = chol_region.L * GP_region_std
        @track GP_state = chol_state.L * GP_state_std
        obs_mu =
            mu .+ year_re[year_ind] .+ state_re[state_ind] .+ region_re[region_ind] .+
            GP_region[CartesianIndex.(year_ind, region_ind)] .+
            GP_state[CartesianIndex.(year_ind, state_ind)]
        @batch for n in eachindex(y)
            @observe y[n] ~ WD.Normal(obs_mu[n], sigma_error_state_2)
        end
    else
        @addloglikelihood -Inf
    end
    return nothing
end

const model = let
    years = 1:data["N_years"]
    hierarchical_gp(
        data["y"],
        data["state_region_ind"],
        data["state_ind"],
        data["region_ind"],
        data["year_ind"],
        Float64.((years .- years') .^ 2),
        data["N_regions"],
        data["N_states"],
        data["N_years_obs"],
    )
end

end
