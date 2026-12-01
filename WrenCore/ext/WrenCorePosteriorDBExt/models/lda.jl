# PosteriorDB: ldaK2 (three_docs1200, three_men1, three_men2, three_men3) and ldaK5
# (prideprejudice_chapter, prideprejudice_paragraph).
module LDA

using PosteriorDB
using WrenCore: @wren
using WrenDists: WrenDists as WD

@wren function lda(K, V, M, w, doc)
    # theta[:, m] is the topic distribution for document m
    @iid theta ~ WD.Dirichlet(ones(K)) size=M
    # phi[:, k] is the word distribution for topic k
    @iid phi ~ WD.Dirichlet(ones(V)) size=K
    # P[v, m] is the probability of word v in document m
    P = phi * theta
    @batch for n in eachindex(w)
        @observe w[n] ~ WD.Categorical(P[:, doc[n]])
    end
    return nothing
end

function lda_model(posterior_name, K)
    pdb = PosteriorDB.database()
    data = PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(pdb, posterior_name)))
    return lda(K, data["V"], data["M"], data["w"], data["doc"])
end

const three_docs1200 = lda_model("three_docs1200-ldaK2", 2)
const three_men1 = lda_model("three_men1-ldaK2", 2)
const three_men2 = lda_model("three_men2-ldaK2", 2)
const three_men3 = lda_model("three_men3-ldaK2", 2)
const prideprejudice_chapter = lda_model("prideprejudice_chapter-ldaK5", 5)
const prideprejudice_paragraph = lda_model("prideprejudice_paragraph-ldaK5", 5)

end
