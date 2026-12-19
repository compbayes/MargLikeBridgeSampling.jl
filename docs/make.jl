using Documenter, Literate, MargLikeBridgeSampling

ENV["GKSwstype"] = "100"  # Plots without a display

# Each script in examples/ becomes a page, with the code run by Documenter
const EXAMPLES = ["nig_regression", "logistic_regression"]
for example in EXAMPLES
    Literate.markdown(joinpath(@__DIR__, "..", "examples", "$example.jl"),
        joinpath(@__DIR__, "src", "examples"); credit = false)
end

DocMeta.setdocmeta!(MargLikeBridgeSampling, :DocTestSetup,
    :(using MargLikeBridgeSampling); recursive = true)

makedocs(;
    sitename = "MargLikeBridgeSampling.jl",
    repo = Remotes.GitHub("compbayes", "MargLikeBridgeSampling.jl"),
    modules = [MargLikeBridgeSampling],
    authors = "Mattias Villani",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://compbayes.github.io/MargLikeBridgeSampling.jl",
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Method" => "method.md",
        (isempty(EXAMPLES) ? [] : ["Examples" => ["examples/$example.md" for example in EXAMPLES]])...,
        "API" => "api.md",
    ],
)

# Only deploys when run on CI, so this is a no-op when the docs are built locally
deploydocs(; repo = "github.com/compbayes/MargLikeBridgeSampling.jl.git", devbranch = "main")
