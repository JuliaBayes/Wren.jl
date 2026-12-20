# [Overview](@id contributing)

This page provides a guide on the development practices in Wren, and how to make contributions to the project.

## Getting started

You will of course need a working Julia installation.

The Wren GitHub repository is a *monorepo*: it contains multiple Julia packages (WrenDists, WrenCore, and Wren itself) in a single repository.
This means that regardless of which package you are working on, you should clone the entire repository.

If you don't have push access to Wren, you will need to first [fork it on GitHub](https://github.com/JuliaBayes/Wren.jl/fork), and clone your fork.

Next, you'll need to instantiate the Julia environment.
Suppose you want to work on WrenCore.
Then, you can run

```bash
cd WrenCore
julia --project=.

julia> ]instantiate
```

Wren uses Pkg's *workspace* feature, which ensures that each package is developed in the context of the other packages.
In other words, when you instantiate the WrenCore environment, it will use the version of WrenDists inside your local checkout.
This feature requires at least Julia 1.12.
However, we recommend developing on 1.13, as precompilation is much faster on 1.13.

You can now start making changes to the code.
When you are ready, push to your fork, and open a pull request on GitHub.
A maintainer will then review your changes, and hopefully eventually merge them!

## Formatting

Wren uses JuliaFormatter across the entire repository.

The easiest way to format your code is to install JuliaFormatter as a Pkg app:

```
julia> ]app add JuliaFormatter
```

Then, from the top level of the Wren directory, run

```
jlfmt --inplace .
```

Optionally, Wren also has a pre-commit hook that automatically formats your code on each commit.
To set this up, first install [`pre-commit`](https://pre-commit.com/), and then run from the top level of the repo

```
pre-commit install
```

## Changelogs

We require all code changes to be accompanied by a changelog entry.
These can be found in the `HISTORY.md` file of each package.

<!-- This is not currently enforced. We probably will when we want to stabilise
the API a bit, but for now you can just PR into main and bump the minor version
when you make a breaking change.

## Branch and version management

To keep track of semantic versioning in Wren packages, we maintain a separate long-lived `breaking` branch for the entire repository.

Any change that is backwards-incompatible on **any** of the three packages **must** be made on the `breaking` branch.
To do this, start your branch from `breaking` instead of `main`, and when opening a pull request on GitHub, select `breaking` as the base branch.

![Selecting the `breaking` branch as the base branch when opening a pull request on GitHub](../assets/branches.png)

When making a breaking change in a package, you should increment the minor version (i.e. 0.x.y -> 0.(x+1).0) in that package's `Project.toml` (unless the version of the package has already been incremented in the `breaking` branch, in which case you don't need to do anything).
When making a non-breaking change, you should increment the patch version (i.e. 0.x.y -> 0.x.(y+1)).

If you make a breaking change on a lower-level package (i.e. WrenCore or WrenDists), you will need to increment the versions of the higher-level packages (i.e. Wren, and possibly WrenCore) to reflect the breaking change.
In simple cases all you need to do is to increment the patch version and update the compatibility entry in the `Project.toml`.
Please make sure to also include a changelog entry in the higher-level package (a short one is fine, e.g. "Update compatibility for WrenCore 0.x.y").
-->

## Why a monorepo?

A major reason for the monorepo is to make it easier to develop multiple packages at a time.
Because these packages and their APIs are closely intertwined, a change in one can often necessitate changes in the others.
The monorepo structure makes it possible to run tests (using GitHub Actions) for all packages in the repo at once, and to make sure that changes to the packages are synchronised.

Whilst this can be handled with multiple repositories, for example by using the [`[sources]` section of `Project.toml`](https://pkgdocs.julialang.org/v1/toml-files/#sources-section), this is much more cumbersome.
In particular, it's difficult to iterate quickly on as you have to make a change in one repo, push it, and then update the other repo to point to the new version of the first repo.

Apart from this, there are numerous other benefits of this (this list is probably not even exhaustive):

  - PRs and changes can be reviewed within the context of the entire project, instead of having to jump between different PRs on different repos.
  - It's easier to move code between packages (just do it in one PR, instead of synchronising multiple PRs across multiple repos).
  - It's easier to get started with development as you only need to clone one repo and instantiate the workspace, as opposed to cloning and `Pkg.dev`-ing multiple folders.

Finally, another (less technical) reason for this is simply that the three packages are spiritually part of a single project.
For example, the documentation for Wren (in the `docs` folder) is intended to cover the entire repo, not a specific package.
That's why it lives in the root of the repo, instead of under one of the packages.
This also means that, for example, GitHub issues can be centralised instead of being scattered across multiple repositories.
