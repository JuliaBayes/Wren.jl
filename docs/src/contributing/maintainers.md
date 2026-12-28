# Information for maintainers

This page contains information that's primarily targeted at maintainers.
Users probably don't need to read this page.

## Work from the main repo, not a fork

When making PRs, you will probably have a better experience (e.g. getting docs PR previews) if you work from a branch in the main repo rather than a fork.
This is because PRs from forks have reduced permissions which can prevent some workflows from running (e.g. the docs preview workflow).

## Skipping jobs on CI

The CI setup already tries to be smart about not running unnecessary jobs.
In particular, if your change can't affect a subpackage, then the tests for that subpackage will be skipped.

However, these checks can often be quite conservative.
For example, if you make a change in a docstring in WrenDists, the CI will run all the tests for WrenDists, WrenCore, and Wren.

To prevent this, you can apply further labels to _reduce_ the number of jobs run.
The following labels can be applied to a PR to reduce the number of jobs run:

  - `CI: docs only` will skip all the tests and run only the docs job.
  - `CI: skip WrenDists` will skip the WrenDists tests.
  - `CI: skip WrenCore` will skip the WrenCore tests.
  - `CI: skip Wren` will skip the Wren tests.

Note that this is maintainer-only because only maintainers can apply labels to PRs.

## Tagging new releases

To trigger a release of WrenDists, you can use the usual JuliaRegistrator comment but additionally with `subdir=WrenDists` (likewise for WrenCore and Wren).
Please make sure to include the release notes!
(It's not fatal if you forget, but you'll have to go and change the description of the GitHub release after that.)

```
@JuliaRegistrator register subdir=WrenDists

Release notes:

[...]
```

It can often be the case that you want to simultaneously release a version of two packages from the same repository commit.
For example, this might be because there's a breaking change in WrenCore that necessitated a patch update in Wren.
To do so, write one comment per release.
However, in this scenario, **note that you will need to wait for the WrenCore breaking release to be registered before you can register the Wren release** (since the Wren release will depend on the new version of WrenCore).

## Docs deployment

Everything in this section refers to the 'stable' version of the docs, which is built by the docs workflow whenever a new tag is pushed.
But... a tag of *which* package?

As described above, conceptually the docs are intended to cover the entire repo (i.e. the entire Wren family), not just a single package.
However, due to [the way Documenter.jl works for monorepos](https://documenter.juliadocs.org/stable/man/hosting/#Deploying-from-a-monorepo), it proves easiest for us to deploy the built docs together with new versions of **Wren**.
This means that Documenter generates one version of the docs in the `gh-pages` branch for each newly released tag of Wren.

Releases of WrenCore or WrenDists cannot be directly represented in the built docs.
That means that, for example, if you are looking for the docs corresponding to version X.Y.Z of WrenCore, you will not be able to click on a link in the docs to get there.

However, breaking releases of WrenCore or WrenDists *will* at least necessitate a patch bump in Wren (if only to change the compatibility entry in `Wren/Project.toml`).
Thus, this means that whenever WrenCore or WrenDists have breaking releases, the corresponding docs for those changes will be reflected in the docs for the new release of Wren, even if they don't have their own URLs.

Non-breaking changes in WrenCore or WrenDists will, however, *not* be reflected in the docs automatically, because they do not necessitate a new release of Wren.
**In such cases, it is permissible (and, if there are docs changes, strongly encouraged) to create a new patch release of Wren simply to force the published docs to be updated.**
The corresponding changelog entry in Wren should indicate that the release was made solely to update the built docs.
