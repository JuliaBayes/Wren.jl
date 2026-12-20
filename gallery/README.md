## Gallery

This package stores a collection of models which:

  - are displayed in the gallery section in the documentation;
  - are tested in CI;
  - and can be benchmarked.

To run tests locally, run this from the `gallery` folder:

```bash
julia --project=. -m WrenGallery --test [--matching REGEX]
```

To benchmark locally:

```bash
julia --project=. -m WrenGallery --bench [--matching REGEX]
```

In both cases you can optionally pass a regular expression to filter which models are tested/benchmarked.
The names of the models are tabulated in `src/WrenGallery.jl`.
