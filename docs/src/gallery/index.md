# Index

Example models written in Wren are showcased here, including their source code.
Feel free to browse and try them out!

## The models

```@contents
Pages = filter(f -> endswith(f, ".md") && f != "index.md", readdir())
Depth = 1
```

## For developers

### Testing or benchmarking

Navigate to the `gallery` folder (in the repo root) and run:

```bash
julia --project=. -m WrenGallery --test [--matching REGEX]
julia --project=. -m WrenGallery --bench [--matching REGEX]
```

The `--matching` argument is optional and can be used to filter which models you want to run.

### Adding a new model

If you want to add a new model to this gallery, follow these steps:

 1. Add the model in `gallery/src/my_model/model.jl`.
    (Of course, you are free to choose your own names!)
    Each model (or group of related models) should be defined in its own module.
    See the existing models for examples of how to do this.

 2. Edit `gallery/src/WrenGallery.jl` to include your new model, plus a name, in the `MODELS` list.

 3. Add a docs page.
    Create `docs/src/gallery/my_model.md`, and use [DocumenterSnippets.jl](https://github.com/penelopeysm/DocumenterSnippets.jl) to add the source code of your model to the docs page.
    (Don't copy-paste the source code!)
    You don't need to edit anything else in the docs, as your new file will be automatically picked up.

 4. If you're interested, you can test or benchmark your new model with the instructions above.
    They will be tested (but not benchmarked) as part of Wren's GitHub CI setup.
