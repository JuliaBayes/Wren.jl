# Testing

```@meta
Draft = false
```

As part of writing good code, you should (in general) ensure that your changes are covered by tests.
However, there are many ways to approach this, some of which are more appropriate than others!

This page describes how to test, and more importantly, the philosophy that we adopt with testing in Wren.

## Running tests

You can do this the traditional way with `]test` from the Julia REPL in each package one by one.

Note that when adding tests, you should ensure that each test file is self-contained.

This means, for example, you should _not_ import some identifier in `test/runtests.jl`, and then use it in a different file `test/foo.jl` that is included in `test/runtests.jl`.
That would mean that if you were to run `test/foo.jl` on its own, it would not be able to see that identifier.

The reason for this is to make sure that each test file can be run independently, e.g. with [TestPicker.jl](https://github.com/theogf/TestPicker.jl).
TestPicker is a really useful tool for development as it allows you to save a _lot_ of time when running tests.
To do so, first install TestPicker (e.g. in your global Julia environment), launch the Julia REPL with the package environment, and then press `!` from the Julia REPL.
This will prompt you to select a file that you want to run.

Having test files be independent also allows WrenDists tests to be run in parallel using [ParallelTestRunner.jl](https://github.com/JuliaTesting/ParallelTestRunner.jl).

## Writing tests

The **ideal** test in Wren:

 1. is scoped to be as small as possible, i.e., does not test multiple things at the same time;
 2. is orthogonal to other tests, i.e. does not test the same thing as another test; and
 3. exercises behaviour that is *externally visible to a user of Wren*.

The first two points above are quite self-explanatory.
Suppose we have five facts about Wren that we want to test.
As a very trivial example, maybe we have 'it doesn't crash on a model without parameters', 'you can return a value from a model', etc.
Ideally, we would therefore have five different tests that check these properties individually, instead of one test that checks all of them.
This way, when a test fails, you can pinpoint exactly what failed.

### Write high-level tests

However, the third point is less obvious.
Let's demonstrate this with an actual example from Wren, namely what happens when we mutate a tracked quantity:

```@example mutating-tracked-quantity
using WrenCore, WrenDists

@wren function f()
    x ~ Normal()
    @track y = [0.0]
    y[1] = 1.0
end
```

When we evaluate this model, do we get a tracked `y` of `[0.0]` or `[1.0]`?

```@example mutating-tracked-quantity
tracked_quantities(f())
```

Well, it turns out that you _can_ post-hoc mutate tracked quantities.
Let's test this!
There are a couple of ways of doing this:

 1. Write exactly what we did above.
 2. Find the function that stores tracked quantities (it's, as of the time of writing, called `WrenCore.accumulate_tq!!`), and test that it doesn't copy the input.

It should not come as a surprise to hear that **the first is much better**, even though both test the same thing, and _arguably_ testing at a higher level introduces more ways in which the test can fail (thus violating the point about making tests as narrow as possible).

The reason for this is because we view tests as not just verification of correct behaviour, but rather the verification of behaviour a user can expect to see.
In particular, a user is really unlikely to be calling `accumulate_tq!!` by themselves.
There's no real reason why WrenCore needs to *guarantee* the exact way that `accumulate_tq!!` works.
In contrast, a user might well mutate a tracked quantity in a model; and we *should* guarantee that property, regardless of how it's implemented under the hood.

In summary, you should test for **what behaviour a user can encounter**, rather than **why that behaviour occurs**.
In many compiled languages, this is even stricter because a test library cannot access functions that are not exported.
The fact that Julia lets you call internal details of a library doesn't mean that you *should*!

Writing tests that are at a higher level also forces us to be critical about whether code is really needed.
If you've written code that catches an edge case but you can't find a way for a user to trigger it, is that code *really* needed?
This is related to the notion of *code coverage*.
It's common to try to maximise coverage by adding tests that are really pointless.
(AI agents are *particularly* good at doing so.)
However, it's just straight up better to improve code coverage by deleting code that is invisible to users.

### Sometimes write low-level tests

While the above is a good general principle to hold, there are times where it would be justified to add low-level tests for internal functions.

The main example is when internal functions form part of a complicated web of logic, and being able to assert properties about the inputs/outputs of internal functions allows us to more easily reason about the code that uses it.
For example, in WrenCore there are many low-level helpers for manipulating `Expr`s.
These are easy to unit test and doing so helps us be more confident in higher-level features like `@batch`.
