---
name: writing-tests
description: Use when writing or changing tests in Wren
---

# Writing tests

## Testing philosophy

When adding new tests, always strive to test user-facing behaviour rather than package internals.

In general, tests should be thought of as enforcing the public API of Wren (i.e. 'what'), rather than the implementation details (i.e. 'how').
Equivalently, if something is not officially guaranteed behaviour by Wren, you should not generally write a test for it.

As an example, if you want to test that `@batch` is doing the correct thing, you should not write tests that check that `batched(...)` is being dispatched to the correct overload.
The exact way in which Wren performs batching is (largely) an implementation detail.
Instead, Wren exposes `@batch force=true for i in N ... end` as a way to semantically express 'this for loop should be vectorised'.

### Exceptions

It is sometimes useful to carry out unit tests on internal functions if this provides extra certainty that higher-level functionality built on top of it is correct.

For example, we have unit tests for the low-level `Expr` transformation functions in WrenCore.
This allows us to be more confident when writing the logic for operations such as `@batch`.

## Orthogonality and minimality

When writing tests, try to (as far as possible) make each test orthogonal to the others.
This means that tests should exercise disjoint sets of functionality.

Furthermore, each of these disjoint sets should be as small as possible.

This means that when a test fails, it should be easy to pinpoint the cause of the failure.
