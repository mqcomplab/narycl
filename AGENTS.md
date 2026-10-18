# Instructions for agents improving or auditing the codebase

## Important to keep in mind when looking for bugs, issues, or suggesting code improvements

### Latent bugs

If there are "latent bugs", code sections that currently doesn't produce wrong output,
but that could lead to errors in the future, state that these are *latent* and not
*actual* bugs. Don't report these bugs on the same group as actual bugs. Report them
separately, in the same message, but a different section.

### Untested code paths

The fact that a code path is "untested" in the current test suite, or "unused" in the
current repo is *not a bug*. For sure it is much better for coverage to be high, but if
there is preexisting code *already written* (that hasn't been added in the current
context), that you believe to be correct, but is untested or unused, do *not* report it
as a problem.

### No edits during review

When asked to review code or answer a question about a possible fix, do not modify repo
files. Report the finding and the suggested patch as text, even when editing would let
you verify a fix empirically.

To verify a proposed change, copy the file to the scratchpad and patch the copy, or
drive the difference from the test harness, never the working tree. Ask first if a real
edit is genuinely required. Also avoid `git stash` in a repo with the user's uncommitted
work.

## Writing tests

When adding a new test file, start with a comment line that says "# NOTE: AI written
test file". When adding tests to an already existing test file, preface each of your
tests with a comment "# NOTE: AI written test".

Make sure all tests pass mypy. All functions have to be annotated with the correct
arguments and return values.

When testing whether something raises or not an exception, *never match against the
exception string*, only check the specific exception class.

## Important to keep in mind when writing new code

Keep your code *simple*, as simple as possible, and *readable*. All your code will have
to be read and maintained by humans, not AI agents.

Never ever use unicode in comments or identifiers. The source code must remain 100%
ASCII.

Never perform multiple assignments in the same line, for example:

```python
# Wrong:
a, b = fn_0(input), fn_1(input)

# Correct:
a = fn_0(input)
b = fn_1(input)
```

### Extracting out functions

Don't extract out functions that are 1 or 2 loc, unless you have to reuse them many
times (~4 or more times) across one file, or many different files.

### Comments

Code should be understandable *with no comments* or only *very very few, terse
comments*. Comments are almost never necessary if your code is well written. The code
should be self-explanatory. If there is a comment in the code that you have not written,
assume it is necessary, since it was written by a human for human understanding. Even
then, if you think the comment is factually incorrect or stale, say so.

### Python good practices

Avoid multiple composed list comprehensions, dict comprehensions, and generator
expressions. Compose them only if this can be done in a single line.

Never use `match` as a variable name. Use `_match` instead for short lived locals if you
need, for long-lived locals use something else.

Helpers that are only used by the class they are defined in should be `_private`.
All attributes should be `_private`. Expose attributes only as `@property`. Prefer
read-only attributes.

Minimize state as much as possible. When choosing between something that could be
marginally faster, and something a tiny bit slower with less or no state, *prioritize
a stateless design*.

## Import conventions

Import order doesn't need to be alphabetical, but the following template should
be respected as much as possible:

```python
import math
import itertools
...  # Other stdlib imports, blank line after

import torch
import numpy as np
... # Other external imports, blank line after

import <pkg>.defaults
import <pkg>.utils
...  # Other imports internal to the package, blank line after
```
