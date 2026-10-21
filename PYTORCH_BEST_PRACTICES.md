# Instructions for agents auditing or writing pytorch code

All of these are important to keep in mind when looking for bugs, issues, or suggesting
code improvements

### Tensor contiguity

As much as possible, tensors should remain *contiguous*.

- If a code line breaks contiguity, this should be flagged as a *potential performance
  issue*
- If a code line errors on *non contiguous tensors*, this is considered a feature.
- If a code line silently takes a tensor from non-contiguous to contiguous, this is
  considered a *potential problem*, and should be flagged. As an example, `reshape` is a
  potential problem. `view` is good.

If code already fulfills this requirement (e.g. it uses `view`) then there is no need to
mention this, only mention this if there is a potential problem.

### Device and DType considerations

All integer dtypes should always be `torch.long`. All tensors passed to functions can be
assumed by function code to be on the `same device`. All dtypes of the float tensors
passed can also be assumed by function code to be `the same`. This is a contract that
applies to all functions in the repo. Code that does not respect it is wrong. If a
function is passed float tensors with different dtypes, or int tensors that are not
`torch.long`, or tensors in different devices, this should be flagged as a bug. In other
words, code that passes mixed float dtypes is the caller's bug.
