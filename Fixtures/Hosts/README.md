# Host fixtures

These fixtures exercise MLXUIKit's public API before each runtime tag. Each host
has a directory with its bundled `.cat` routines and a `tools.json` array. A tool
entry has a name, description, approval flag and a map of string parameters to
descriptions. Tests register stub actions and approve workflow requests so the
fixtures can run without a host app or downloaded models.

This repository is public. Include only routines, tool descriptions and sample
data you are comfortable publishing. Keep host implementation code in the host
repository.
