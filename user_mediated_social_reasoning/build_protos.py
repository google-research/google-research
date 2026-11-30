# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/usr/bin/env python3
"""Generates the `*_pb2.py` modules from the `.proto` schemas.

Run this once after cloning, before using the pipeline or the notebook::

    python -m user_mediated_social_reasoning.build_protos

The generated files (`scenarios/scenario_pb2.py` and
`debrief/output_pb2.py`) are intentionally *not* checked in, because the
generated code is tied to the protobuf runtime version installed in your
environment.

Requires `grpcio-tools` (see requirements.txt).
"""

import pathlib
import sys

_PROTOS = (
    'scenarios/scenario.proto',
    'debrief/output.proto',
)


def _package_root():
  """Returns the directory containing this file."""
  return pathlib.Path(__file__).resolve().parent


def generated_modules_exist():
  """Returns True when every generated `_pb2.py` module is already present."""
  root = _package_root()
  return all(
      (root / proto.replace('.proto', '_pb2.py')).exists() for proto in _PROTOS
  )


def build(force = False):
  """Compiles the project's protos into `_pb2.py` modules.

  Args:
    force: Regenerate even when the `_pb2.py` modules already exist.

  Raises:
    ImportError: If `grpcio-tools` is not installed.
    RuntimeError: If `protoc` reports a failure.
  """
  if not force and generated_modules_exist():
    print('Generated protos already present; nothing to do.')
    return

  try:
    from grpc_tools import protoc  # pylint: disable=g-import-not-at-top
  except ImportError as e:
    raise ImportError(
        'grpcio-tools is required to compile the protos. '
        'Install it with `pip install grpcio-tools`.'
    ) from e

  root = _package_root()
  # Generate with the *parent* of the package as the proto path so that the
  # emitted modules live next to their .proto files.
  include = str(pathlib.Path(protoc.__file__).parent / '_proto')
  for proto in _PROTOS:
    args = [
        'protoc',
        f'--proto_path={root}',
        f'--proto_path={include}',
        f'--python_out={root}',
        str(root / proto),
    ]
    if protoc.main(args) != 0:
      raise RuntimeError(f'protoc failed for {proto}.')
    print(f'Generated {proto.replace(".proto", "_pb2.py")}')


if __name__ == '__main__':
  build(force='--force' in sys.argv)
