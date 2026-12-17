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

"""Setup expanded_opencontrails package."""

import pathlib
import setuptools

here = pathlib.Path(__file__).parent.resolve()
requirements = [
    line.strip()
    for line in (
        (here / "requirements.txt").read_text(encoding="utf-8").splitlines()
    )
    if line.strip() and not line.startswith("#")
]

long_description = ""
readme_path = here / "README.md"
if readme_path.exists():
  long_description = readme_path.read_text(encoding="utf-8")

setuptools.setup(
    name="expanded_opencontrails",
    version="0.1.0",
    description=(
        "Satpy false color schemes and I/O utilities for Expanded OpenContrails"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="Apache 2.0",
    author="Google Research",
    url="https://github.com/google-research/google-research/tree/master/contrails/expanded_opencontrails",
    package_dir={"contrails.expanded_opencontrails": "."},
    packages=["contrails.expanded_opencontrails"],
    package_data={
        "contrails.expanded_opencontrails": [
            "etc/composites/*.yaml",
            "etc/enhancements/*.yaml",
        ],
    },
    include_package_data=True,
    install_requires=requirements,
    entry_points={
        "satpy.composites": [
            "expanded_opencontrails = contrails.expanded_opencontrails",
        ],
        "satpy.enhancements": [
            "expanded_opencontrails = contrails.expanded_opencontrails",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Atmospheric Science",
    ],
)
