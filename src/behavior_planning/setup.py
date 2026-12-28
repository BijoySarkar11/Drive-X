import os
from glob import glob
from setuptools import find_packages, setup

package_name = "behavior_planning"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Bijoy",
    maintainer_email="bijoy@example.com",
    description="Finite-state machine behavior planner for urban driving decisions.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "behavior_planner_node = behavior_planning.behavior_node:main",
        ],
    },
)
