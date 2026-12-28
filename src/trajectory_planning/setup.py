import os
from glob import glob
from setuptools import find_packages, setup

package_name = "trajectory_planning"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml") + glob("config/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Bijoy",
    maintainer_email="bijoy@example.com",
    description="Global waypoint routing, local trajectory generation, speed profiling, and collision checking.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "waypoint_planner_node = trajectory_planning.waypoint_planner_node:main",
        ],
    },
)
