import os
from glob import glob
from setuptools import find_packages, setup

package_name = "vehicle_control"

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
    description="Pure Pursuit steering and PID longitudinal speed/braking control.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "vehicle_control_node = vehicle_control.control_node:main",
            "manual_teleop = vehicle_control.manual_teleop:main",
        ],
    },
)
