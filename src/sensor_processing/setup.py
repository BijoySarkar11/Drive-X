import os
from glob import glob
from setuptools import find_packages, setup

package_name = "sensor_processing"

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
    description="LiDAR preprocessing, ground removal, Euclidean clustering, and 3D obstacle extraction.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "lidar_processor_node = sensor_processing.lidar_processor_node:main",
        ],
    },
)
