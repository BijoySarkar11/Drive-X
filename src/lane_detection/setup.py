import os
from glob import glob
from setuptools import find_packages, setup

package_name = "lane_detection"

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
    description="OpenCV lane boundary, lane center, lateral offset, and curvature estimation.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "lane_detector_node = lane_detection.lane_detector_node:main",
        ],
    },
)
