from setuptools import find_packages, setup

NAME = "rover_replay"
setup(
    name=NAME,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    package_data={NAME: ["profiles/*.json"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + NAME]),
        ("share/" + NAME, ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=False,
    maintainer="CU Rover Team",
    maintainer_email="curoverteam@colorado.edu",
    description="Deterministic rover experiments on generated or recorded inputs",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": ["rover_replay = rover_replay.cli:main"]},
)
