from pathlib import Path
from setuptools import find_packages, setup

root = Path(__file__).parent

setup(
    name="JLANet",
    version="1.0.0",
    packages=find_packages(include=["hawp", "hawp.*", "evaluation", "evaluation.*"]),
    install_requires=(root / "requirements.txt").read_text(encoding="utf-8").splitlines(),
    package_data={
        "hawp.base.csrc": ["*.cpp", "*.cu", "*.h"],
        "evaluation.EdgeEval": ["*.cc", "*.cpp", "*.h", "*.pyx", "CSA++/*.cc", "CSA++/*.hh", "CSA++/*.h", "include/*.h", "include/*.hh", "Util/*.cc", "Util/*.hh", "Util/*.c"],
        "evaluation.RasterizeLine": ["*.cpp", "*.pyx", "*.hpp"],
    },
)
