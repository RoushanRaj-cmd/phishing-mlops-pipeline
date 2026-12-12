"""Package configuration for phishing-mlops-pipeline."""

from pathlib import Path
from typing import List

from setuptools import find_packages, setup


def get_requirements() -> List[str]:
    req_path = Path(__file__).resolve().parent / "requirements.txt"
    if not req_path.exists():
        return []
    return [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#") and line.strip() != "-e ."
    ]


setup(
    name="phishing-mlops-pipeline",
    version="1.0.0",
    author="Roushan Raj",
    author_email="roushanraj6641@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements(),
)
