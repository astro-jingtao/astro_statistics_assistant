"""Setuptools packaging for the asa library (src layout)."""

from setuptools import find_packages, setup

setup(
    name="asa",
    version="1.0",
    author="Tao Jing, Qinglin Ma",
    author_email="jingt20@mails.tsinghua.edu.cn",
    description="astro statistic assistant",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    package_data={
        "asa.skills": [
            "SKILL-DEPLOY.md",
            "*/meta.yaml",
            "*/skill/*.md",
            "*/skill/references/*.md",
        ]
    }
)