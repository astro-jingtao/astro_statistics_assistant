"""Setuptools packaging for the asa library (src layout)."""

from setuptools import find_packages, setup

setup(
    name="asa",
    version="1.0",
    author="Tao Jing, Qinglin Ma",
    author_email="tao.jing.astro@gmail.com",
    description="astro statistic assistant",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "scipy",
        "matplotlib",
        "pandas",
        "astropy",
        "statsmodels",
        "scikit-learn>=1.6",
        "emcee",
        "numpyencoder",
    ],
    package_data={
        "asa.skills": [
            "SKILL-DEPLOY.md",
            "*/meta.yaml",
            "*/skill/*.md",
            "*/skill/references/*.md",
        ]
    },
)
