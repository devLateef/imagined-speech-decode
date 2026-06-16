from setuptools import setup, find_packages

setup(
    name="imagined_speech_decoder",
    version="1.0.0",
    author="Lateef Olatayo",
    description="EEG-BCI Assistive Communication with Transfer Learning and LLM",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "pandas>=1.3.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "requests>=2.25.0",
        "mne>=1.0.0",
        "captum>=0.6.0",
        "shap>=0.41.0",
        "lime>=0.2.0",
        "tqdm>=4.64.0",
        "joblib>=1.1.0",
    ],
    extras_require={
        "dev": ["pytest>=6.0", "black>=21.0", "isort>=5.0"],
        "gpu": ["cudatoolkit>=11.0"],
    },
    entry_points={
        "console_scripts": [
            "eeg-train=imagined_speech_decoder.scripts.train:main",
            "eeg-demo=imagined_speech_decoder.scripts.demo:main",
        ],
    },
)