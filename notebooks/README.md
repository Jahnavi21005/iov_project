# Notebooks Directory

This folder is intended for interactive Exploratory Data Analysis (EDA) and experimental prototypes.

## Guidelines
1. Raw dataset files must remain stored in `data/raw/` and should never be hardcoded with user-specific paths.
2. Ensure repeatable analysis by setting random seeds where appropriate.
3. Once exploratory pipelines are verified, refactor reusable transformations into `src/preprocess.py` and `src/utils.py`.
