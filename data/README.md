# Data

This project uses the dataset from the Kaggle competition
**[KAChallenges Series 1: Classifying Math Problems](https://www.kaggle.com/competitions/classification-of-math-problems-by-kasut-academy)**
(Kasut Academy). The dataset is owned by the competition host and is **not redistributed** in this repository.

## Download

Using the [Kaggle CLI](https://github.com/Kaggle/kaggle-api):

```bash
kaggle competitions download -c classification-of-math-problems-by-kasut-academy
# unzip the archive into this folder so you have data/train.csv and data/test.csv
```

## Files
- `train.csv` — columns: `Question`, `label` (10,189 rows)
- `test.csv` — columns: `id`, `Question` (3,044 rows)
- `sample_submission.csv` — the expected submission format

## Labels
`0` Algebra · `1` Geometry & Trigonometry · `2` Calculus & Analysis · `3` Probability & Statistics · `4` Number Theory · `5` Combinatorics & Discrete Math · `6` Linear Algebra · `7` Abstract Algebra & Topology
