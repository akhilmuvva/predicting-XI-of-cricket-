# 🏏 Predicting a Cricket Playing XI

A neural network that picks a **balanced playing XI** optimised for winning, based on player statistics.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akhilmuvva/predicting-XI-of-cricket-/blob/main/playing_11.ipynb)

## How it works
1. **Data**: player stats (matches, batting and bowling numbers, role), fetched via `pycricbuzz` (demo data).
2. **Features**: player role label-encoded; features standardised with `StandardScaler`.
3. **Model**: Dense(64) → Dropout → Dense(32) → sigmoid output, trained with balanced class weights.
4. **Selection**: predicts each squad player's probability of making the XI, then picks 11 while meeting role limits (min 4 batsmen, 1 wicketkeeper, 2 all-rounders, 4 bowlers).

## Tech stack
Python · TensorFlow / Keras · scikit-learn · Pandas · NumPy

## Run it
```bash
pip install -r requirements.txt
```
Then open `playing_11.ipynb` and run all cells.
