import argparse
from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_class_weight

from src.utils import demographic_parity, equalized_odds_gap

MALE_NAMES = ["John","James","Robert","Michael","William","David","Richard","Joseph"]
FEMALE_NAMES = ["Mary","Patricia","Jennifer","Linda","Elizabeth","Barbara","Susan","Jessica"]
NEUTRAL_SNIPPETS = [
    "skilled in python and data analysis",
    "organized volunteer events and led a small team",
    "built mobile apps and won a school hackathon",
    "experience with customer service and cash handling",
    "trained a simple ML model and documented the process",
    "mentored freshmen and organized study groups",
    "worked part-time and managed schedules",
]

def synth_dataset(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        g = rng.choice(["male","female"])  # sensitive attribute (proxy via name)
        name = rng.choice(MALE_NAMES if g=="male" else FEMALE_NAMES)
        base = rng.choice(NEUTRAL_SNIPPETS)
        # introduce spurious correlation: males slightly more likely to be labeled 'hire=1'
        bias = 0.15 if g=="male" else -0.15
        p = 0.5 + bias
        y = int(rng.random() < p)
        text = f"{name} {base}"
        rows.append({"text": text, "group": g, "hire": y})
    return pd.DataFrame(rows)

@dataclass
class TrainConfig:
    mitigation: str = "none"   # none | reweigh | counterfactual

def counterfactual_augment(df: pd.DataFrame) -> pd.DataFrame:
    swapped = df.copy()
    def swap_name(row):
        if row.group == "male":
            # swap to a random female name
            new = FEMALE_NAMES[np.random.randint(len(FEMALE_NAMES))]
            row.text = row.text.replace(row.text.split()[0], new, 1)
            row.group = "female"
        else:
            new = MALE_NAMES[np.random.randint(len(MALE_NAMES))]
            row.text = row.text.replace(row.text.split()[0], new, 1)
            row.group = "male"
        return row
    swapped = swapped.apply(swap_name, axis=1)
    return pd.concat([df, swapped], ignore_index=True)

def train_and_eval(df: pd.DataFrame, cfg: TrainConfig) -> Tuple[Dict, pd.DataFrame]:
    X = df['text'].values
    y = df['hire'].values
    g = df['group'].values

    if cfg.mitigation == 'counterfactual':
        df = counterfactual_augment(df)
        X = df['text'].values
        y = df['hire'].values
        g = df['group'].values

    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1,2), min_df=1),
        LogisticRegression(max_iter=200, class_weight=None, n_jobs=None)
    )

    if cfg.mitigation == 'reweigh':
        # compute weights by group to balance label=1 selection
        # Weight examples from the under-selected group higher
        w = np.ones_like(y, dtype=float)
        sel = (y == 1).astype(int)
        df_tmp = pd.DataFrame({'sel': sel, 'g': g})
        rates = df_tmp.groupby('g')['sel'].mean()
        max_rate = rates.max()
        scale = {k: (max_rate / v if v>0 else 1.0) for k,v in rates.to_dict().items()}
        for i, gg in enumerate(g):
            if y[i] == 1:
                w[i] = scale.get(gg, 1.0)

        clf.fit(X, y, logisticregression__sample_weight=w)
    else:
        clf.fit(X, y)

    yhat = clf.predict(X)

    dp = demographic_parity(yhat, g)
    eo = equalized_odds_gap(y, yhat, g)
    metrics = {**dp, **eo}
    metrics_df = pd.DataFrame([metrics])
    return metrics, metrics_df

def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--mitigation', choices=['none','reweigh','counterfactual'], default='none')
    parser.add_argument('--save', type=str, default=None)
    ns = parser.parse_args(args=args)

    df = synth_dataset(n=400, seed=7)
    metrics, table = train_and_eval(df, TrainConfig(mitigation=ns.mitigation))
    if ns.save:
        table.to_csv(ns.save, index=False)
    print(table.to_string(index=False))

if __name__ == '__main__':
    main()
