"""Masure's Extra-Trees regression, retrained on the LeadingFoil training shapes.

Usage: python extra_trees.py <output directory of train.jl> [query.csv]

Fits one model per Reynolds number on the converged training and validation cases of
cases.csv, with Masure's pipeline and hyperparameters, and writes its predictions for the
test cases to extra_trees_test.csv and, when given, for the points of query.csv (columns
Re,t,eta,kappa,delta,lambda,phi,alpha) to extra_trees_query.csv. Needs numpy and
scikit-learn.

From Masure, K. R. G.: Regression Model of Leading Edge Inflatable Kite Profile
  Aerodynamics. MSc thesis, TU Delft, 2025.
  https://resolver.tudelft.nl/uuid:865d59fc-ccff-462e-9bac-e81725f1c0c9
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["t", "eta", "kappa", "delta", "phi", "lambda", "alpha"]
OUTPUTS = ["cd", "cl", "cm"]


def read_rows(file):
    with open(file) as handle:
        return list(csv.DictReader(handle))


def matrix(rows, columns):
    return np.array([[float(row[column]) for column in columns] for row in rows])


def masure_model():
    trees = ExtraTreesRegressor(n_estimators=130, max_depth=30, max_features="log2",
                                min_samples_split=2, random_state=42, n_jobs=4)
    return Pipeline([("scale", StandardScaler()), ("model", MultiOutputRegressor(trees))])


def write_predictions(file, rows, predictions):
    with open(file, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(rows[0].keys()) + ["cd_trees", "cl_trees", "cm_trees"])
        for row, prediction in zip(rows, predictions):
            writer.writerow(list(row.values()) + list(prediction))


def main(output_dir, query_file=None):
    output_dir = Path(output_dir)
    cases = read_rows(output_dir / "cases.csv")
    queries = read_rows(query_file) if query_file else []
    test_rows, test_predictions, query_predictions = [], [], [None] * len(queries)
    for reynolds in sorted({row["Re"] for row in cases}, key=float):
        at_re = [row for row in cases if row["Re"] == reynolds and row["converged"] == "1"]
        fit_rows = [row for row in at_re if row["set"] != "test"]
        model = masure_model().fit(matrix(fit_rows, FEATURES), matrix(fit_rows, OUTPUTS))
        rows = [row for row in at_re if row["set"] == "test"]
        test_rows += rows
        test_predictions += list(model.predict(matrix(rows, FEATURES)))
        for trees in model["model"].estimators_:
            trees.n_jobs = 1
        polar = matrix(rows[:1], FEATURES).repeat(31, axis=0)
        polar[:, -1] = np.linspace(-10, 20, 31)
        model.predict(polar)
        start = time.perf_counter()
        for _ in range(20):
            model.predict(polar)
        print(f"Re {reynolds}: one 31-angle polar in "
              f"{(time.perf_counter() - start) / 20 * 1e3:.1f} ms")
        indices = [i for i, row in enumerate(queries) if float(row["Re"]) == float(reynolds)]
        if indices:
            predicted = model.predict(matrix([queries[i] for i in indices], FEATURES))
            for i, prediction in zip(indices, predicted):
                query_predictions[i] = prediction
    write_predictions(output_dir / "extra_trees_test.csv", test_rows, test_predictions)
    if queries:
        write_predictions(output_dir / "extra_trees_query.csv", queries, query_predictions)


if __name__ == "__main__":
    main(*sys.argv[1:])
