#!/usr/bin/env python3
"""Nested patient validation on simulated image features and expression maps.

Run python examples/nested.py to print a CSV with one row per patient and
selection criterion. The simulation illustrates the workflow only.
"""

import csv
from pathlib import Path
from statistics import fmean
import sys
from typing import NamedTuple

import numpy as np

if __name__ == "__main__":
    # Allow execution from a source checkout before installation.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spatialresbench.maps import edges, scores, smooth
from spatialresbench.models import fit_ridge, select_model

PENALTIES = (0.1, 1.0, 10.0, 100.0)
WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
CRITERIA = ("section_r", "adjacent_r")
# Candidate names sort by penalty, then smoothing weight, for exact ties.
CANDIDATES = {f"p{i}_w{j}": (p, w)
              for i, p in enumerate(PENALTIES) for j, w in enumerate(WEIGHTS)}


class Section(NamedTuple):
    features: np.ndarray
    expression: np.ndarray
    pairs: np.ndarray


def simulate(seed=271):
    """Generate five patients with one or two sections and three target genes."""
    rng = np.random.default_rng(seed)
    coords = np.indices((6, 6)).reshape(2, -1).T
    pairs = edges(coords, grid="square")
    row, col = coords.T
    coefficients = np.array([[1., .8, -.9], [.2, -.3, .5], [.5, .15, .2]])
    patients = {}
    for i, n_sections in enumerate((1, 2, 1, 2, 1)):
        boundary = rng.uniform(2., 4.)
        slides = []
        for _ in range(n_sections):
            broad = np.tanh(col - boundary + .15 * row)
            fine = np.sin(2.4 * row + col + rng.uniform(0., 2.))
            latent = np.column_stack((broad, fine, rng.normal(size=len(coords))))
            features = latent + rng.normal(0., .55, latent.shape)
            expression = latent @ coefficients + rng.normal(0., .4, (len(coords), 3))
            slides.append(Section(features, expression, pairs))
        patients[f"P{i+1}"] = slides
    return patients


def fit(training, penalty):
    """Fit one readout using every training spot, keeping slide boundaries for scoring."""
    slides = [slide for group in training.values() for slide in group]
    x = np.vstack([slide.features for slide in slides])
    y = np.vstack([slide.expression for slide in slides])
    return fit_ridge(x, y, penalty=penalty)


def validation_scores(training):
    """Leave out all sections of one inner patient at a time."""
    rows = []
    for patient, validation in training.items():
        inner = {p: slides for p, slides in training.items() if p != patient}
        for i, penalty in enumerate(PENALTIES):
            model = fit(inner, penalty)
            for slide_id, slide in enumerate(validation):
                raw = model.predict(slide.features)
                for j, weight in enumerate(WEIGHTS):
                    prediction = smooth(raw, slide.pairs, weight)
                    metrics = scores(slide.expression, prediction, slide.pairs)
                    rows.append(dict(group=patient, slide=slide_id, model=f"p{i}_w{j}", **metrics))
    return rows


def evaluate_fold(patients, held_out):
    """Select on inner patients, refit on the outer training set and score unseen tissue."""
    training = {p: slides for p, slides in patients.items() if p != held_out}
    if held_out not in patients or len(training) < 2:
        raise ValueError("Choose one test patient and at least two training patients.")
    validation = validation_scores(training)
    choices = {criterion: select_model(validation, criterion, held_out_groups=[held_out])
               for criterion in CRITERIA}
    results = []
    for criterion, (winner, means) in choices.items():
        penalty, weight = CANDIDATES[winner]
        model = fit(training, penalty)
        per_slide = []
        for slide in patients[held_out]:
            prediction = smooth(model.predict(slide.features), slide.pairs, weight)
            per_slide.append(scores(slide.expression, prediction, slide.pairs))
        # A patient's reported score gives each of their sections equal weight.
        test = {k: fmean(r[k] for r in per_slide) for k in per_slide[0]}
        results.append(dict(patient=held_out, sections=len(per_slide), criterion=criterion,
                            penalty=penalty, weight=weight, validation_score=means[winner], **test))
    return results


def main():
    patients = simulate()
    rows = [row for patient in patients for row in evaluate_fold(patients, patient)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
