"""Input from the .npy matrices of AnalysisConfigs (data_format: npy).

The matrices are made by utils_configs/plot/columns_npy_cache.py of AnalysisConfigs (e.g. with
scripts/iterate_cdf_wps_lead_ge_sub.py): one structured array per category, one row per event,

    <npy_dir>/<label>_<hash>/<category>.npy    (fields: the columns, e.g. JetGoodVBFGood_pt_0, weight, dataset_index)
                            /meta.json         (dataset_names[category]: the datasets of dataset_index)

Differences with the parquet files:
  * the weights are already divided by the sum of genweights of their dataset (not divided again here);
  * the jagged collections are split into <collection>_<field>_<position> (2 positions);
  * the matrix of a category is found by its datasets: the one whose dataset_names hold all the datasets of the class;
  * with cut_sub_above_lead the events with HiggsLeading_btagBBTXbb_5wp < HiggsSubLeading_btagBBTXbb_rescaled_wp are removed,
    as the PocketCoffea option of the same name (no effect in the high-TXbb regions).
"""
import glob
import json
import logging
import math
import os

import numpy as np

logger = logging.getLogger(__name__)

DATASET_COLUMN = "dataset_index"
LEAD_WP = "HiggsLeading_btagBBTXbb_5wp"
SUB_WP = "HiggsSubLeading_btagBBTXbb_rescaled_wp"


def find_matrix(npy_dir, region, datasets):
    """(path, dataset names of dataset_index) of the matrix of ``region`` that holds all the ``datasets``."""
    found = []
    for meta_path in sorted(glob.glob(os.path.join(npy_dir, "*", "meta.json"))):
        with open(meta_path) as f:
            names = json.load(f).get("dataset_names", {}).get(region)
        if names and set(datasets) <= set(names):
            found.append((os.path.join(os.path.dirname(meta_path), f"{region}.npy"), names))
    if len(found) != 1:
        raise ValueError(
            f"Expected one matrix of {region} with the datasets {datasets} in {npy_dir}, found "
            f"{[p for p, _ in found]} (matrices without dataset_index are not used)"
        )
    return found[0]


def load_region(npy_dir, region, datasets, cut_sub_above_lead):
    """Events of the ``datasets`` in ``region``: (structured array, dataset name of every event)."""
    path, names = find_matrix(npy_dir, region, datasets)
    matrix = np.load(path)
    keep = np.isin(matrix[DATASET_COLUMN], [names.index(d) for d in datasets])
    logger.info(f"{path}: {int(keep.sum())} of {len(keep)} events of the datasets {datasets}")
    if cut_sub_above_lead:
        passed = matrix[LEAD_WP] >= matrix[SUB_WP]
        logger.info(f"cut_sub_above_lead: {int((keep & passed).sum())} of {int(keep.sum())} events kept")
        keep &= passed
    matrix = matrix[keep]
    return matrix, np.asarray(names)[matrix[DATASET_COLUMN]]


def column(matrix, name):
    """Input variable ``name`` of the training (<collection>_<field>:<position> for the jagged ones) from the matrix."""
    field = name.replace(":", "_") if ":" in name else name
    if field not in matrix.dtype.names:
        raise ValueError(f"Input variable {name} ({field}) not in the matrix. Available: {matrix.dtype.names}")
    return matrix[field]


def compute_alpha_npy(cfg, regions):
    """{region: (N_data, N_ttbar, alpha, MC-stat error of alpha)} from the matrices, after cut_sub_above_lead, for the regions
    of the classes of the config: N_data from the class with lbl 0 or 1 of the region, N_ttbar from its other class."""
    classes = list(cfg.classes.values())
    out = {}
    for region in regions:
        in_region = [c for c in classes if region in c.region]
        data = [c for c in in_region if int(c.lbl) in (0, 1)]
        ttbar = [c for c in in_region if int(c.lbl) not in (0, 1)]
        if len(data) != 1 or len(ttbar) != 1:
            raise ValueError(f"Region {region}: expected one data class (lbl 0 or 1) and one ttbar class in the config")
        cut = bool(cfg.get("cut_sub_above_lead", False))
        n_data = float(load_region(cfg.npy_dir, region, list(data[0].dataset), cut)[0]["weight"].sum())
        w_tt = load_region(cfg.npy_dir, region, list(ttbar[0].dataset), cut)[0]["weight"].astype(np.float64)
        out[region] = (n_data, float(w_tt.sum()), float(w_tt.sum()) / n_data, math.sqrt(float((w_tt**2).sum())) / n_data)
    return out
