# Boosted HH4b

Back to the [main README](../README.md).

This page covers the two DNNs trained here: the multiclass background morphing and the signal-vs-background classifier.

## Multiclass background morphing

The QCD background is estimated with an ABCD method in the plane of the TXbb of the subleading Higgs candidate and the Higgs mass:

| | mass sideband | mass window |
| --- | --- | --- |
| **high TXbb** | C: `boosted_signal_sideband_region_C` | D: `boosted_signal_region_D` (signal region) |
| **low TXbb** | A: `boosted_control_sideband_region_A` | B: `boosted_control_region_B` |

The morphing DNN is trained from A (denominator) to a neighbouring region (numerator), and applied in PocketCoffea to the region next to D. By default the morphing goes along the TXbb (numerator C, applied to B); with `bkg_morphing_direction: "mass"` in the PocketCoffea config it goes along the mass (numerator B, applied to C).

Since ttbar is not negligible in these regions, the model is a 4-class classifier, so that the ttbar contribution can be subtracted from the data.

### Config

The four classes must have this `lbl` order (the names are only labels):

| `lbl` | Class | Region (TXbb direction) |
| --- | --- | --- |
| 0 | data, numerator | `boosted_signal_sideband_region_C` |
| 1 | data, denominator | `boosted_control_sideband_region_A` |
| 2 | ttbar MC, numerator | `boosted_signal_sideband_region_C` |
| 3 | ttbar MC, denominator | `boosted_control_sideband_region_A` |

Example, shortened from [`boosted_vbf/1e-3_e20drop95_minDelta1em5_boosted_reweighting_btagging_reweight_50GeV_lower_band_wps.yml`](../configs/hh4b_bkg_reweighting/boosted_vbf/1e-3_e20drop95_minDelta1em5_boosted_reweighting_btagging_reweight_50GeV_lower_band_wps.yml):

```yaml
input_variables: bkg_morphing_dnn_boosted_bdt_inputs_50GeV_wps
ML_model: DNN_multiclass_model
data_format: parquet
data_dirs: [/path/to/<pocketcoffea_output>/]

classes:
  data_A:     # numerator data (region C)
    sample: [DATA_JetMET0_HH4bBoosted, DATA_JetMET1_HH4bBoosted]
    region: [boosted_signal_sideband_region_C]
    dataset: [DATA_JetMET0_HH4bBoosted_2024_EraC, ...]
    lbl: 0
  data_B:     # denominator data (region A)
    sample: [DATA_JetMET0_HH4bBoosted, DATA_JetMET1_HH4bBoosted]
    region: [boosted_control_sideband_region_A]
    dataset: [DATA_JetMET0_HH4bBoosted_2024_EraC, ...]
    lbl: 1
  ttbar_A:    # numerator ttbar (region C)
    sample: [TTto2L2Nu, TTtoLNu2Q, TTto4Q]
    region: [boosted_signal_sideband_region_C]
    dataset: [TTto2L2Nu_2024, TTtoLNu2Q_2024, TTto4Q_2024]
    lbl: 2
  ttbar_B:    # denominator ttbar (region A)
    sample: [TTto2L2Nu, TTtoLNu2Q, TTto4Q]
    region: [boosted_control_sideband_region_A]
    dataset: [TTto2L2Nu_2024, TTtoLNu2Q_2024, TTto4Q_2024]
    lbl: 3
```

### The ttbar fraction alpha

The classes are balanced during the training, so the ttbar outputs have to be scaled back by the real fraction of ttbar in data, $\alpha = N_{t\bar{t}} / N_\mathrm{data}$. `ml_alpha` computes it from the PocketCoffea output of the config (the first `data_dirs`, regions of the classes with `lbl` 0 and 1):

```bash
ml_alpha -c <config> [--json alpha.json]
```

```text
region                            N_data      N_ttbar     alpha    MCstat
boosted_signal_region_D             2361        661.3    0.2801    0.0040
boosted_signal_sideband_region_C   21744       2343.8    0.1078    0.0008
boosted_control_region_B           46741      19818.3    0.4240    0.0011
boosted_control_sideband_region_A 545355      60568.0    0.1111    0.0002
```

The value to use is the alpha of the numerator region: C for the TXbb direction (here `0.1078`), B for the mass direction.

**In the config.** Put the value of `ml_alpha` in the training config, either the full value or the one of the
table rounded to 4 decimals (e.g. `0.1061`), with the way the models are combined:

```yaml
morphing_alpha: 0.10612614496381023   # region C
morphing_alpha_den: 0.0               # no ttbar subtraction in the denominator
merge: mean                           # or median
```

`ml_onnx --config` and the k-fold merge then build the morphing weight automatically. As a failsafe, they recompute
the ttbar ratios from the first `data_dirs` of the config and stop if `morphing_alpha` (and a non-zero
`morphing_alpha_den`) is neither **exactly** the value of the training data nor exactly its 4-decimal value of the
table. They also stop if the directory does not
exist, has no DATA/TT coffea outputs, or lacks the numerator or denominator region. Only without `data_dirs` the
check is skipped; `ml_onnx --skip-alpha-check` switches it off. The ttbar ratio is only used for the 4-node
multiclass morphing, never for the binary reweighting.

### Training and merging (recommended)

With `--alpha`, `run_training.sh` computes alpha after the trainings (saved in `<outdir>/alpha.json`) and builds the final ONNX model with the ttbar subtraction:

```bash
# 20 trainings with different seeds
./jobs/run_training.sh -c /full/path/boosted_vbf/<config>.yml -o /full/path/out -n 20 -p 4 --alpha

# or a 20-fold training
./jobs/run_training.sh -c /full/path/boosted_vbf/<config>.yml -o /full/path/out -k 20 -g 8 --cpus 40 --alpha
```

The model to use as `bkg_morphing_dnn` in PocketCoffea is:

- with several seeds: `best_models/average_model_from_onnx.onnx`;
- with k-folds: `kfold_onnx/kfold_morphing_ttbar_subtracted_average.onnx` (or `_median.onnx` with `kfold_onnx: median`, see [K-fold training](kfold_training.md)).

By default there is no ttbar subtraction in the denominator (`alpha_den = 0`); add `--alpha-den-computed` to use the computed alpha of the denominator region.

### Merging by hand

`run_training.sh` does this automatically. By hand, with the settings of the config:

```bash
ml_onnx -i <output_folder>/best_models -c <config_file>
# or explicitly
ml_onnx -i <output_folder>/best_models -c <config_file> -mc -al <alpha_num> -ald <alpha_den> --merge median
```

| Option | Meaning |
| --- | --- |
| `-c` | training config: `input_variables`, `morphing_alpha`, `morphing_alpha_den`, `merge`, `onnx_ratio`, `data_dirs` |
| `-v` | input-variables module, instead of the one of the config (one of the two is required, no default) |
| `-ar` | combine the ratios of the outputs (implied by the multiclass morphing) |
| `-mc` | 4-node multiclass model, in the class order above (implied by `morphing_alpha`) |
| `-al` | alpha of the numerator region (config: `morphing_alpha`) |
| `-ald` | alpha of the denominator region; `0.0` switches off the ttbar subtraction in the denominator |
| `--merge` | `mean` or `median` of the weights of the models (config: `merge`) |

The morphing weight of each model is

$$w = \frac{\mathrm{relu}(r_0 - \alpha\, r_2)}{\mathrm{relu}(r_1 - \alpha_\mathrm{den}\, r_3)},$$

i.e. the ttbar-subtracted data in the numerator region over the (ttbar-subtracted) data in the denominator region,
computed for every model first; the weights are then combined with their mean or median (`merge`). The result is
saved as `best_models/average_model_from_onnx.onnx` (also for the median), which is the `bkg_morphing_dnn` model to
use in PocketCoffea; `best_models/all_ratios_model_onnx.onnx` has the weight of every model. Both are checked against
the input models on random inputs.

`ml_onnx` clips the numerator as above. The k-fold merge (`ml_kfold_merge`) does not clip it in its default model,
`kfold_morphing_ttbar_subtracted_<combination>.onnx`, so that weight can be negative where the ttbar subtraction
overshoots. The clipped weight is saved next to it as `kfold_morphing_ttbar_subtracted_clipped_<combination>.onnx`
(see [K-fold training](kfold_training.md)).

## Signal-vs-background classifier

The boosted signal-vs-background DNN is a multiclass model with the classes QCD (data), ttbar, VBF and ggF, e.g. [`boosted/1e-3_e20drop95_minDelta1em5_boosted_signal_background_classifier_50GeV.yml`](../configs/hh4b_sig_bkg_classifier/boosted/1e-3_e20drop95_minDelta1em5_boosted_signal_background_classifier_50GeV.yml). Its `data_dirs` should point to the PocketCoffea output produced with the morphing model above.

```bash
./jobs/run_training.sh -c /full/path/hh4b_sig_bkg_classifier/boosted/<config>.yml -o /full/path/out
```

The ONNX model to use as `sig_bkg_dnn` in PocketCoffea is `state_dict/model_best_epoch_<n>.onnx`. PocketCoffea saves its four class scores and the `sig_bkg_dnn_score_ggFvsBKG` / `sig_bkg_dnn_score_VBFvsBKG` discriminants, which are used to optimise the signal categories.

### BDT (XGBoost) instead of the DNN

The same classifier can be trained with a boosted decision tree: the config is the DNN one (same `input_variables`,
`classes`, `data_dirs`, weights) with `ML_model: XGB_multiclass_model`, e.g.
[`boosted/xgb_boosted_signal_background_classifier_50GeV_noH2WP_txbbwps.yml`](../configs/hh4b_sig_bkg_classifier/boosted/xgb_boosted_signal_background_classifier_50GeV_noH2WP_txbbwps.yml).
The data loading, the class weights (balanced by weights: set `oversample_split: False`), the log format and the
evaluation plots are the ones of the DNN training, so the output folder looks like a DNN one. One model per
training: k-fold training and `--load-model` are not supported (a clear error is raised).

```bash
cd jobs/
sbatch run_bdt_training.sh boosted/xgb_boosted_signal_background_classifier_50GeV_noH2WP_txbbwps.yml
# with the Optuna search of the hyperparameters (50 trials, then the final training with the best ones)
sbatch run_bdt_training.sh boosted/xgb_boosted_signal_background_classifier_50GeV_noH2WP_txbbwps_optuna.yml
# locally, without a GPU
bash run_bdt_training.sh boosted/xgb_....yml /path/to/out --gpus cpu
```

The common options are reused: `epochs` is the maximum number of rounds (trees per class), `learning_rate` the eta,
`patience`/`min_delta`/`eval_param` the early stopping on the validation set, `gpus` the XGBoost device (`cpu` or the
GPU number). Everything else is in the `bdt_params` dictionary of the config (any `XGBClassifier` argument). The trees
after the best round are removed, so the ONNX model is the best one.

Besides the usual outputs (`logger_*.log`, `history.*`, `input_variables/`, `sig_bkg_bkgkl_all/`, `roc_bkgkl_all/`,
`calibration_bkgkl_all/`, `config_parameters.yml`, `state_dict/model_best_epoch_<n>.onnx`), the BDT writes:

* `state_dict/model_best_epoch_<n>.json`: the native XGBoost model (evaluate it again with `--eval-model <json>`);
* `feature_importance/`: `feature_importance.yml` (gain, total gain, number of splits and cover of each input variable, for
  all the classes and for each class) and the plots of the fraction of the total gain and of the number of splits;
* `training_info.yml`: hyperparameters, best round, sizes and weights of the datasets, losses and accuracies, times;
* with Optuna, `optuna/`: `best_params.yml`, `trials.csv`, `study.db` and the plots of the optimisation history, parameter
  importances and parameter-vs-loss. The search minimises the validation loss (the test events are not used);
  options (`n_trials`, `timeout`, `search_space`, ...) are described in `ml_pytorch/utils/bdt_optuna.py`.

The ONNX model has the interface of the DNN ones (input `InputVariables`, output `Output` with the class
probabilities), so it can be used as `sig_bkg_dnn` in PocketCoffea. The `-999` padding is an ordinary value for the trees.
The export needs `onnxmltools` and the search `optuna` (both in `requirements.txt`); the output is checked against the
BDT when it is written.
