"""On-the-fly evaluation of the background morphing weight when loading the
parquet files.

PocketCoffea (AnalysisConfigs, configs/HH4b_common/workflow_common.py) runs the
morphing ONNX model on every event and multiplies its output into the event
weight of the DATA in the ``*_postW`` categories, which are otherwise identical
to the categories without ``_postW``. To avoid a full PocketCoffea rerun only
to get these weights, the same model is evaluated here on the columns of the
category without ``_postW`` (e.g. ``boosted_control_region_B`` instead of
``boosted_control_region_B_postW``) and its output is multiplied into the
``weight`` column.

The inputs are built as in ``extract_inputs`` / ``get_dnn_prediction`` of
AnalysisConfigs (utils_configs/dnn_evaluation_functions.py):
  * the input variables are a ``{name: [collection, feature(, scale)]}`` dict,
    the same as ``bkg_morphing_dnn_input_variables`` of the PocketCoffea config;
  * missing values (None, or objects an event does not have for
    ``"<collection>:<position>"``) are set to ``pad_value``;
  * with a scale containing "log" the input is ``log(x + 1)`` (also of the
    padded values, as in PocketCoffea);
  * if the model has an input named ``event`` (k-fold model with
    ``kfold_onnx: event``) it gets the int64 event number.
"""
import hashlib
import importlib
import logging
import re

import awkward as ak
import numpy as np

logger = logging.getLogger(__name__)


def resolve_morphing_input_variables(input_variables):
    """The ``{name: [collection, feature(, scale)]}`` dict of the morphing
    inputs, from the name of a module in ml_pytorch/defaults/ (its
    ``dnn_input_variables``) or from a mapping given directly."""
    if isinstance(input_variables, str):
        module = importlib.import_module(f"ml_pytorch.defaults.{input_variables}")
        return dict(module.dnn_input_variables)
    from omegaconf import OmegaConf

    if OmegaConf.is_config(input_variables):
        input_variables = OmegaConf.to_container(input_variables, resolve=True)
    if not isinstance(input_variables, dict):
        raise ValueError(
            "bkg_morphing_input_variables must be the name of a module in "
            "ml_pytorch/defaults/ or a {name: [collection, feature]} mapping, "
            f"got {input_variables!r}"
        )
    return dict(input_variables)


def make_session(onnx_path):
    """ONNX runtime session of the model. If the model was saved with a newer
    IR version than this onnxruntime supports (e.g. exported in a newer
    environment), the IR version is lowered to the supported one: the
    operators (opset) are unchanged, so the model gives the same outputs as
    long as it does not use features of the newer IR version, otherwise the
    loading still fails."""
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]
    try:
        return ort.InferenceSession(onnx_path, sess_options=sess_options, providers=providers)
    except Exception as e:
        match = re.search(r"Unsupported model IR version: (\d+), max supported IR version: (\d+)", str(e))
        if not match:
            raise
        import onnx

        model = onnx.load(onnx_path)
        model.ir_version = int(match.group(2))
        logger.warning(
            f"{onnx_path} has IR version {match.group(1)}, not supported by onnxruntime "
            f"{ort.__version__}: loading it with IR version {match.group(2)}"
        )
        return ort.InferenceSession(
            model.SerializeToString(), sess_options=sess_options, providers=providers
        )


def file_sha256(path):
    """Hash of a file, to invalidate the k-fold cache if the model changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class BkgMorphing:
    """ONNX morphing model and the parquet columns it needs."""

    def __init__(self, onnx_path, input_variables, pad_value, run2=False, event_column="events_event"):
        # imported here: tools imports dataset, which imports this module
        from ml_pytorch.utils.tools import create_DNN_columns_list

        self.onnx_path = onnx_path
        self.pad_value = pad_value
        self.event_column = event_column

        variables = resolve_morphing_input_variables(input_variables)
        # parquet column of every input, built as for the training inputs
        # (create_DNN_columns_list), plus its scale (e.g. "log")
        names = create_DNN_columns_list(
            run2, {k: list(v[:2]) for k, v in variables.items()}
        )
        self.inputs = []  # (column, position or None, scale)
        for name, attributes in zip(names, variables.values()):
            scale = attributes[2] if len(attributes) > 2 else None
            if ":" in name:
                column, pos = name.split(":")
                self.inputs.append((column, int(pos), scale))
            else:
                self.inputs.append((name, None, scale))

        self.session = make_session(onnx_path)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.needs_event = "event" in self.input_names

        n_features = self.session.get_inputs()[0].shape[-1]
        if isinstance(n_features, int) and n_features != len(self.inputs):
            raise ValueError(
                f"The morphing model {onnx_path} takes {n_features} input features "
                f"but bkg_morphing_input_variables has {len(self.inputs)}"
            )
        logger.info(
            f"Background morphing model {onnx_path}: inputs {self.input_names}, "
            f"outputs {self.output_names}, {len(self.inputs)} input variables"
        )

    @property
    def columns(self):
        """Parquet columns to read to evaluate the model."""
        cols = [c for c, _, _ in self.inputs]
        if self.needs_event:
            cols.append(self.event_column)
        return list(dict.fromkeys(cols))

    def _feature(self, array, column, pos, scale):
        if pos is None:
            values = array[column]
        else:
            # empty list for the events with fewer objects -> None -> pad_value
            values = ak.firsts(array[column][:, pos : pos + 1])
        values = np.asarray(
            ak.to_numpy(ak.fill_none(values, self.pad_value)), dtype=np.float32
        )
        if values.ndim != 1:
            raise ValueError(
                f"Morphing input {column}{'' if pos is None else f':{pos}'} is not "
                f"one value per event (shape {values.shape}): select an object "
                "with <collection>:<position>"
            )
        if scale and "log" in scale:
            values = np.log(values + 1).astype(np.float32)
        return values

    def weights(self, array):
        """Morphing weight of every event of ``array`` (the awkward array of
        the parquet columns, see ``columns``)."""
        missing = [c for c in self.columns if c not in array.fields]
        if missing:
            raise ValueError(f"Columns needed by the morphing model not found: {missing}")
        inputs = np.stack(
            [self._feature(array, *x) for x in self.inputs], axis=-1
        )
        return self._run(inputs, ak.to_numpy(array[self.event_column]) if self.needs_event else None)

    def weights_matrix(self, matrix):
        """Morphing weight of every event of a structured array of the .npy matrices (data_format npy), whose jagged
        collections are split into <column>_<position> and already padded with the pad value."""
        features = []
        for column, pos, scale in self.inputs:
            field = column if pos is None else f"{column}_{pos}"
            if field not in matrix.dtype.names:
                raise ValueError(f"Column {field} needed by the morphing model not found in the matrix")
            values = np.asarray(matrix[field], dtype=np.float32)
            if scale and "log" in scale:
                values = np.log(values + 1).astype(np.float32)
            features.append(values)
        return self._run(np.stack(features, axis=-1), matrix[self.event_column] if self.needs_event else None)

    def _run(self, inputs, events=None):
        feed = {self.input_names[0]: inputs}
        if self.needs_event:
            feed["event"] = np.asarray(events, dtype=np.int64)
        output = np.asarray(self.session.run(self.output_names, feed)[0])
        weights = output.reshape(len(inputs), -1)
        if weights.shape[1] != 1:
            raise ValueError(
                f"The morphing model must give one weight per event, got output shape {output.shape}"
            )
        weights = weights[:, 0].astype(np.float64)
        if not np.all(np.isfinite(weights)):
            raise ValueError(
                f"{int((~np.isfinite(weights)).sum())} non-finite morphing weights"
            )
        return weights


def morphing_regions(value, class_regions, class_name):
    """Regions of a class whose events get the morphing weight: all of them
    for ``True``, none for ``False``/``None``, or the given list."""
    if value is None or value is False:
        return []
    if value is True:
        return list(class_regions)
    regions = [value] if isinstance(value, str) else list(value)
    unknown = [r for r in regions if r not in class_regions]
    if unknown:
        raise ValueError(
            f"bkg_morphing regions {unknown} of class {class_name} are not in its "
            f"regions {list(class_regions)}"
        )
    return regions
