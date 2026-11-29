# SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>
#
# SPDX-License-Identifier: MPL-2.0

import csv
from pathlib import Path
from typing import TypedDict

import numpy as np
from power_grid_model import (
    AttributeType,
    CalculationMethod,
    CalculationType,
    ComponentType,
    DatasetType,
    LoadGenType,
    PowerGridModel,
    WindingType,
    initialize_array,
)
from power_grid_model.data_types import Dataset
from power_grid_model.errors import PowerGridError
from power_grid_model.utils import json_serialize_to_file
from power_grid_model.validation import assert_valid_input_data

root = Path(__file__).parent.parent.parent
DATA_DIR = root / "src" / "power_grid_model_io" / "networks" / "_data" / "ieee" / "ieee_thirteen_node"

curr_directory = Path(__file__).parent

WIRE_PARAM_FILE = curr_directory / "wire_data_ieee_13_node.csv"
NODE_DATA_FILE = curr_directory / "node_data_ieee_13_node.csv"
LINE_DATA_FILE = curr_directory / "line_data_ieee_13_node.csv"
CAP_DATA_FILE = curr_directory / "cap_data_ieee_13_node.csv"
SPOT_LOAD_DATA_FILE = curr_directory / "spot_load_ieee_13_node.csv"
DISTRIBUTED_LOAD_DATA_FILE = curr_directory / "distributed_load_ieee_13_node.csv"
TRANSFORMER_DATA_FILE = curr_directory / "transformer_data_ieee_13_node.csv"


license_content = (
    "# SPDX-FileCopyrightText: Contributors to the Power Grid Model project \n#\n# SPDX-License-Identifier: MPL-2.0\n"
)

MILES_TO_FEET = 5.280e3

class GridData:
    __slots__ = [
        "_ids",
        "_next_id",
        "_next_virtual_id",
        "capacitors",
        "distributed_load",
        "lines",
        "nodes",
        "regulators",
        "spot_load",
        "transformers",
        "virtual_transformers",
        "wire_params"
    ]

    def __init__(self, **data_tables: np.ndarray):
        self.nodes = data_tables.get("nodes")
        self.lines = data_tables.get("lines")
        self.capacitors = data_tables.get("capacitors")
        self.spot_load = data_tables.get("spot_load")
        self.distributed_load = data_tables.get("distributed_load")
        self.transformers = data_tables.get("transformers")
        self.regulators = data_tables.get("regulators")
        self._ids: list[int] = []
        self._next_id = 1
        self._next_virtual_id = 999
        self._add_node_ids()
        self.virtual_transformers: list[tuple[int, int]] = []

    def add_wire_params(self, wire_params: dict):
        self.wire_params = wire_params
        for config in self.wire_params:
            for attr in self.wire_params[config]:
                if attr[0] == "r" or attr[0] == "x":
                    self.wire_params[config][attr] = 1e50
                else:
                    self.wire_params[config][attr] = 1e-40

    def _add_node_ids(self):
        self._ids = self.nodes["id"].tolist()

    def convert_distr_to_spot_load(self):
        new_lines = []
        new_spot_loads = []
        new_nodes = []
        for load in self.distributed_load:
            node_a = load["Node_A"]
            node_b = load["Node_B"]
            branch_index = (self.lines["Node_A"]==node_a) & (self.lines["Node_B"]==node_b)
            branch_len = self.lines["Length_ft"][branch_index]
            self.lines["Length_ft"][branch_index] = branch_len / 2
            new_v_node = self.next_virtual_id()
            self.lines["Node_B"][branch_index] = new_v_node

            new_line = np.atleast_1d(self.lines[branch_index].copy())
            new_line["Node_A"] = new_v_node
            new_line["Node_B"] = node_b
            new_lines.append(new_line)

            new_spot_load = np.zeros(1, dtype=self.spot_load.dtype)
            new_spot_load["Node"] = new_v_node
            for field in ["Load_Model", "Ph_1_kW", "Ph_1_kVAr", "Ph_2_kW", "Ph_2_kVAr", "Ph_3_kW", "Ph_3_kVAr"]:
                new_spot_load[field] = load[field]
            new_spot_loads.append(new_spot_load)

            new_node = np.atleast_1d(self.nodes[self.nodes["id"] == node_a])
            new_node["id"] = new_v_node
            new_nodes.append(new_node)


        self.lines = np.concatenate([self.lines, np.array(new_lines, dtype=self.lines.dtype).ravel()])
        self.spot_load = np.concatenate([self.spot_load, np.array(new_spot_loads, dtype=self.spot_load.dtype).ravel()])
        self.nodes = np.concatenate([self.nodes, np.array(new_nodes, dtype=self.nodes.dtype).ravel()])

    def add_delta_load(self):
        """Add virutal transformers for delta load"""
        delta_load_idx = np.char.startswith(self.spot_load["Load_Model"], "D")
        delta_loads = np.atleast_1d(self.spot_load[delta_load_idx])
        new_nodes = []
        for load in delta_loads:
            node = int(load["Node"])
            new_v_node = self.next_virtual_id()
            load["Node"] = new_v_node
            self.virtual_transformers.append(node, new_v_node))

            new_node = np.atleast_1d(self.nodes[self.nodes["id"] == node])
            new_node["id"] = new_v_node
            new_nodes.append(new_node)
        self.nodes = np.concatenate([self.nodes, np.array(new_nodes, dtype=self.nodes.dtype).ravel()])

    def convert_nodes(self) -> np.ndarray | None:
        if self.nodes is None:
            return None

        nodes = initialize_array(DatasetType.input, ComponentType.node, len(self.nodes))
        nodes["id"] = self.nodes["id"]
        nodes["u_rated"] = self.nodes["u_rated"]
        return nodes

    def convert_source(self, node: int) -> np.ndarray:
        source = initialize_array(DatasetType.input, ComponentType.source, 1)
        source[AttributeType.id] = [self.next_id()]
        source[AttributeType.node] = [node]
        source[AttributeType.status] = [1]
        source[AttributeType.u_ref] = [1.0]
        source[AttributeType.sk] = [1.0e50]

        return source

    def _add_line_id_wire_params(self):
        attributes = [f"{prefix}_{ph}" for ph in ["aa", "ba", "bb", "ca", "cb", "cc"] for prefix in ["r", "x", "c"]]
        lines_dtype = [*self.lines.dtype.descr, ("id", "i4")] + [(f"{attr}", "f8") for attr in attributes]
        lines = np.array(np.ones(len(self.lines)), dtype=lines_dtype)
        for col, type in self.lines.dtype.descr:
            lines[col] = self.lines[col]

        for line in lines:
            line["id"] = self.next_id()
            config = line["Config"]
            for attr in attributes:
                line[attr] = self.wire_params[config][attr]

        self.lines = lines


    def convert_lines(self) -> np.ndarray | None:
        if self.lines is None:
            return None

        self._add_line_id_wire_params()

        len_lines = len(self.lines)
        asym_line = initialize_array(DatasetType.input, ComponentType.asym_line, len_lines)
        asym_line[AttributeType.id] = self.lines["id"]
        asym_line[AttributeType.from_node] = self.lines["Node_A"]
        asym_line[AttributeType.to_node] = self.lines["Node_B"]
        asym_line[AttributeType.from_status] = [1]
        asym_line[AttributeType.to_status] = [1]

        for attr in ["aa", "ba", "bb", "ca", "cb", "cc"]:
            asym_line[getattr(AttributeType, f"r_{attr}")] = self.lines[f"r_{attr}"] * self.lines["Length_ft"] / MILES_TO_FEET
            asym_line[getattr(AttributeType, f"x_{attr}")] = self.lines[f"x_{attr}"] * self.lines["Length_ft"] / MILES_TO_FEET
            asym_line[getattr(AttributeType, f"c_{attr}")] = self.lines[f"c_{attr}"] * self.lines["Length_ft"] / MILES_TO_FEET

        for attr in ["na", "nb", "nc", "nn"]:
            asym_line[getattr(AttributeType, f"r_{attr}")] = [np.nan]
            asym_line[getattr(AttributeType, f"x_{attr}")] = [np.nan]

        return asym_line

    def prepare_transformers(self):
        trafo_dtype = [*self.transformers.dtype.descr, ("id", "i4"), ("w_from", "i8"), ("w_to", "i8"), ("clock", "i8")]
        transformers = np.zeros(len(self.transformers), dtype=trafo_dtype)

        for attr, _ in self.transformers.dtype.descr:
            transformers[:len(self.transformers)] = self.transformers[attr]

        for transformer in transformers:
            transformer["id"] = self.next_id()
            w_high = transformer["Winding_high"]
            w_low = transformer["Winding_low"]
            if w_high == "d":
                transformer["w_from"] = WindingType.delta
            elif w_high == "y":
                transformer["w_from"] = WindingType.wye
            else:
                transformer["w_from"] = WindingType.wye_n

            if w_low == "d":
                transformer["w_to"] = WindingType.delta
            elif w_low == "y":
                transformer["w_to"] = WindingType.wye
            else:
                transformer["w_to"] = WindingType.wye_n

            transformer["clock"] = 0 if w_high[0] == w_low[0] else 1

        vtransformers = np.zeros(len(self.virtual_transformers), dtype=trafo_dtype)
        vtransformers["Node_A"] = 


    def convert_transformers(self) -> np.ndarray | None:
        if self.transformers is None:
            return None

        self.prepare_transformers()

        transformer = initialize_array(DatasetType.input, ComponentType.transformer, len(self.transformers))

        transformer[AttributeType.id] = self.transformers["id"]
        transformer[AttributeType.from_node] = self.transformers["Node_A"]
        transformer[AttributeType.to_node] = self.transformers["Node_B"]
        transformer[AttributeType.u1] = self.transformers["kV_high"]
        transformer[AttributeType.u2] = self.transformers["kV_low"]
        transformer[AttributeType.sn] = self.transformers["kVA"] * 1e3
        transformer[AttributeType.uk] = np.sqrt(
            np.add(
                np.square(self.transformers["X_perc"]/100),
                np.square(self.transformers["R_perc"]/100)
            )
        )
        transformer[AttributeType.pk] = self.transformers["kVA"] * 1e3 * self.transformers["R_perc"] / 100




        transformer[AttributeType.from_status] = [1]
        transformer[AttributeType.to_status] = [1]
        transformer[AttributeType.i0] = [0.0]
        transformer[AttributeType.p0] = [0.0]
        transformer[AttributeType.tap_side] = [0]
        transformer[AttributeType.tap_pos] = [1]
        transformer[AttributeType.tap_nom] = [1]
        transformer[AttributeType.tap_min] = [1]
        transformer[AttributeType.tap_max] = [1]
        transformer[AttributeType.tap_size] = [100]

        return transformer

    def next_id(self) -> int:
        if self._next_id not in self._ids:
            self._next_id += 1
            return self._next_id-1

        while self._next_id in self._ids:
            self._next_id += 1
        return self._next_id

    def next_virtual_id(self) -> int:
        self._next_virtual_id += 1
        return self._next_virtual_id

def load_wire_params_dict(file_path: Path) -> dict[int, dict[str, float]]:
    wire_params = {}

    with file_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            line_config = int(row.pop("config"))
            wire_params[line_config] = {k: float(v) for k, v in row.items()}

    return wire_params

def load_csv_to_structured_array(file_path: Path, dtype: list[tuple[str, str]] | np.dtype) -> np.ndarray:
    """
    Loads any CSV file into a NumPy structured array.

    Parameters:
        file_path (Path): Path object referencing the CSV file.

    Returns:
        np.ndarray: 1D NumPy structured array with named fields and inferred dtypes.
    """

    return np.genfromtxt(
        file_path,
        delimiter=",",
        names=True,         # Auto-extracts field names from the header row
        dtype=dtype,        # Automatically infers data types (int, float, string)
        encoding="UTF-8",   # Encodes strings as Python 'str' instead of raw bytes
        autostrip=True,     # Removes leading/trailing whitespace around entries
        ndmin=1,
    )

NODE_DATA_DTYPE = [
    ("Node", "i4"),
    ("kV_rated", "f8")
]

def load_node_data() -> np.ndarray:
    """Wrapper specifically for node data CSV files."""
    return load_csv_to_structured_array(NODE_DATA_FILE, dtype=NODE_DATA_DTYPE)

LINE_DATA_DTYPE = [
    ("Node_A", "i4"),
    ("Node_B", "i4"),
    ("Length_ft", "f8"),
    ("Config", "i4"),
]

def load_line_data() -> np.ndarray:
    """Wrapper specifically for line data CSV files."""
    return load_csv_to_structured_array(LINE_DATA_FILE, dtype=LINE_DATA_DTYPE)

CAP_DATA_DTYPE = [
    ("Node", "i4"),
    ("Ph_A_kVAr", "f8"),
    ("Ph_B_kVAr", "f8"),
    ("Ph_C_kVAr", "f8"),
]

def load_capacitor_data() -> np.ndarray:
    """Wrapper specifically for capacitor data CSV files."""
    return load_csv_to_structured_array(CAP_DATA_FILE, dtype=CAP_DATA_DTYPE)

SPOT_LOAD_DATA_DTYPE = [
    ("Node", "i4"),
    ("Load_Model", "U20"),
    ("Ph_1_kW", "f8"),
    ("Ph_1_kVAr", "f8"),
    ("Ph_2_kW", "f8"),
    ("Ph_2_kVAr", "f8"),
    ("Ph_3_kW", "f8"),
    ("Ph_3_kVAr", "f8"),
]

def load_spot_load_data() -> np.ndarray:
    """Wrapper specifically for spot load data CSV files."""
    return load_csv_to_structured_array(SPOT_LOAD_DATA_FILE, dtype=SPOT_LOAD_DATA_DTYPE)

DISTRIBUTED_LOAD_DATA_DTYPE = [
    ("Node_A", "i4"),
    ("Node_B", "i4"),
    ("Load_Model", "U20"),
    ("Ph_1_kW", "f8"),
    ("Ph_1_kVAr", "f8"),
    ("Ph_2_kW", "f8"),
    ("Ph_2_kVAr", "f8"),
    ("Ph_3_kW", "f8"),
    ("Ph_3_kVAr", "f8"),
]

def load_distributed_load_data() -> np.ndarray:
    """Wrapper specifically for distributed load data CSV files."""
    return load_csv_to_structured_array(DISTRIBUTED_LOAD_DATA_FILE, dtype=DISTRIBUTED_LOAD_DATA_DTYPE)

TRANSFORMER_DATA_DTYPE = [
    ("Node_A", "i4"),
    ("Node_B", "i4"),
    ("kVA", "f8"),
    ("kV_high", "f8"),
    ("Winding_high", "U5"),
    ("kV_low", "f8"),
    ("Winding_low", "U5"),
    ("R_perc", "f8"),
    ("X_perc", "f8"),
]

def load_transformer_data() -> np.ndarray:
    """Wrapper specifically for transformer data CSV files."""
    return load_csv_to_structured_array(TRANSFORMER_DATA_FILE, dtype=TRANSFORMER_DATA_DTYPE)


def prepare_network_data() -> GridData:
    """Load network data from csv files and convert to power-grid-model format"""
    wire_params = load_wire_params_dict(WIRE_PARAM_FILE)
    node_data = load_node_data()
    line_data = load_line_data()
    capacitor_data = load_capacitor_data()
    spot_load_data = load_spot_load_data()
    distributed_load_data = load_distributed_load_data()
    transformer_data = load_transformer_data()

    grid_data = GridData(
        nodes=node_data,
        lines=line_data,
        capacitors=capacitor_data,
        spot_load=spot_load_data,
        distributed_load=distributed_load_data,
        transformers=transformer_data,
    )

    grid_data.add_wire_params(wire_params)

    # add extra center node for distributed data
    grid_data.convert_distr_to_spot_load()

    grid_data.add_delta_load()

    return grid_data

def convert_network_data(grid_data: GridData) -> Dataset:

    nodes = grid_data.convert_nodes()
    source = grid_data.convert_source(650)
    asym_line = grid_data.convert_lines()
    transformer = grid_data.convert_transformers()

    return {
        ComponentType.node: nodes,
        ComponentType.source: source,
        ComponentType.asym_line: asym_line,
        ComponentType.transformer: transformer,
    }

if __name__ == "__main__":
    grid_data = prepare_network_data()
    input_data = convert_network_data(grid_data)

    assert_valid_input_data(input_data, CalculationType.power_flow, symmetric=False)
