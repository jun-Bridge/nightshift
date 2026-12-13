"""G graph layer: IR, transforms (batch norm folding), static memory planning, job recording. Runs without PyTorch.

Flow: build a Graph → optimize(g) → plan(g) → (allocate BOs) record(plan, bind, arena, const) → submit.
The executor that runs directly on libqpu lives in graph.native (needs qpu_native) and is not imported here.
"""

from .ir import Graph, GraphError, Node, Storage, Value
from .lower import Unsupported, check
from .passes import optimize
from .recorder import Plan, Recording, plan, record, report

__all__ = ["Graph", "GraphError", "Node", "Plan", "Recording", "Storage", "Unsupported", "Value", "check",
           "optimize", "plan", "record", "report"]
