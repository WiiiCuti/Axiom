"""Bounded, non-executing data-flow analysis for linear sklearn pipelines."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class _Model:
    steps: list[dict[str, Any]]
    fitted: list[dict[str, Any]] | None = None


@dataclass
class _Data:
    steps: list[dict[str, Any]]


class _UnknownError(Exception):
    pass


def extract_pipeline(tree: ast.Module, components: dict[str, str], resolve_name: Callable) -> dict[str, Any]:
    """Trace straight-line fit/predict entrypoints; never evaluate user code.

    Source locations identify instances internally, while public step IDs are
    positional so local variable renames do not change scientific identity.
    """
    env: dict[str, Any] = {}
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    entry = functions.get("fit") or functions.get("predict")
    if entry is None:
        return {"pipeline_status": "declaration_only", "pipeline_steps": []}

    def value(node):
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise _UnknownError(f"Unresolved variable: {node.id}")
            return env[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            return [value(x) for x in node.elts]
        if isinstance(node, ast.Dict):
            return {value(k): value(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            gen = node.generators[0]
            if gen.ifs or gen.is_async or not isinstance(gen.target, ast.Name):
                raise _UnknownError("Unsupported prediction comprehension")
            data = value(gen.iter)
            elt = node.elt
            if (
                isinstance(elt, ast.Call)
                and isinstance(elt.func, ast.Name)
                and elt.func.id in {"int", "float"}
                and len(elt.args) == 1
                and not elt.keywords
            ):
                elt = elt.args[0]
            if not isinstance(data, _Data) or not isinstance(elt, ast.Name) or elt.id != gen.target.id:
                raise _UnknownError("Prediction comprehension changes labels")
            return data
        if isinstance(node, ast.Subscript):
            obj, key = value(node.value), value(node.slice)
            if isinstance(obj, (dict, list)):
                return obj[key]
            raise _UnknownError("Unsupported data slicing")
        if not isinstance(node, ast.Call):
            try:
                return ast.literal_eval(node)
            except (ValueError, TypeError):
                raise _UnknownError("Non-literal expression") from None
        name = resolve_name(node.func).split(".")[-1]
        if name in components:
            if node.args or any(k.arg is None for k in node.keywords):
                raise _UnknownError("Positional or expanded component parameters")
            params = {k.arg: value(k.value) for k in node.keywords}
            if any(isinstance(v, (_Data, _Model)) for v in params.values()):
                raise _UnknownError("Runtime-dependent component parameter")
            return _Model(
                [
                    {
                        "component": name,
                        "kind": components[name],
                        "parameters": params,
                        "source": {"line": node.lineno, "column": node.col_offset},
                    }
                ]
            )
        if name in {"Pipeline", "make_pipeline"}:
            if any(k.arg not in {"steps"} for k in node.keywords):
                raise _UnknownError("Unsupported pipeline options")
            if name == "Pipeline":
                arg = (
                    node.args[0]
                    if len(node.args) == 1
                    else next((k.value for k in node.keywords if k.arg == "steps"), None)
                )
                if arg is None or len(node.args) > 1:
                    raise _UnknownError("Unresolved pipeline steps")
                items = value(arg)
                models = []
                names = set()
                for item in items:
                    if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                        raise _UnknownError("Invalid named pipeline step")
                    label, model = item
                    if label in names:
                        raise _UnknownError("Duplicate pipeline step name")
                    names.add(label)
                    if not isinstance(model, _Model):
                        raise _UnknownError("Unknown pipeline component")
                    model.steps = [dict(s, name=label) for s in model.steps]
                    models.append(model)
            else:
                models = [value(arg) for arg in node.args]
            if not models or any(not isinstance(m, _Model) for m in models):
                raise _UnknownError("Unknown pipeline component")
            return _Model([s for m in models for s in m.steps])
        if isinstance(node.func, ast.Attribute) and node.func.attr in {
            "fit",
            "fit_transform",
            "transform",
            "predict",
        }:
            max_args = 2 if node.func.attr in {"fit", "fit_transform"} else 1
            if node.keywords or len(node.args) > max_args:
                raise _UnknownError("Unsupported model operation arguments")
            model = value(node.func.value)
            if not isinstance(model, _Model) or not node.args:
                raise _UnknownError("Unresolved model operation")
            data = value(node.args[0])
            if not isinstance(data, _Data):
                raise _UnknownError("Unresolved model input")
            chain = data.steps + model.steps
            if node.func.attr in {"fit", "fit_transform"}:
                if model.fitted is not None:
                    raise _UnknownError("Repeated fit of one component")
                model.fitted = chain
            elif model.fitted is None:
                raise _UnknownError("Operation on an unfitted component")
            elif model.fitted != chain:
                raise _UnknownError("Fit and inference preprocessing differ")
            return model if node.func.attr == "fit" else _Data(chain)
        if name in {"list", "tuple", "int", "float"} and len(node.args) == 1:
            return value(node.args[0])
        if isinstance(node.func, ast.Attribute) and node.func.attr == "tolist" and not node.args:
            return value(node.func.value)
        raise _UnknownError(f"Unsupported call: {name}")

    def assign(target, result):
        if isinstance(target, ast.Name):
            env[target.id] = result
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(result, list) and len(target.elts) == len(result):
            for t, v in zip(target.elts, result):
                assign(t, v)
        else:
            raise _UnknownError("Unsupported assignment")

    def returned_models(result):
        if isinstance(result, _Model):
            return [result.fitted] if result.fitted else []
        if isinstance(result, _Data):
            return [result.steps]
        if isinstance(result, (list, dict)):
            return [
                chain for v in (result.values() if isinstance(result, dict) else result) for chain in returned_models(v)
            ]
        return []

    def execute(body):
        for stmt in body:
            if isinstance(stmt, ast.Assign):
                result = value(stmt.value)
                for target in stmt.targets:
                    assign(target, result)
            elif isinstance(stmt, ast.Expr):
                value(stmt.value)
            elif isinstance(stmt, (ast.Import, ast.ImportFrom, ast.Pass)):
                continue
            elif isinstance(stmt, ast.Return):
                return value(stmt.value)
            else:
                raise _UnknownError("Control flow outside linear pipeline scope")
        raise _UnknownError("No returned pipeline")

    try:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                result = value(stmt.value)
                for target in stmt.targets:
                    assign(target, result)
        globals_env = env.copy()
        for arg in entry.args.args:
            env[arg.arg] = {"runtime_parameter": "seed"} if arg.arg == "seed" else _Data([])
        result = execute(entry.body)
        chains = [c for c in returned_models(result) if c and c[-1]["kind"] == "estimator"]
        if len(chains) != 1:
            raise _UnknownError("Expected one returned fitted estimator")
        chain = chains[0]
        if any(s["kind"] == "estimator" for s in chain[:-1]):
            raise _UnknownError("Non-linear estimator pipeline")
        sources = [(s["source"]["line"], s["source"]["column"]) for s in chain]
        if len(sources) != len(set(sources)):
            raise _UnknownError("Repeated use of one component instance")
        if entry.name == "fit":
            predict = functions.get("predict")
            if predict is None or len(predict.args.args) != 2:
                raise _UnknownError("Missing supported predict entrypoint")
            env.clear()
            env.update(globals_env)
            env[predict.args.args[0].arg] = result
            env[predict.args.args[1].arg] = _Data([])
            prediction = execute(predict.body)
            if not isinstance(prediction, _Data) or prediction.steps != chain:
                raise _UnknownError("Prediction does not use the fitted pipeline")
        return {"pipeline_status": "known", "pipeline_steps": [dict(s, id=f"step_{i}") for i, s in enumerate(chain)]}
    except (_UnknownError, KeyError, IndexError, TypeError, ValueError) as exc:
        return {"pipeline_status": "unknown", "pipeline_steps": [], "pipeline_reason": str(exc)}
