"""Zero-weight declaration audit for HARU.

宣言: パラメータ（重み）は一切使わない。重みゼロ。

HARU contains no learned parameters: no weights, embeddings,
checkpoints, or ML framework imports.  Every decision is made
by human-written deterministic rules (cue lexicons, contracts,
thresholds) that can be read, diffed, and audited as code.

Honest scope: zero *learned* parameters is not zero prior.
The cue lexicons are human-supplied prior knowledge, written
down explicitly instead of compressed into weights.  A few
hand-set numeric constants exist (e.g. a near-duplicate
similarity threshold); they are named constants in source,
not fitted values, and this audit counts them separately so
the declaration stays checkable rather than rhetorical.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ML frameworks / model runtimes that must never appear in HARU.
BANNED_IMPORTS = frozenset({
    "torch", "tensorflow", "keras", "jax", "sklearn",
    "scikit_learn", "transformers", "onnx", "onnxruntime",
    "xgboost", "lightgbm", "spacy", "gensim", "sentence_transformers",
    "numpy", "scipy", "pandas",
})

# Serialized model / parameter file extensions.
MODEL_FILE_SUFFIXES = frozenset({
    ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".pkl",
    ".pickle", ".joblib", ".h5", ".hdf5", ".gguf", ".bin",
    ".npz", ".npy",
})

# Loading / fitting call names that would imply parameters.
BANNED_CALLS = frozenset({
    "load_state_dict", "from_pretrained", "pickle.load",
    "np.load", "torch.load", "joblib.load",
})


@dataclass
class ZeroWeightAudit:
    modules_scanned: int = 0
    total_lines: int = 0
    imports: set = field(default_factory=set)
    banned_imports_found: list = field(default_factory=list)
    banned_calls_found: list = field(default_factory=list)
    model_files_found: list = field(default_factory=list)
    string_constants: int = 0      # human prior, readable in source
    numeric_constants: int = 0     # hand-set, named in source
    learned_parameters: int = 0    # the declaration

    @property
    def ok(self) -> bool:
        return (self.learned_parameters == 0
                and not self.banned_imports_found
                and not self.banned_calls_found
                and not self.model_files_found)

    def summary(self) -> dict:
        return {
            "modules_scanned": self.modules_scanned,
            "total_lines": self.total_lines,
            "imports": sorted(self.imports),
            "banned_imports_found": self.banned_imports_found,
            "banned_calls_found": self.banned_calls_found,
            "model_files_found": self.model_files_found,
            "string_constants_human_prior": self.string_constants,
            "numeric_constants_hand_set": self.numeric_constants,
            "learned_parameters": self.learned_parameters,
            "zero_weight": self.ok,
        }


def _top_level(module: str) -> str:
    return module.split(".")[0]


def audit_package(package_dir: Path) -> ZeroWeightAudit:
    """Scan haru_*.py modules under ``package_dir``."""
    audit = ZeroWeightAudit()
    stdlib = sys.stdlib_module_names
    for path in sorted(package_dir.glob("haru_*.py")):
        audit.modules_scanned += 1
        source = path.read_text(encoding="utf-8")
        audit.total_lines += source.count("\n") + 1
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = _top_level(alias.name)
                    audit.imports.add(top)
                    if top in BANNED_IMPORTS:
                        audit.banned_imports_found.append(
                            f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative: first-party
                    continue
                top = _top_level(node.module or "")
                if top and top != "fire_ocean":
                    audit.imports.add(top)
                    if top in BANNED_IMPORTS:
                        audit.banned_imports_found.append(
                            f"{path.name}: from {node.module}")
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, str):
                    audit.string_constants += 1
                elif isinstance(node.value, (int, float)) and not \
                        isinstance(node.value, bool):
                    audit.numeric_constants += 1
            elif isinstance(node, ast.Call):
                func = node.func
                name = ""
                if isinstance(func, ast.Attribute):
                    name = func.attr
                    if isinstance(func.value, ast.Name):
                        name = f"{func.value.id}.{func.attr}"
                elif isinstance(func, ast.Name):
                    name = func.id
                if name in BANNED_CALLS or \
                        name.split(".")[-1] in BANNED_CALLS:
                    audit.banned_calls_found.append(
                        f"{path.name}: {name}()")
    # Non-stdlib, non-first-party imports would be dependencies;
    # HARU is expected to have none.  Record any surprise as a
    # banned finding so the declaration fails loudly.
    # sentry_sdk is optional observability (lazy import in
    # haru_trace); it carries no parameters and decisions do
    # not depend on it.
    allowed_optional = {"sentry_sdk"}
    for top in sorted(audit.imports):
        if top not in stdlib and top != "__future__" \
                and top not in allowed_optional:
            audit.banned_imports_found.append(
                f"non-stdlib dependency: {top}")
    return audit


def audit_model_files(root: Path) -> list:
    """Find serialized model files under ``root`` (skip .git)."""
    found = []
    for path in root.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_file() and \
                path.suffix.lower() in MODEL_FILE_SUFFIXES:
            found.append(str(path.relative_to(root)))
    return sorted(found)


def run_audit(repo_root: Path) -> ZeroWeightAudit:
    audit = audit_package(repo_root / "fire_ocean")
    audit.model_files_found = audit_model_files(repo_root)
    return audit
