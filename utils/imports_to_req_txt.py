"""
Scans all .py files in a folder, extracts imports,
maps them to pip package names, and saves requirements.txt
"""

import os
import ast
import sys
from pathlib import Path


# ── stdlib modules (skip these, not pip installable) ──────────────────────────
import sys
STDLIB = set(sys.stdlib_module_names)  # python 3.10+

# fallback for older python
STDLIB_FALLBACK = {
    "os", "sys", "re", "json", "time", "math", "random", "string",
    "pathlib", "typing", "collections", "itertools", "functools",
    "subprocess", "shutil", "copy", "io", "gc", "abc", "enum",
    "dataclasses", "contextlib", "warnings", "logging", "argparse",
    "threading", "multiprocessing", "queue", "socket", "struct",
    "hashlib", "base64", "urllib", "http", "email", "html", "xml",
    "csv", "sqlite3", "pickle", "shelve", "gzip", "zipfile", "tarfile",
    "tempfile", "glob", "fnmatch", "stat", "platform", "signal",
    "traceback", "inspect", "ast", "dis", "tokenize", "token",
    "unittest", "doctest", "pdb", "profile", "timeit", "datetime",
    "calendar", "decimal", "fractions", "statistics", "array",
    "bisect", "heapq", "weakref", "types", "textwrap", "pprint",
    "__future__", "builtins",
}

# ── import name → pip package name (common mismatches) ────────────────────────
IMPORT_TO_PIP = {
    "cv2":                  "opencv-python",
    "PIL":                  "pillow",
    "sklearn":              "scikit-learn",
    "skimage":              "scikit-image",
    "yaml":                 "pyyaml",
    "bs4":                  "beautifulsoup4",
    "dotenv":               "python-dotenv",
    "dateutil":             "python-dateutil",
    "attr":                 "attrs",
    "wx":                   "wxPython",
    "gi":                   "PyGObject",
    "usb":                  "pyusb",
    "serial":               "pyserial",
    "Crypto":               "pycryptodome",
    "google.cloud":         "google-cloud",
    "google.auth":          "google-auth",
    "tensorflow":           "tensorflow",
    "tf":                   "tensorflow",
    "torch":                "torch",
    "torchvision":          "torchvision",
    "torchaudio":           "torchaudio",
    "diffusers":            "diffusers",
    "transformers":         "transformers",
    "accelerate":           "accelerate",
    "safetensors":          "safetensors",
    "peft":                 "peft",
    "huggingface_hub":      "huggingface-hub",
    "datasets":             "datasets",
    "tokenizers":           "tokenizers",
    "sentencepiece":        "sentencepiece",
    "lightning":            "pytorch-lightning",
    "pl":                   "pytorch-lightning",
    "wandb":                "wandb",
    "mlflow":               "mlflow",
    "optuna":               "optuna",
    "scipy":                "scipy",
    "numpy":                "numpy",
    "np":                   "numpy",
    "pandas":               "pandas",
    "pd":                   "pandas",
    "matplotlib":           "matplotlib",
    "plt":                  "matplotlib",
    "seaborn":              "seaborn",
    "plotly":               "plotly",
    "flask":                "flask",
    "fastapi":              "fastapi",
    "uvicorn":              "uvicorn",
    "django":               "django",
    "sqlalchemy":           "sqlalchemy",
    "pymongo":              "pymongo",
    "redis":                "redis",
    "celery":               "celery",
    "boto3":                "boto3",
    "botocore":             "botocore",
    "requests":             "requests",
    "httpx":                "httpx",
    "aiohttp":              "aiohttp",
    "tqdm":                 "tqdm",
    "click":                "click",
    "rich":                 "rich",
    "loguru":               "loguru",
    "pytest":               "pytest",
    "pydantic":             "pydantic",
    "einops":               "einops",
    "timm":                 "timm",
    "omegaconf":            "omegaconf",
    "hydra":                "hydra-core",
    "albumentations":       "albumentations",
}

# ── ignore these local folders/files ────────────────────────
IGNORE_DIRS = {
    "__pycache__", ".git", ".venv", "venv", "env",
    ".env", "node_modules", ".mypy_cache", ".pytest_cache",
    "dist", "build", "egg-info", ".tox", ".history"
}

def get_stdlib():
    try:
        return sys.stdlib_module_names
    except AttributeError:
        return STDLIB_FALLBACK


def extract_imports(filepath):
    """Parse a .py file and return all top-level import names."""
    imports = set()
    try:
        source = Path(filepath).read_text(encoding="utf-8", errors="ignore")
        tree = ast.parse(source)
    except SyntaxError:
        print(f"  ⚠️  Skipping (syntax error): {filepath}")
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # take top-level package name only (e.g. "torch" from "torch.nn")
                imports.add(alias.name.split(".")[0])

        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split(".")[0])

    return imports


def resolve_pip_name(import_name):
    """Map import name to pip package name."""
    return IMPORT_TO_PIP.get(import_name, import_name)


def scan_folder(folder):
    """Scan all .py files recursively in folder and subfolders."""
    folder = Path(folder)
    py_files = [
        f for f in folder.rglob("*.py")
        if not any(part in IGNORE_DIRS for part in f.parts)
    ]

    if not py_files:
        print(f"No .py files found in {folder}")
        sys.exit(1)

    print(f"Scanning {len(py_files)} files in {folder}/ (recursive)\n")

    all_imports = set()
    for f in py_files:
        imports = extract_imports(f)
        print(f"  {f.relative_to(folder)}: {sorted(imports)}")
        all_imports.update(imports)

    return all_imports


def imports_to_req_txt(folder=".", filename="requirements.txt"):

    folder = Path(folder)
    stdlib = get_stdlib()
    all_imports = scan_folder(folder)

    # collect all local .py files and packages to skip
    local_py_files = {f.stem for f in folder.rglob("*.py")}
    local_packages = {
        d.name for d in folder.rglob("*")
        if d.is_dir() and (d / "__init__.py").exists()
    }

    # filter out stdlib and local modules
    third_party = set()
    for name in all_imports:
        if name in stdlib:
            continue
        if name.startswith("_"):
            continue
        if name == "":
            continue
        if name in local_py_files:
            print(f"  🔕 Skipping local file: {name}.py")
            continue
        if name in local_packages:
            print(f"  🔕 Skipping local package: {name}/")
            continue
        third_party.add(name)

    # resolve to pip names (no version since no venv)
    print(f"\nResolved {len(third_party)} third-party packages:\n")

    lines = []
    for imp in sorted(third_party):
        pip_name = resolve_pip_name(imp)
        print(f"  ✅ {imp} → {pip_name}")
        lines.append(pip_name)

    # write requirements.txt
    out_path = folder / filename
    out_path.write_text("\n".join(sorted(lines)) + "\n")

    print(f"\n✅ Saved {len(lines)} packages → {out_path}")



