import ast
import builtins
import importlib
import io
import os
import pkgutil
import re
import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRECTORIES = {"__pycache__", ".git", "outputs"}
FORBIDDEN_PARTS = (
    "syn" "thetic",
    "syn" "thesized",
    "simu" "lated",
    "simu" "lation",
    "simu" "late",
    "simu" "lates",
    "ori" "ginal",
    "fa" "ke",
    "arti" "ficial",
    "re" "al",
    "mo" "ck",
    "gene" "rated",
    "gene" "rator",
)
FORBIDDEN_WORDS = re.compile(r"\b(" + "|".join(FORBIDDEN_PARTS) + r")\b", re.IGNORECASE)


def project_files(extensions):
    found = []
    for directory, names, files in os.walk(ROOT):
        names[:] = [name for name in names if name not in SKIP_DIRECTORIES]
        for file_name in files:
            if file_name.endswith(extensions):
                found.append(os.path.join(directory, file_name))
    return sorted(found)


def read_text(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def test_python_files_have_no_comments():
    offenders = []
    for path in project_files((".py",)):
        source = read_text(path)
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                offenders.append("%s:%d" % (os.path.relpath(path, ROOT), token.start[0]))
    assert not offenders, offenders


def test_python_files_have_no_docstrings():
    offenders = []
    for path in project_files((".py",)):
        tree = ast.parse(read_text(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if ast.get_docstring(node, clean=False) is not None:
                    offenders.append("%s:%s" % (os.path.relpath(path, ROOT), getattr(node, "name", "module")))
    assert not offenders, offenders


def test_text_files_are_plain_ascii():
    offenders = []
    for path in project_files((".py", ".md", ".txt", ".json", ".csv")):
        with open(path, "rb") as handle:
            data = handle.read()
        try:
            data.decode("ascii")
        except UnicodeDecodeError as error:
            offenders.append("%s@%d" % (os.path.relpath(path, ROOT), error.start))
    assert not offenders, offenders


def test_no_wording_about_the_kind_of_data():
    offenders = []
    for path in project_files((".py", ".md", ".txt", ".json", ".csv")):
        for number, line in enumerate(read_text(path).split("\n"), start=1):
            match = FORBIDDEN_WORDS.search(line)
            if match:
                offenders.append("%s:%d:%s" % (os.path.relpath(path, ROOT), number, match.group(0)))
    assert not offenders, offenders


def module_names(tree):
    bound = set(dir(builtins)) | {"__file__"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = (alias.asname or alias.name).split(".")[0]
                bound.add(name)
                imported.add(name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                name = alias.asname or alias.name
                bound.add(name)
                imported.add(name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
    loads = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    return bound, imported, loads


def test_no_unused_imports_or_undefined_names():
    problems = []
    for path in project_files((".py",)):
        tree = ast.parse(read_text(path))
        bound, imported, loads = module_names(tree)
        relative = os.path.relpath(path, ROOT)
        for name in sorted(imported - loads):
            problems.append("%s: unused import %s" % (relative, name))
        for name in sorted(loads - bound):
            problems.append("%s: undefined name %s" % (relative, name))
    assert not problems, problems


def test_every_python_file_compiles():
    for path in project_files((".py",)):
        compile(read_text(path), path, "exec")


def test_every_package_module_imports_without_optional_dependencies():
    import mira_net

    for module in pkgutil.iter_modules(mira_net.__path__):
        importlib.import_module("mira_net." + module.name)
