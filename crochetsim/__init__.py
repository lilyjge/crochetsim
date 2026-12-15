"""Executable crochet patterns, quasi-static shells and headless images."""

from importlib import import_module

from .language import (
    CourseSpec,
    PartSpec,
    PatternError,
    Program,
    Repeat,
    Sew,
    Span,
    StitchOp,
    Topology,
    compile,
    parse,
    validate,
)

_MODULES = {
    "mesh": ("Material", "Mesh", "ModelError", "make_mesh"),
    "solve": ("Diagnostics", "Loads", "Result", "simulate"),
    "rendering": ("Camera", "Image", "Scene", "build_scene", "render", "render_scene"),
}
__all__ = [
    "Camera",
    "CourseSpec",
    "Diagnostics",
    "Image",
    "Loads",
    "Material",
    "Mesh",
    "ModelError",
    "PartSpec",
    "PatternError",
    "Program",
    "Repeat",
    "Result",
    "Scene",
    "Sew",
    "Span",
    "StitchOp",
    "Topology",
    "build_scene",
    "compile",
    "make_mesh",
    "parse",
    "render",
    "render_scene",
    "simulate",
    "validate",
]


def __getattr__(name):
    # Pattern validation works without the numerical or GUI libraries loaded.
    for module, names in _MODULES.items():
        if name in names:
            value = getattr(import_module(f".{module}", __name__), name)
            globals()[name] = value
            return value
    raise AttributeError(name)
