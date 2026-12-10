"""Fixed application-wide resource paths, independent of installation location.

The same owned application root governs these resources and project stores.
Read-only lookups never initialize a missing root. Writes require an owned
root and validated, non-aliased directories. Provider workers do not use
these helpers for their private framework caches.
"""

from . import ApplicationStorage, paths

_RESOURCE_PATHS = {
    "pretrained": ("weights", "pretrained"),
    "huggingface": ("weights", "huggingface", "hub"),
    "managed": ("weights", "managed"),
    "mask_orientation": ("cache", "mask_orientation"),
    "config": ("config",),
    "ultralytics": ("config", "Ultralytics"),
    "logs": ("logs",),
}


def resource_directory(kind, *, create=False):
    if type(kind) is not str or kind not in _RESOURCE_PATHS:
        paths.fail("invalid_storage_value")
    root = paths.resolve_application_root()
    if create:
        app = ApplicationStorage.initialize(root_override=root)
        root = app.root
    elif paths.inspect_path(root) is not None:
        # An existing empty directory is a valid uninitialized root. Never
        # treat contents of an unowned, nonempty directory as app resources.
        if any(root.iterdir()):
            ApplicationStorage.open(root_override=root)
    result = paths.canonical_directory(root.joinpath(*_RESOURCE_PATHS[kind]), must_exist=False)
    if create:
        paths.ensure_directory(result)
        return paths.canonical_directory(result)
    return result
