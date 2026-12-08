"""Read trusted benchmark pickles without old-project import-path dependencies.

Pickle files are executable serialization. Only load authenticated benchmark assets.
The remapping preserves the vendored original classes and stored instance fields.
"""
import pickle


class LegacyMapUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("datapreparation.kitti360pose.imports", "datapreparation.kitti360.imports"):
            from . import types
            return getattr(types, name)
        return super().find_class(module, name)


def load_map_pickle(path):
    with open(path, "rb") as stream:
        return LegacyMapUnpickler(stream).load()
