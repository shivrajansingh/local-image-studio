import pickle

load = pickle.load

class Empty:
    pass

class Unpickler(pickle.Unpickler):
    # WARNING: this unpickler can execute arbitrary code from a crafted file.
    # It is only used when STUDIO_ALLOW_UNSAFE_PICKLE=1 is set explicitly;
    # prefer .safetensors weights, which are loaded without pickle.
    def find_class(self, module, name):
        if module.startswith("pytorch_lightning"):
            return Empty
        return super().find_class(module, name)
