# заглушка torch для проверки логики crash_check.py: save/load через pickle (битый файл → исключение, как у torch.load)
import pickle
def save(obj, f):
    with open(f, "wb") as h: pickle.dump(obj, h)
def load(f, map_location=None, weights_only=None):
    with open(f, "rb") as h: return pickle.load(h)
