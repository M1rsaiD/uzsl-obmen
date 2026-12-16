# Сколько записей state_dict у SohnNet(682) и что из них — классификатор; печать структуры головы (forward).
import sys, inspect
from pathlib import Path
sys.path.insert(0, str(Path.home() / "uzsign/osnovnaya_model/src"))
import torch
from mpk import sohn
net = sohn.SohnNet(682, 192)
sd = net.state_dict()
cls = [k for k in sd if k.startswith("classifier.")]
print("state_dict:", len(sd), "| classifier:", cls, "| без classifier:", len(sd) - len(cls),
      "| параметров:", len(list(net.named_parameters())), "| буферов:", len(list(net.named_buffers())))
src = inspect.getsource(sohn.SohnNet.forward)
print(src)
print("top:", net.top, "| classifier:", net.classifier, "| late p:", getattr(net, "late", None) or [m for m in net.modules() if "Dropout" in type(m).__name__][-1:])
