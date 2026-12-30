# Train on Google Colab

Set **Runtime > Change runtime type > GPU**. Upload `vla-wear.zip`, then run:

```python
!unzip -q vla-wear.zip
%cd vla-wear
!pip install -q "mujoco>=3.3" imageio
%env MUJOCO_GL=egl
!python collect.py --episodes 800
!python train.py --epochs 40 --out vla_colab.pt
!python eval.py --weights vla_colab.pt --trials 100
```

Download `vla_colab.pt` before the session ends:

```python
from google.colab import files
files.download("vla_colab.pt")
```
