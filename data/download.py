from pathlib import Path
from torchvision.datasets import FashionMNIST
FashionMNIST.mirrors = ['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/', *FashionMNIST.mirrors]
root=Path(__file__).resolve().parent
for train in [True,False]: FashionMNIST(str(root),train=train,download=True)
