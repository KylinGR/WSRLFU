from sensor import PROFILES,outcome
from pathlib import Path
import numpy as np
from PIL import Image
from itertools import product
from collections import Counter

def development(bank):
    root=Path(__file__).resolve().parents[1]/'deferred_receipt_model/fresh_raw'
    for name,v in bank.items():
        a=Counter()
        for i,g,c in product(range(4),range(2),range(2)):
            path=root/f'{i:03}_{g}_{c}'/'full'/'cargo.png';im=np.array(Image.open(path).convert('RGB'))
            a[g,c,outcome(im,v)]+=1
        print(name,dict(a))
if __name__=='__main__':development(PROFILES)
