"""Convert the publisher's TF checkpoint to numeric arrays without running training code."""
from pathlib import Path
import argparse,hashlib
import numpy as np
import tensorflow as tf

def export(checkpoint,out):
    data=Path(str(checkpoint)+'.data-00000-of-00001')
    h=hashlib.sha256()
    with data.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    if h.hexdigest()!='2203bea96d0b74e31953dbfe70ba67c0310841ab5b44394b7c0e4835f7eeb3cd':
        raise ValueError('Publisher checkpoint mismatch')
    reader=tf.train.load_checkpoint(str(checkpoint))
    names=sorted(n for n in reader.get_variable_to_shape_map() if n.startswith(('main/','main_rnn/')) and '/Adam' not in n)
    if len(names)!=22:raise ValueError('Expected 22 inference tensors')
    np.savez(out,**{n:reader.get_tensor(n) for n in names})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();export(a.checkpoint,a.out)
