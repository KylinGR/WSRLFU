"""Train and serialize one official FAISS IndexPQ using only the predetermined training matrix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import faiss
import numpy as np


def train(work,m,threads):
    vector=np.load(work/'train.npy',allow_pickle=False)
    assert vector.shape==(12288,2048) and len(vector)>=39*256
    faiss.omp_set_num_threads(threads)
    index=faiss.IndexPQ(2048,m,8,faiss.METRIC_INNER_PRODUCT)
    index.pq.cp.niter=8;index.pq.cp.nredo=1;index.pq.cp.seed=1234
    start=time.perf_counter()
    index.train(vector)
    elapsed=time.perf_counter()-start
    dest=work/f'index-{m}.faiss';faiss.write_index(index,str(dest))
    assert index.is_trained and index.ntotal==0
    centroids=faiss.vector_to_array(index.pq.centroids)
    result=dict(M=m,dsub=2048//m,training_rows=len(vector),centroids_per_subquantizer=256,
                code_bytes=index.code_size,centroid_bytes=centroids.nbytes,stored_index_bytes=dest.stat().st_size,
                fit_wall_seconds=elapsed,faiss_version=faiss.__version__,faiss_options=faiss.get_compile_options(),
                training_matrix_sha256=hashlib.sha256(vector.tobytes()).hexdigest(),codebook_sha256=hashlib.sha256(centroids.tobytes()).hexdigest(),
                train_threads=threads,affinity=sorted(os.sched_getaffinity(0)))
    (work/f'train-{m}.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(m,'train seconds',round(elapsed,3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('m',type=int,choices=[64,512,1024,2048])
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();train(a.work,a.m,a.threads)
