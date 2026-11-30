"""Export anonymous per-job sufficient statistics, retaining upstream annotations at their source."""
import argparse
import json
from pathlib import Path

import numpy as np
from corpus import P, Building, mask, split_ids


def main():
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path)
    root=parser.parse_args().root
    roster=json.loads((P/"fit.json").read_text())["roster"]
    a=[];b=[];counts=[];train_house=[];test_house=[]
    for i,h in enumerate(split_ids(root,"train")):
        building=Building(root,h)
        group=building.jobs();counts.append(len(group))
        for j in group:
            a.append([mask(building.publish.at(building.ids[n]),roster) for n in j[1:4]])
            train_house.append(i)
    distance=[]
    for i,h in enumerate(split_ids(root,"val_unseen")):
        building=Building(root,h)
        for j in building.jobs():
            b.append([mask(building.publish.at(building.ids[n]),roster) for n in j[1:4]])
            distance.append(building.dist[np.ix_(j,j)])
            test_house.append(i)
    np.savez_compressed(P/"anonymous_jobs.npz",train_mask=np.array(a,dtype=np.uint8),
        train_house=np.array(train_house,dtype=np.uint8),train_count=np.array(counts,dtype=np.uint8),
        test_mask=np.array(b,dtype=np.uint8),test_house=np.array(test_house,dtype=np.uint8),
        test_distance=np.asarray(distance))


if __name__=="__main__":main()
