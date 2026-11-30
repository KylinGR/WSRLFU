"""Reintegrate the work order intervention with fresh physics and classifier. Compare the archived route, report and native trajectory."""
import hashlib,json,tempfile
from pathlib import Path
import numpy as np
from mission import HERE,OLD,Order,Recorded,config
from temporal_lock import verify
def main():
    verify();robot=Recorded();threshold=json.loads((OLD/'fit.json').read_text())['threshold'];done=[]
    with tempfile.TemporaryDirectory() as workspace:
        for w in (0,2):
            for target in (0,1):
                p=HERE/'test_raw/000'/f'w{w}'/f't{target}/selective';old=json.loads((p/'mission.json').read_text());ctrl=Order('selective',target,threshold)
                temp=Path(workspace)/f'{w}-{target}';row,track=robot.mission(config(0,w),ctrl,temp,predict=ctrl.read)
                native=np.load(p/'trace.npz',allow_pickle=False)['trajectory']
                identical=bool(np.array_equal(track,native))
                if not identical or any(row[k]!=old[k] for k in ('returned','declared','service','elapsed')):raise ValueError((w,target,'motion or report mismatch'))
                if [q['feat'] for q in row['reads']]!=[q['feat'] for q in old['reads']]:raise ValueError((w,target,'different RGB feature bank'))
                flags=[q['sha']==s['sha'] for q,s in zip(row['reads'],old['reads'])]
                done.append(dict(layout=0,world=w,target=target,returned=row['returned'],declared=row['declared'],elapsed=row['elapsed'],identical_trajectory=identical,byte_identical_rgb=flags,total_rgb=len(flags)))
    print(json.dumps(done,indent=2))
if __name__=='__main__':main()
