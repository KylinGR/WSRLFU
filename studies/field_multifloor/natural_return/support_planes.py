"""Post-design diagnostic for the orientation and height of the observed landings."""
import sys,json
import numpy as np
from registry import P,V,h5py
from ouster.sdk import client
def main():
    n='spot_indoor_stairs';s=P/'source';q=json.loads((P/'registry.json').read_text())[n]
    meta=client.SensorInfo((s/'metadata.json').read_text());lut=client.XYZLut(meta)
    with h5py.File(s/(n+'_pose_gt.h5')) as f:W=np.linalg.inv(f['Ln_T_L0'][:])
    rows={}
    for ix in [q['early']]+[e[k] for e in q['events'] for k in ('high','low')]:
        with np.load(s/f'end_native_{ix:04d}.npz') as f:rg=f['ranges']
        native=lut(rg)[rg>0];xyz=native@W[ix,:3,:3].T+W[ix,:3,3];delta=xyz-W[ix,:3,3]
        cand=xyz[(np.linalg.norm(delta[:,:2],axis=1)<2.0)&(delta[:,2]<-.22)&(delta[:,2]>-1.5)]
        # Horizontal-plane diagnostic. Search all 2 cm bins and count returns
        # within 4 cm, then fit a local plane to the strongest height band.
        centers=np.arange(W[ix,2,3]-1.5,W[ix,2,3]-.22,.02)
        heights=np.sort(cand[:,2]);sums=np.searchsorted(heights,centers+.04)-np.searchsorted(heights,centers-.04)
        h=centers[np.argmax(sums)];near=cand[abs(cand[:,2]-h)<.04]
        coef=np.linalg.lstsq(np.column_stack((near[:,:2]-W[ix,:2,3],np.ones(len(near)))),near[:,2],rcond=None)[0]
        rows[ix]=dict(centered_height_m=float(coef[2]),tilt_deg=float(np.degrees(np.arctan(np.linalg.norm(coef[:2])))),
                      candidate_count=len(cand),inlier_count=len(near),xy_span=np.ptp(near[:,:2],axis=0).tolist())
    (P/'plane_diagnostic.json').write_text(json.dumps(rows,indent=2)+'\n');print(rows)
if __name__=='__main__':main()
