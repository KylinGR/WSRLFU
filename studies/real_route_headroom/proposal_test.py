"""Re-infer every conditional native field with the original model and audit all retained boxes."""
from pathlib import Path
from hashlib import sha256
import argparse,gzip,io,json,sys
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights,fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import pil_to_tensor
H=Path(__file__).resolve().parent;OLD=H.parent/'active_vision_patrol'
sys.path.insert(0,str(OLD))
from audit import intersect,masks,raw
@torch.inference_mode()
def collect(tar,device):
    weight=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    pinned=Path(torch.hub.get_dir())/'checkpoints'/weight.url.split('/')[-1]
    net=fasterrcnn_resnet50_fpn_v2(weights=weight).eval().to(device);chair=weight.meta['categories'].index('chair')
    assert sha256(pinned.read_bytes()).hexdigest()==json.loads((OLD/'lock.json').read_bytes())['detector_sha256']
    outputs={};gold={};source={}
    for p in sorted(OLD.glob('live_*.jsonl.gz')):
        for line in gzip.open(p,'rt'):
            r=json.loads(line)
            for field,o in r['readings'].items():source[r['id'],field]=o
    jobs=[j for j in json.loads((OLD/'geometry.json').read_bytes())['jobs'] if (j['id'],'F') in source]
    out=[];nscore=ncoord=ngray=0;maxscore=maxcoord=0.
    with tar.open('rb') as f:
        for i,j in enumerate(jobs):
            out.append([])
            for k in 'LRM':
                row=j['views'][k];b=raw(f,row['im']);prev=source[j['id'],k]
                assert sha256(b).hexdigest()==prev['rgb_sha256']
                im=Image.open(io.BytesIO(b)).convert('RGB').transpose(Image.Transpose.ROTATE_90)
                d=net([pil_to_tensor(im).to(device).float()/255])[0]
                box=d['boxes'].cpu().numpy();scores=d['scores'].cpu().numpy();labels=d['labels'].cpu().numpy()
                ref,rect=masks(raw(f,row['gold']));ci=np.flatnonzero(labels==chair);ix=ci[np.argmax(scores[ci])] if len(ci) else None
                sc=float(scores[ix]) if ix is not None else 0.
                sb=abs(sc-prev['score']);maxscore=max(maxscore,sb);nscore+=int(sb==0)
                cb=float(np.max(np.abs(box[ix]-np.asarray(prev['box'])))) if ix is not None and prev['box'] is not None else 0.
                assert (ix is None)==(prev['box'] is None);maxcoord=max(maxcoord,cb);ncoord+=int(cb==0)
                assert abs(sc-prev['score'])<5e-4 and cb<.03
                hits=np.array([any(intersect(v,r)>=.30 for r in rect) for v in box],dtype=bool)
                oldok=prev['box'] is not None and any(intersect(prev['box'],r)>=.30 for r in rect)
                top=bool(ix is not None and hits[ix]);assert top==oldok and (sc>=.70)==(prev['score']>=.70) and (sc<=.20)==(prev['score']<=.20)
                flags=[ref,('P' if sc>=.70 else 'N' if sc<=.20 else 'U'),int(top and sc>=.70),int(top),int(hits[ci].any()),int(hits.any())]
                assert flags[2:] == sorted(flags[2:]);out[-1].append(flags)
    flags={'schema':['reference','frozen_token','top_chair_at_original_threshold_matches','top_retained_chair_matches','any_retained_chair_matches','any_retained_category_matches'],'routes':out}
    (H/'proposal_bits.json').write_text(json.dumps(flags,separators=(',',':'))+'\n')
    audit={'routes':len(out),'source_fields':3*len(out),'exact_top_scores':nscore,'exact_top_boxes_or_both_absent':ncoord,'max_abs_score_change':maxscore,'max_abs_box_coordinate_change':maxcoord,'old_top_localization_and_token_invariant':True,'max_retained_boxes':net.roi_heads.detections_per_img,'builtin_box_score_threshold':net.roi_heads.score_thresh,'builtin_nms_iou_threshold':net.roi_heads.nms_thresh,'weight_sha256':sha256(pinned.read_bytes()).hexdigest()}
    (H/'proposal_native_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('tar',type=Path);a.add_argument('--device',default='cuda:0');args=a.parse_args()
    torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
    collect(args.tar,args.device)
