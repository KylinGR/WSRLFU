"""Reproduce one named native benchmark from each upstream release before the patrol comparison."""
import argparse
import contextlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from run import HERE,kaps

AB_REV='b80ea2370f3fe6457f5323eda83753d618b47b3d'
KAPS_REV='4d35eef6c442521139d1786e31c6d6fbf322788f'


def parse_ab(path):
    lines=path.read_text().split('Agent policy:')
    return float(lines[0].strip().splitlines()[-1].split()[0]),lines[1].strip()


def main():
    p=argparse.ArgumentParser();p.add_argument('--ab',type=Path,required=True);p.add_argument('--kaps',type=Path,required=True)
    p.add_argument('--kpython',required=True);a=p.parse_args()
    import subprocess
    for loc,rev in ((a.ab,AB_REV),(a.kaps,KAPS_REV)):
        assert subprocess.check_output(['git','-C',str(loc),'rev-parse','HEAD'],text=True).strip()==rev
        assert not subprocess.check_output(['git','-C',str(loc),'diff','--name-only','HEAD'])
    sys.path.insert(0,str(a.ab));import AB_HSVI
    key='RockSample_MEPOMDP_2corners_N2_G1.txt'
    with TemporaryDirectory(prefix='native-author-checks-') as td:
        work=Path(td);result=work/'rocksample.txt'
        with (work/'rocksample.log').open('w') as log, contextlib.redirect_stdout(log):
            AB_HSVI.AB_HSVI(str(a.ab/'Models'/key),.95,1,str(result))
        current,policy=parse_ab(result);up,reference=parse_ab(a.ab/'Results'/key)
        assert current==up and policy==reference
        maintenance=kaps(a,work,work/'unused','maintenance',1)
        ks=maintenance['results']['1']
        assert abs(ks['regret']-ks['bound'])<1e-7 and round(ks['regret'],1)==555.4
        out={'bovy':{'revision':AB_REV,'model':key,'discount':.95,'epsilon':1,'observed':current,
                     'upstream_logged':up,'policy_and_nature_probabilities_identical':True,'solution':policy,
                     'elapsed_s':float(result.read_text().split('Agent policy:')[0].strip().splitlines()[-1].split()[1])},
             'kaps':{'revision':KAPS_REV,'model':'author maintenance-small, 6 states, 4 actions, 18 models','k':1,
                     'observed':ks['regret'],'certified_bound':ks['bound'],'paper_appendix_E_rounded':555.4,'elapsed_s':ks['native_seconds']}}
        (HERE/'upstream_benchmarks.json').write_text(json.dumps(out,indent=2)+'\n')
        print(out)
if __name__=='__main__':main()
