"""A free-base Go2 observes a physically registered two-latch maintenance signal."""
from pathlib import Path
import math
import sys
from xml.etree import ElementTree as ET

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'matched_station_move'))
from scene import MovedBuilding, TRACE
from multifloor_scene import A_X, B_X, END, mj
from logic import decide

TRACE_FIELDS=(*TRACE,'facility_intervention_fraction','lower_A_y','lower_B_y','upper_A_latch_y','upper_B_latch_y')


class Facility(MovedBuilding):
    def __init__(self):
        super().__init__('split')
        # Each target is now a movable external fixture. No joint, weld, or
        # externally prescribed force is added to the free robot or elevator.
        root=ET.fromstring(self.xml)
        world=root.find('worldbody')
        for i in range(4):
            panel=world.find(f"geom[@name='panel_{i}']")
            body=ET.SubElement(world,'body',name=f'fixture_{i}',mocap='true')
            world.remove(panel)
            body.append(panel)
        self.xml=ET.tostring(root,encoding='unicode')
        m=self.model=mj.MjModel.from_xml_string(self.xml)
        self.d=mj.MjData(m)
        self.base=m.body('base').id
        self.head=m.body('inspection_head').id
        self.foot_ids={m.geom(x).id for x in ('FL','FR','RL','RR')}
        self.platform=m.geom('platform').id
        self.mid=[int(m.body(f'fixture_{i}').mocapid.item()) for i in range(4)]
        self.panels=[m.geom(f'panel_{i}').id for i in range(4)]
        self.armed=False
        self.fraction=0.

    def initialize(self,c):
        super().setup({**c,'world':15})
        self.armed=False
        self.started=None
        self.completed=None
        self.fraction=0.
        self.old=np.array([(c['old']>>j)&1 for j in range(2)])
        self.touch=np.array([(c['touch']>>j)&1 for j in range(2)])
        command=np.array([(c['command']>>j)&1 for j in range(2)])
        self.new=np.where(self.touch,command,self.old)
        self.start_positions=self.targets([*self.old,0,0])
        self.end_positions=self.targets([*self.new,*self.touch])
        self.d.mocap_pos[self.mid,1]=self.start_positions
        mj.mj_forward(self.model,self.d)

    @staticmethod
    def targets(bits):
        # Off targets sit .85 m behind the calibrated front plane, behind
        # the opaque backboard. On targets occupy the original gauge plane.
        return np.array([(1 if j<2 else -1)*.85*(1-b) for j,b in enumerate(bits)])

    def step(self,cmd):
        d=self.d
        if self.armed and self.started is None and d.qpos[self.slides[0]]>.30*self.h:
            self.started=float(d.time)
        if self.started is not None and self.fraction<1:
            progress=min(1.,max(0.,(d.time-self.started)/.80))
            self.fraction=progress**2*(3.-2.*progress)
            if progress == 1.:
                self.completed=float(d.time)
            d.mocap_pos[self.mid,1]=self.start_positions+self.fraction*(self.end_positions-self.start_positions)
        before=len(self.track)
        super().step(cmd)
        if len(self.track)>before:
            self.track[-1].extend([self.fraction,*self.d.geom_xpos[self.panels,1].tolist()])

    def scan(self,side):
        first=super().scan(side)
        # Replicate agreement of two real, separately timed optical shots.
        start=self.d.time
        while self.d.time<start+.36 and not self.fail:
            self.step(self.locomotion(A_X if side==0 else B_X))
        second=super().scan(side) if not self.fail else dict(bits=[-1,-1],turned=False,time=float(self.d.time),receipts=[])
        bits=[a if a==b and a in (0,1) else -1 for a,b in zip(first['bits'],second['bits'])]
        return dict(turned=first['turned'] and second['turned'],bits=bits,side=side,time=second['time'],frames=[first,second])

    def mission(self,c,action,query=None):
        self.initialize(c)
        self.mark('start')
        old=[]; flags=[]; fresh=[]
        ok=self.read(0,old)
        if ok:
            self.armed=True
            ok=self.transfer(True) and self.walk(B_X)
        if ok:
            ok=self.read(1,flags)
        self.mark('dispatch',bool(ok))
        dispatch=bool(ok and not self.fail)
        returning=False
        if dispatch:
            if action in ('pass','return'):
                returning=action=='return'
            else:
                returning=decide(action,query,old[-1]['bits'],flags[-1]['bits'])
        if dispatch and returning:
            ok=self.transfer(False) and self.walk(A_X) and self.read(0,fresh) and self.transfer(True)
        if ok:
            ok=self.walk(END['up'])
        self.mark('finish',bool(ok))
        t=self.d.geom_xpos[self.panels,1].tolist()
        return dict(action=action,query=query,dispatch=dispatch,returning=returning,elapsed=float(self.d.time),
                    service=bool(ok and not self.fail),reason=self.reason,old=old,flags=flags,fresh=fresh,
                    events=self.events,facility=dict(started=self.started,completed=self.completed,
                    final_y=t)),np.asarray(self.track,np.float32)
