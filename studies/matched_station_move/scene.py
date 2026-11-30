"""Move the entire two-channel B bay while fixing the Go2, floor, service location and instrument."""
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'multifloor_patrol'))
from multifloor_scene import A_X, B_X, END, TRACE, Building, mj

SPLIT = ('|', '|A', '|B', '|AB', '|BA', 'A|', 'A|B')
TOGETHER = (*SPLIT, 'B|', 'B|A', 'AB|', 'BA|')
TAGS = {'split': SPLIT, 'together': TOGETHER}
B_FIXTURES = ('wall_1_0', 'wall_1_1', 'back_1', 'panel_2', 'panel_3')


class MovedBuilding(Building):
    def __init__(self, geometry):
        if geometry not in TAGS:
            raise ValueError(geometry)
        super().__init__()
        self.geometry = geometry

    def station(self, side):
        if side == 1 and self.geometry == 'split':
            return B_X, self.h, 'upper'
        return A_X, 0., 'lower'

    def setup(self, c):
        super().setup(c)
        # The upstream resets upper fixture and panel heights on every layout. Move
        # the whole bay horizontally and vertically, using absolute positions.
        # Absent panels stay in their canonical, non-observable parking position.
        if self.geometry == 'together':
            for name in B_FIXTURES:
                slot = self.model.geom(name).pos
                slot[0] = A_X + (float(name[-1]) * 1.32 - .66 if name.startswith('wall_') else 0.)
                if name in ('panel_2','panel_3') and slot[2] < 0:
                    continue
                slot[2] -= self.h
        # Use the same forward/constant initialization in both interventions.
        q = self.d.qpos.copy()
        mj.mj_setConst(self.model, self.d)
        mj.mj_resetData(self.model, self.d)
        self.d.qpos[:] = q
        mj.mj_forward(self.model, self.d)

    def scan(self, side):
        """Use the same pan feedback, beam elevations, panel crossing and hit criterion for either placement."""
        x, height, deck = self.station(side)
        sign = 1 if side == 0 else -1
        start = self.d.time
        turned = False
        while self.d.time < start + 3. and not self.fail:
            center = self.d.xpos[self.head]
            angle = math.atan2(sign * 1.65 - center[1], x - center[0]) - self.yaw()
            self.pan_target = float(np.clip(math.atan2(math.sin(angle),math.cos(angle)), -3., 3.))
            if abs(self.pan_target-self.d.qpos[self.pq]) < .035 and abs(self.d.qvel[self.pv]) < .15:
                turned = True
                break
            self.step(self.locomotion(x))
        rec = dict(side=side, turned=turned, started=start, time=float(self.d.time),
                   deck=deck, station=[x,float(height)], bits=[-1,-1], receipts=[])
        if not turned:
            return rec
        mj.mj_forward(self.model,self.d)
        for channel, offset in enumerate((.32,.58)):
            site=self.model.site(f'inspection_ray_{channel}').id
            origin=self.d.site_xpos[site].copy()
            rays=self.directions@self.d.site_xmat[site].reshape(3,3).T
            dt=np.divide(sign*1.48-origin[1],rays[:,1],out=np.full(len(rays),-1.),where=abs(rays[:,1])>1e-9)
            intersections=origin+dt[:,None]*rays
            index=int(np.argmin(np.where(dt>0,abs(intersections[:,2]-(height+offset)),np.inf)))
            cross=intersections[index]
            direction=rays[index]
            hit_id=np.array([-1],np.int32)
            distance=float(mj.mj_ray(self.model,self.d,origin,direction,None,1,self.head,hit_id))
            plane=float(sign*(origin[1]+distance*direction[1])) if distance>=0 else None
            cover=bool(dt[index]>0 and abs(cross[0]-x)<=.55-1e-6 and abs(cross[2]-height-offset)<=.045-1e-6)
            bit=1 if cover and plane is not None and abs(plane-1.48)<.025 else 0 if cover and plane is not None and abs(plane-1.90)<.025 else -1
            rec['bits'][channel]=bit
            rec['receipts'].append(dict(origin=origin.tolist(),direction=direction.tolist(),distance=distance,
                elevation_deg=int(self.elevations[index]),plane=plane,gauge_crossing=cross.tolist(),gauge_coverage=cover,bit=bit,
                hit_geom=self.model.geom(int(hit_id[0])).name if hit_id[0]>=0 else None))
        return rec

    def read(self, side, history):
        row=self.scan(side);history.append(row)
        if not row['turned']:
            return False
        self.mark('read_'+'AB'[side])
        self.pan_target=0.;start=self.d.time;station=self.station(side)[0]
        while self.d.time<start+3. and not self.fail:
            if abs(self.d.qpos[self.pq])<.035 and abs(self.d.qvel[self.pv])<.15:
                return True
            self.step(self.locomotion(station))
        if not self.reason:
            self.reason='head_return_timeout'
        return False

    def route(self, config, tag):
        if tag not in TAGS[self.geometry]:
            raise ValueError((self.geometry,tag))
        self.setup(config)
        before, after=tag.split('|')
        early=[];late=[]
        self.mark('start')
        deck='lower';ok=True
        for character in before:
            if ok:
                side='AB'.index(character)
                assert self.station(side)[2]==deck
                ok=self.read(side,early)
        if ok:
            ok=self.transfer(True) and self.walk(B_X)
            deck='upper'
        self.mark('service_before_request',bool(ok))
        for character in after:
            if not ok:
                break
            side='AB'.index(character);x,h,dest=self.station(side)
            if dest!=deck:
                ok=self.transfer(dest=='upper') and self.walk(x)
                deck=dest
            if ok:
                ok=self.read(side,late)
        if ok and deck=='lower':
            ok=self.transfer(True)
        if ok:
            ok=self.walk(END['up'])
        self.mark('finish',bool(ok))
        return dict(geometry=self.geometry,tag=tag,terminal='up',early_reads=early,late_reads=late,
                    service=bool(ok and not self.fail),failure=bool(self.fail),failure_reason=self.reason,
                    seconds=float(self.d.time),events=self.events),np.asarray(self.track,np.float32)
