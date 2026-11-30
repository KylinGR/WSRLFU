"""Three real landing gates in one continuous Go2 physics scene."""
from copy import deepcopy
from pathlib import Path
import sys
import importlib.util
from xml.etree import ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'matched_station_move'))
spec = importlib.util.spec_from_file_location('priority_matched_geometry',HERE.parent/'matched_station_move/scene.py')
matched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matched)
MovedBuilding = matched.MovedBuilding
from multifloor_scene import A_X, B_X, CENTER, UP_DOOR, HEIGHT, mj
from pan_scene import Pan

LANDING_X = (A_X, B_X, A_X)
ENTRANCE = (-.48, UP_DOOR+.48, -.48)
NAMES = ('car','gate_A','gate_B','gate_C')
TRACE = ('time','x','y','z','upright','yaw','wx','wy','wz','vx','vy','vz','pan','pan_speed','pan_torque',
         'car_z','car_speed','door_L1','door_L2','door_L3','support_feet','load_N','hoist_N')

def third_floor(xml, height):
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    for old, new in [('floor_A','floor_C'),('back_0','back_2'),('wall_0_0','wall_2_0'),
                     ('wall_0_1','wall_2_1'),('panel_0','panel_4'),('panel_1','panel_5')]:
        geom = deepcopy(world.find(f"geom[@name='{old}']"))
        geom.set('name',new)
        pos = np.fromstring(geom.get('pos'),sep=' ')
        pos[2] += 2*HEIGHT[0]
        geom.set('pos',' '.join(map(str,pos)))
        world.append(geom)
    gate = deepcopy(world.find("body[@name='gate_A']"))
    for item in gate.iter():
        item.set('name',item.get('name').replace('gate_A','gate_C'))
    gate.set('pos',f'-.08 0 {2*HEIGHT[0]}')
    world.append(gate)
    drive = root.find('actuator')
    motor = deepcopy(drive.find("position[@name='gate_A_motor']"))
    motor.set('name','gate_C_motor')
    motor.set('joint','gate_C_slide')
    drive.append(motor)
    world.find("body[@name='car']/joint").set('range','-.04 6.10')
    for key in root.findall('./keyframe/key'):
        for field in ('qpos','ctrl'):
            key.set(field,key.get(field)+' 0')
    for index, label in enumerate('ABC'):
        for name in (f'floor_{label}', f'back_{index}', f'wall_{index}_0', f'wall_{index}_1', f'panel_{2*index}', f'panel_{2*index+1}'):
            geom = world.find(f"geom[@name='{name}']")
            pos = np.fromstring(geom.get('pos'),sep=' ')
            pos[2] += index*(height-HEIGHT[0])
            geom.set('pos',' '.join(map(str,pos)))
        body = world.find(f"body[@name='gate_{label}']")
        pos = np.fromstring(body.get('pos'),sep=' ')
        pos[2] = index*height
        body.set('pos',' '.join(map(str,pos)))
    return ET.tostring(root,encoding='unicode')

class Tower(MovedBuilding):
    def __init__(self, height):
        super().__init__('split')
        self.design_height = height
        self.xml = third_floor(self.xml, height)
        self.model = m = mj.MjModel.from_xml_string(self.xml)
        self.d = mj.MjData(m)
        self.base = m.body('base').id
        self.head = m.body('inspection_head').id
        self.foot_ids = {m.geom(n).id for n in ('FL','FR','RL','RR')}
        self.platform = m.geom('platform').id
        self.slides = [int(m.joint(n+'_slide').qposadr.item()) for n in NAMES]
        self.speeds = [int(m.joint(n+'_slide').dofadr.item()) for n in NAMES]
        self.motors = [m.actuator(n+'_motor').id for n in NAMES]
        assert self.slides == [20,21,22,23] and self.motors == [13,14,15,16]
        self.base_z = {n:float(m.geom(n).pos[2]) for i,k in enumerate('ABC')
                       for n in (f'floor_{k}',f'back_{i}',f'wall_{i}_0',f'wall_{i}_1')}

    def setup_tower(self, config, origin):
        # Upstream initializes the same free-base, policy and motors. Restore
        # all authored heights before it runs, and then place all three decks.
        from multifloor_scene import Building
        assert config['height'] == self.design_height
        Building.setup(self,config)
        self.setpoints = np.zeros(4)
        m,d = self.model,self.d
        for i,k in enumerate('ABC'):
            for name in (f'floor_{k}',f'back_{i}',f'wall_{i}_0',f'wall_{i}_1'):
                m.geom(name).pos[2] = self.base_z[name]
            m.body('gate_'+k).pos[2] = i*self.h
            m.geom('floor_'+k).friction[0] = config['mu']
            for j,offset in enumerate((.32,.58)):
                bit = 2*i+j
                m.geom(f'panel_{bit}').pos[2] = i*self.h+offset if config['world'] & (1<<bit) else -5.
        mj.mj_setConst(m,d)
        mj.mj_resetData(m,d)
        yaw = config['yaw']
        d.qpos[:7] = [LANDING_X[origin],config['offset'],origin*self.h+.42,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        d.qpos[7:19] = self.default
        self.setpoints[0] = origin*self.h
        d.qpos[self.slides[0]] = origin*self.h
        d.ctrl[self.motors[0]] = origin*self.h
        mj.mj_forward(m,d)
        self.deck = origin

    def step(self, cmd):
        d = self.d
        x,z = d.qpos[[0,2]]
        floor = self.deck*self.h if x<0 or x>UP_DOOR else d.qpos[self.slides[0]]
        if d.time>.3 and z-floor<.13:
            self.fail=True
            self.reason='lost_ground_clearance'
            return
        sampled = self.k%5 == 0
        if sampled:
            feet,force = self.support()
            machine = [d.qpos[self.slides[0]],d.qvel[self.speeds[0]],*d.qpos[self.slides[1:]],feet,force,d.actuator_force[self.motors[0]]]
        Pan.step(self,cmd)
        if sampled:
            self.track[-1].extend(machine)
        if self.fail and not self.reason:
            self.reason='unstable_pose_or_corridor_exit'

    def go(self, destination):
        source = self.deck
        if source == destination:
            raise ValueError(source)
        src,dst = source+1,destination+1
        if not self.walk(ENTRANCE[source]) or not self.machine(src,2.26,ENTRANCE[source]):
            return False
        if not self.walk(CENTER):
            return False
        self.mark(f'board_{source+1}_{destination+1}')
        if not self.machine(src,0.,CENTER):
            return False
        if max(abs(self.d.qpos[self.slides[1:]]))>.025:
            self.reason='gate_interlock'
            return False
        self.mark(f'transport_{source+1}_{destination+1}')
        if not self.machine(0,destination*self.h,CENTER):
            return False
        self.deck = destination
        self.mark(f'arrive_{destination+1}')
        if not self.machine(dst,2.26,CENTER) or not self.walk(ENTRANCE[destination]):
            return False
        if not self.machine(dst,0.,ENTRANCE[destination]):
            return False
        return self.walk(LANDING_X[destination])

    def station(self, side):
        return LANDING_X[self.deck],self.deck*self.h,self.deck+1

    def scan(self, side):
        first = super().scan(side)
        start = self.d.time
        while self.d.time < start+.60 and not self.fail:
            self.step(self.locomotion(LANDING_X[self.deck]))
        second = super().scan(side) if not self.fail else dict(bits=[-1,-1],turned=False,time=float(self.d.time),receipts=[])
        values = [a if a==b and a in (0,1) else -1 for a,b in zip(first['bits'],second['bits'])]
        return dict(side=side,turned=first['turned'] and second['turned'],deck=self.deck+1,
                    time=second['time'],bits=values,frames=[first,second])

    def measure(self, receipts):
        success = self.read(int(self.deck==1),receipts)
        receipts[-1]['floor'] = self.deck+1
        return success

    def patrol(self, config, direction, branch, decide=None):
        origin,dest = (0,2) if direction=='up' else (2,0)
        self.setup_tower(config,origin)
        self.mark('start')
        receipts = []
        ok = self.measure(receipts) if branch=='early' else True
        if ok:
            ok = self.go(1) and self.measure(receipts)
        if ok:
            ok = self.go(dest) and self.measure(receipts)
        self.mark('dispatch',bool(ok))
        if decide is not None:
            branch = 'return' if ok and decide(receipts) else 'pass'
        if ok and branch=='return':
            ok = self.go(origin) and self.measure(receipts) and self.go(dest)
        if ok:
            ok = self.walk(LANDING_X[dest]-.22)
        self.mark('finish',bool(ok))
        row = dict(branch=branch,direction=direction,receipts=receipts,service=bool(ok and not self.fail),
                   reason=self.reason,seconds=float(self.d.time),events=self.events)
        return row,np.asarray(self.track,dtype=np.float32)
