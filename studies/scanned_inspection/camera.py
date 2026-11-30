"""An egocentric RGB camera on Habitat-Sim's collision-constrained mobile agent."""
import math
import json
import magnum as mn
from pathlib import Path
import numpy as np
import habitat_sim
from habitat_sim.utils.common import quat_from_angle_axis

SIZE=256
ACTIONS=('L','F','R')

class Camera:
    def __init__(self,scene,dataset,nav=None,semantics=True):
        opts=habitat_sim.SimulatorConfiguration()
        opts.scene_dataset_config_file=str(Path(dataset).resolve())
        opts.scene_id=str(Path(scene).resolve())
        opts.enable_physics=False
        opts.allow_sliding=False
        opts.gpu_device_id=0
        specs=[]
        for name,sensor_type in ([('rgb',habitat_sim.SensorType.COLOR),('audit',habitat_sim.SensorType.SEMANTIC)] if semantics else [('rgb',habitat_sim.SensorType.COLOR)]):
            sensor=habitat_sim.CameraSensorSpec()
            sensor.uuid=name;sensor.sensor_type=sensor_type;sensor.resolution=[SIZE,SIZE]
            sensor.position=mn.Vector3(0,1.05,0);sensor.hfov=mn.Deg(80)
            specs.append(sensor)
        config=habitat_sim.agent.AgentConfiguration()
        config.height=1.25;config.radius=.12
        config.sensor_specifications=specs
        config.action_space={name:habitat_sim.agent.ActionSpec(name,habitat_sim.agent.ActuationSpec(amount=amt)) for name,amt in [('turn_left',45),('turn_right',45),('move_forward',.25)]}
        self.sim=habitat_sim.Simulator(habitat_sim.Configuration(opts,[config]))
        self.agent=self.sim.get_agent(0)
        if nav is not None:assert self.sim.pathfinder.load_nav_mesh(str(nav))
        assert self.sim.pathfinder.is_loaded
        self.categories={}
        if semantics:
            for obj in self.sim.semantic_scene.objects:
                if obj is None or obj.category is None:continue
                idx=int(obj.id.split('_')[-1])
                self.categories[idx]=obj.category.name().lower()
            descriptor=Path(scene).parent/'info_semantic.json'
            if descriptor.is_file():
                parsed=json.loads(descriptor.read_bytes())
                labels={int(v['id']):v['name'].lower() for v in parsed['classes']}
                self.categories={int(v['id']):labels[int(v['class_id'])] for v in parsed['objects'] if v and int(v['class_id']) in labels}
    def initial(self,seed):
        self.sim.pathfinder.seed(int(seed))
        p=self.sim.pathfinder.get_random_navigable_point()
        angle=np.random.default_rng(seed).uniform(-math.pi,math.pi)
        state=habitat_sim.AgentState();state.position=p;state.rotation=quat_from_angle_axis(angle,np.array([0,1.,0]))
        self.agent.set_state(state)
        return self.agent.get_state()
    def follow(self,state,action):
        self.agent.set_state(state)
        if action!='F':self.agent.act({'L':'turn_left','R':'turn_right'}[action])
        distance=0.;blocked=0
        for _ in range(2):
            before=self.agent.get_state().position.copy()
            blocked+=int(self.agent.act('move_forward'))
            distance+=float(np.linalg.norm(self.agent.get_state().position-before))
        return self.agent.get_state(),distance,blocked
    def observe(self,state):
        self.agent.set_state(state)
        o=self.sim.get_sensor_observations()
        return np.ascontiguousarray(o['rgb'][:,:,:3]),o.get('audit')
    def close(self): self.sim.close()
