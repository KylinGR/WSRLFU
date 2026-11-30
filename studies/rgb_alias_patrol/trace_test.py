"""Add read-only motor logging at control ticks. The engine and scripted actions are unchanged."""
import hashlib
import json
import numpy as np
import native


class LoggedScene(native.AliasScene):
    def initialize(self,c):
        self.motor_hash=hashlib.sha256()
        self.ticks=0
        self.prefixes={}
        self.log_enabled=True
        super().initialize(c)

    def step(self,cmd):
        if self.log_enabled:
            for a in ([self.d.time,self.pan_target],cmd,self.d.qpos,self.d.qvel,self.d.ctrl):
                self.motor_hash.update(np.asarray(a,dtype="<f8").tobytes())
        super().step(cmd)
        if self.log_enabled:
            self.motor_hash.update(np.asarray(self.d.ctrl,dtype="<f8").tobytes())
            self.ticks+=1

    def mark(self,name,success=None):
        super().mark(name,success)
        if name=="first_side" or name.startswith("second_"):
            key="before_side_motion" if name=="first_side" else "before_continuation"
            self.prefixes[key]=dict(ticks=self.ticks,sha=self.motor_hash.hexdigest(),time=self.d.time)
            if key=="before_continuation":
                self.log_enabled=False

    def run_branch(self,c,choose,folder):
        row,trace=super().run_branch(c,choose,folder)
        optics={k:float(getattr(self.model.vis.map,k)) for k in ("znear","zfar","fogstart","fogend")}
        (folder/"prefix.json").write_text(json.dumps(dict(checkpoints=self.prefixes,optical_extent=float(self.model.stat.extent),
                                  rendering_fractions=optics,optical_center=self.model.stat.center.tolist()),sort_keys=True)+"\n")
        return row,trace


if __name__=="__main__":
    from pathlib import Path
    here=Path(__file__).resolve().parent
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==(here/"trace_test.sha256").read_text().split()[0]
    native.AliasScene=LoggedScene
    native.main()
