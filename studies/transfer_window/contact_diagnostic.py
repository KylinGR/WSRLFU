"""Explain the transient rail pause in the second illustration with original MuJoCo contact records."""
from collections import Counter
from pathlib import Path
import json,tempfile
from apparatus import HERE,Window,layout
class ContactWindow(Window):
    def initialize(self,c):
        super().initialize(c);self.contacts=Counter()
    def step(self,cmd):
        super().step(cmd)
        if self.release_time is None or not 6.75<self.d.time-self.release_time<9:return
        for j in range(self.d.ncon):
            pair=sorted(self.model.geom(int(k)).name for k in self.d.contact[j].geom)
            if any(s.startswith('cargo_') for s in pair):self.contacts['/'.join(pair)]+=1
def main():
    s=ContactWindow();rows={}
    with tempfile.TemporaryDirectory() as tmp:
        for act in ('descend','late'):
            r,_=s.run(layout('test',1,1,1),lambda f,lead:act,Path(tmp)/act)
            rows[act]=dict(contacts=dict(s.contacts),elapsed=r['elapsed'],prediction=r['prediction'])
    s.render.close();(HERE/'illustration_contact.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
