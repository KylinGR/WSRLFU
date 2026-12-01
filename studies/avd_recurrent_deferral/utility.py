"""Compute exact preference boundaries from reported paired strict-instance outcomes."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def compare(baseline, gate, correct, wrong, open_key, steps):
    def select(counts):
        return dict(correct=counts[correct],wrong=counts[wrong],open=counts[open_key],steps=counts[steps])
    original, selected=select(baseline),select(gate)
    gain=selected["correct"]-original["correct"]
    avoided=original["wrong"]-selected["wrong"]
    cost=selected["steps"]-original["steps"]
    assert avoided>0 and cost>0
    return dict(jobs=baseline["assigned"],original=original,frozen_gate=selected,
                gain_correct=gain,avoided_wrong=avoided,extra_actions=cost,
                abstention_strictly_preferred_at_zero_action_cost_if_w_greater_than=str(Fraction(-gain,avoided)),
                maximum_action_cost_intercept=str(Fraction(gain,cost)),maximum_action_cost_slope_in_w=str(Fraction(avoided,cost)))


def build(a):
    disc=json.loads(a.discovery.read_bytes())["metrics"];trans=json.loads(a.transfer.read_bytes())["metrics"]
    value={}
    for label,source,keys,metric in (
        ("familiar_targets",disc,("all","Home_010_1","Home_015_1"),("correct","wrong","open","actions")),
        ("unfamiliar_targets",trans,("jobs","Home_001_2","Home_003_2","Home_005_2"),("exact_correct","exact_wrong","exact_open","steps"))):
        value[label]={k:compare(source["never"][k]["counts"],source["detector"][k]["counts"],*metric) for k in keys}
    result=dict(strict_instance_utility="correct - w*wrong - c*actions; timeout=0, w>=0, c>=0",
                condition="delta_correct + avoided_wrong*w - extra_actions*c > 0; equality is a tie",
                sources={p.name:sha256(p.read_bytes()).hexdigest() for p in (a.discovery,a.transfer)},
                thresholds=value)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("discovery","transfer","out"):
        p.add_argument(k,type=Path)
    build(p.parse_args())
