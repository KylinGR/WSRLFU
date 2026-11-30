"""Compact quantitative source for manuscript figures; every displayed number has a denominator."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent
def load(name):return json.loads((P/name).read_bytes())
n=load('fresh_results.json');ret=load('query_order.json');q=load('grid_query.json');main=load('results.json')
out={'natural_simulation':{'independent_layouts':n['layouts'],'worlds':n['paired']['worlds'],'conditional_pairs':n['paired'],
     'identification':n['conditions'],'side_condition':n['lookups_by_side'],'elapsed_seconds':n['mean_elapsed']},
     'calibration':{'minimum_recourse':{k:v['retrospective_minimum'] for k,v in ret.items()},
                    'minimum_ordinary':{k:v['minimum_rows_with_separate_root_bounds'] for k,v in load('model_costs.json').items()}},
     'composed':{'conditions':96,'model_rows_available':main['summary']['eager_total_rows'],
                 'ordinary':main['summary']['absolute']['total_reads'],'paired':main['summary']['paired']['total_reads'],
                 'exact_recourse':main['summary']['recourse']['total_reads'],'three_knot':q['summary']['cells']}}
(P/'figure_data.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
