"""Produce distributable summary records from reproducibility outputs."""
import hashlib
import json
from pathlib import Path

SUMMARY_FILES={
    'avd_goal_switch':tuple(part+'_'+measure+'.json' for part in ('familiar','unfamiliar') for measure in ('results','verification','native','scope','scope_native','commands'))+('witness.json',),
    'avd_recurrent_transfer':('results.json','native_graph_verification.json','native_driver_verification.json','pose_summary.json','semantic_success.json','semantic_success_graph.json'),
    'avd_later_question':('results.json',),
    'avd_recurrent_deferral':('fit.json','results.json','verification.json','native_verification.json','start_audit.json','transfer_results.json','transfer_verification.json','transfer_native_verification.json','utility.json'),
    'vantage_provenance':('paired_reconstruction.json','training_name_audit.json','pilot_results.json','intervention_results.json'),
    'avd_sensorimotor_suffix':('results.json','verification.json'),
    'avd_recurrent_history':('results.json','continuation_results.json','semantic_results.json','information_results.json','information_verification.json','odometry_results.json','ego_controls.json','official_results.json','official_verification.json','graph_long_verification.json','native_graph_verification.json'),
    'avd_house_calibration':('results.json','branch_results.json','verification.json'),
    'hsr_natural_template_pairs':('results.json',),
    'hsr_signed_error_propagation':('results.json','crosscheck.json','access_verification.json'),
}
OMIT={
    ('avd_recurrent_transfer','semantic_success.json'):{'rows'},
    ('avd_recurrent_deferral','transfer_results.json'):{'first_changed_cases'},
    ('avd_recurrent_deferral','transfer_native_verification.json'):{'cases','stress_cases','examples'},
    ('avd_recurrent_deferral','results.json'):{'first_changed_cases'},
    ('avd_recurrent_deferral','native_verification.json'):{'stress_cases'},
    ('avd_recurrent_transfer','native_graph_verification.json'):{'sample'},
    ('avd_recurrent_history','official_results.json'):{'checkpoint_sha256'},
    ('avd_house_calibration','results.json'):{'first_examples_by_preregistered_order'},
    ('avd_house_calibration','branch_results.json'):{'first_examples'},
    ('avd_house_calibration','verification.json'):{'first_cold_job_with_higher_action_bytes'},
    ('avd_recurrent_history','graph_long_verification.json'):{'sampled_source_rows'},
    ('avd_recurrent_history','native_graph_verification.json'):{'records','upstream_environment_illegal_translation_probes'}
}
def aggregate(study,name,data):
    if (study,name)==('avd_goal_switch','witness.json'):
        out=dict(data)
        out['branches']=[{k:v for k,v in branch.items() if k not in {'common_arrival','final_frame','old_frame','old_index'}} for branch in data['branches']]
        return out
    if study=='avd_goal_switch':
        out={k:v for k,v in data.items() if k not in {'examples','sample','scope_comparison','previous_whole_agreement_counterexample'}}
        if 'scope_comparison' in data:
            def summary(row):
                keys=('room','old_target','new_target','old_annotation','lengths','outcomes','all_correct','whole_agrees','old_whole_agrees')
                result={k:row[k] for k in keys}
                result['same_first_destination']=len(set(row['first']))==1
                return result
            pair=data['scope_comparison']
            out['scope_comparison']=({k:summary(v) for k,v in pair.items() if isinstance(v,dict)} if pair else None)
            case=data['previous_whole_agreement_counterexample']
            out['previous_whole_agreement_counterexample']=summary(case) if case else None
        return out
    if (study,name)==('avd_recurrent_history','graph_long_verification.json') and 'rows' in data:
        original=json.dumps(data,sort_keys=True,indent=2)+'\n'
        data=dict(data)
        rows=data.pop('rows')
        data['private_trace_sha256']=hashlib.sha256(original.encode()).hexdigest()
        data['native_125_decision_jobs']=sum(r['native_steps']==125 for r in rows)
    return {k:v for k,v in data.items() if k not in OMIT.get((study,name),set())}

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')

def read(path):
    return json.loads(Path(path).read_bytes())
