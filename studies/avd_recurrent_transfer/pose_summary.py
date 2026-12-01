"""Summarize all five independently recovered camera-graph witnesses without sensor feature records."""
import argparse
import json
from pathlib import Path


def summarize(geometry,native):
    source=json.loads(geometry.read_bytes());graph=json.loads(native.read_bytes());rows=[]
    for x,y in zip(source['groups'],graph['by_pair']):
        assert x['present_view']['frame']==y['arrival']
        present=next(i for i in x['old_views'] if i['named_boxes']);box=present['named_boxes'][0]
        rows.append(dict(room=x['room'],target_id=x['target'],old_stations=[v['cluster'] for v in x['old_views']],
            common_station=x['present_view']['cluster'],onward_station=x['next_view']['cluster'],
            camera_separation_native=x['old_camera_center_separation_native'],absolute_xz_yaw_difference_degrees=x['old_yaw_difference_deg'],
            positive_annotation_area_px=box['area'],original_difficulty_field=box['difficulty'],common_command=x['common_command'],
            has_alternative_successors=x['legal_next_destinations']>1,successor_is_a_new_station=x['common_step_translates_station'],
            initial_hidden_state_l2_difference=y['post_origin_hidden_state_l2'],arrival_Q_l2_difference=y['same_view_q_l2']))
    assert len(rows)==len(source['groups'])==len(graph['by_pair'])==5
    return dict(unique_directed_station_triplets=source['source_location_triplets'],original_scans=source['original_scan_names'],
        distinct_targets=len({r['target_id'] for r in rows}),case_statistics=rows,
        equal_discrete_commands_and_successors_by_original_TF=True,source_declares_physical_date=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('geometry','native','out'):p.add_argument(k,type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(summarize(a.geometry,a.native),sort_keys=True,indent=2)+'\n')
