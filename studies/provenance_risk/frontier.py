"""The unique-prefix special case: compile all-subset error curves to proof lifetimes."""
from itertools import product
from pathlib import Path
import json

STATES=((-1,-1),(0,0),(0,2),(1,0),(1,2))
LEVELS=range(4)  # three emitting levels and forced halt

def named_record(fields,order,mask,j):
    proof=[]
    for i in order:
        bit,last=fields[i]
        if not mask>>i&1 or last<j or bit==-1:
            return None
        proof.append(i)
        if bit:return (i,tuple(proof))
    return (-1,tuple(proof))

def birth(fields,order):
    record=named_record(fields,order,(1<<len(fields))-1,0)
    if record is None:return None
    value,P=record
    return value,P,min(fields[i][1] for i in P)

def check():
    n=4
    # Verify exact values and witness identity for each available subset and level, including empty.
    comparisons=error_checks=0
    for fields in product(STATES,repeat=n):
        for order in (tuple(range(n)),tuple(reversed(range(n)))):
            record=birth(fields,order)
            for j in LEVELS:
                seen=set()
                for mask in range(1<<n):
                    observed=named_record(fields,order,mask,j)
                    prediction=None
                    if record is not None:
                        val,proof,last=record
                        if j<=last and all(mask>>i&1 for i in proof):
                            prediction=(val,proof)
                    assert observed==prediction
                    if observed:seen.add(observed)
                    comparisons+=1
                # For any arbitrary per-atom valid/invalid audit vector, all-branch maximal error is forced-full.
                for wrong_mask in range(1<<n):
                    from_subsets=any(any(wrong_mask>>i&1 for i in proof) for _,proof in seen)
                    from_compiled=bool(record and j<=record[2] and any(wrong_mask>>i&1 for i in record[1]))
                    assert from_subsets==from_compiled
                    error_checks+=1
    return {'scope':'static priority order, fixed per-view/polarity witness and nested withdrawals',
            'all_subset_values_and_witnesses':comparisons,
            'all_subset_joint_error_comparisons':error_checks}

if __name__=='__main__':
    result=check();print(result)
    (Path(__file__).resolve().parent/'frontier_results.json').write_text(json.dumps(result,indent=2)+'\n')
