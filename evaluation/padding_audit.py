"""Compare canonical and padded kitchens under identical actions and observations."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from training.research_protocol import LAYOUTS, write_json


def audit_layout(layout, horizon=400, seed=1000):
    from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.mdp.actions import Action
    from training.padded_layouts import get_padded_mdp
    from training.checkpoint_policy import agent_from_policy
    from types import SimpleNamespace
    canonical=OvercookedEnv.from_mdp(OvercookedGridworld.from_layout_name(layout,old_dynamics=True),horizon=horizon)
    padded=OvercookedEnv.from_mdp(get_padded_mdp(layout),horizon=horizon)
    dummy=SimpleNamespace(observation_space=SimpleNamespace(shape=(9,5,104)),config={},model=SimpleNamespace(get_initial_state=lambda:[]))
    # Encoders use real inference code; no model weights or Ray runtime are needed.
    adapter=agent_from_policy(dummy,0,canonical)
    padded_adapter=agent_from_policy(dummy,0,padded)
    rng=random.Random(seed);scores=[0.,0.];hasher=hashlib.sha256()
    for step in range(horizon):
        left=adapter.featurize(canonical.state);right=padded_adapter.featurize(padded.state)
        for seat in (0,1):np.testing.assert_array_equal(left[seat],right[seat])
        actions=tuple(rng.choice(Action.ALL_ACTIONS) for _ in (0,1))
        a,ra,da,_=canonical.step(actions);b,rb,db,_=padded.step(actions)
        assert a.to_dict()==b.to_dict(),f'{layout}: dynamics differ at {step}'
        assert ra==rb and da==db,f'{layout}: reward or horizon mismatch'
        scores[0]+=ra;scores[1]+=rb;hasher.update(repr((actions,a.to_dict(),ra)).encode())
    return {'layout':layout,'steps':horizon,'both_seat_encodings_match':True,'dynamics_and_rewards_match':True,
            'seed':seed,'team_return':scores[0],'trace_sha256':hasher.hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--horizon',type=int,default=400);a=p.parse_args()
    if a.horizon<1:p.error('positive horizon required')
    checks=[audit_layout(l,a.horizon) for l in LAYOUTS]
    result={'passed':True,'scope':'random-action canonical/padded state, reward, horizon and stacked-encoding parity; not proof padding is harmless to learning', 'checks':checks}
    write_json(a.output,result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
