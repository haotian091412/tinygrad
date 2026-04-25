import sys, pickle, tempfile, getpass
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from tinygrad.uop.ops import (UOp, UPat, Ops, PatternMatcher, TrackedPatternMatcher, 
                               graph_rewrite, track_rewrites, tracked_keys, tracked_ctxs, 
                               uop_fields, active_rewrites, active_group, _name_cnt, RewriteTrace)
from tinygrad.uop.symbolic import sym
from tinygrad.helpers import Context
from tinygrad.device import Buffer
from tinygrad.viz.serve import load_rewrites, VizData
from tinygrad.helpers import cpu_events

def get_temp_path(filename: str) -> str:
    return (Path(tempfile.gettempdir()) / f"{filename}.{getpass.getuser()}").as_posix()

@track_rewrites(name=True)
def exec_rewrite(sink: UOp, pm_lst: list[PatternMatcher], names: None | list[str] = None) -> UOp:
    for i, pm in enumerate(pm_lst):
        sink = graph_rewrite(sink, TrackedPatternMatcher(pm.patterns), name=names[i] if names else None)
    return sink

if __name__ == "__main__":
    print("Generating UOp trace data...")
    
    for lst in [tracked_keys, tracked_ctxs, active_rewrites, active_group, _name_cnt]: lst.clear()
    Buffer.profile_events.clear()
    cpu_events.clear()
    
    with Context(VIZ=-1, TRACK_MATCH_STATS=2, PROFILE=1):
        a = UOp.variable("a", 0, 10)
        result = exec_rewrite((a + 0) * 1, [sym])
        print(f"Result: {result}")
    
    print(f"\ntracked_keys: {tracked_keys}")
    print(f"tracked_ctxs count: {len(tracked_ctxs)}")
    print(f"uop_fields count: {len(uop_fields)}")
    
    if tracked_ctxs:
        trace = RewriteTrace(tracked_keys.copy(), tracked_ctxs.copy(), uop_fields.copy())
        temp_path = get_temp_path("rewrites.pkl")
        with open(temp_path, "wb") as f:
            pickle.dump(trace, f)
        print(f"\nTrace data saved to: {temp_path}")
        
        data = VizData(trace)
        load_rewrites(data)
        print(f"Loaded contexts: {len(data.ctxs)}")
        for i, ctx in enumerate(data.ctxs):
            print(f"  Context {i}: {ctx['name']}")
            for j, step in enumerate(ctx['steps']):
                print(f"    Step {j}: {step['name']} (query={step['query']})")
    else:
        print("\nNo trace data generated!")
