import math

MODELS=['DT','RF','XGB','CNN','ETBERT']

def active_time(rows,left,right):
    intervals=[]
    for row in rows:
        if left not in row or right not in row:continue
        a,b=float(row[left]),float(row[right])
        if not math.isfinite(a) or not math.isfinite(b) or b<a:raise ValueError('Invalid stage timestamps')
        intervals.append((a,b))
    total=0.;end=None
    for a,b in sorted(intervals):
        if end is None or a>end:total+=b-a;end=b
        else:total+=max(0.,b-end);end=max(end,b)
    return total

def stage_metrics(rows):
    router_intervals=[dict(start=r.get('router_score_started_s',r.get('features_ready_s')),
                           end=r.get('router_score_finished_s',r.get('router_finished_s')))
                      for r in rows if 'features_ready_s' in r and 'router_finished_s' in r]
    result=dict(Shared_Feature_Time_s=active_time(rows,'router_started_s','features_ready_s'),
        Router_Decision_Time_s=active_time(router_intervals,'start','end'))
    for name in sorted(set(MODELS) | {r['selected_model'] for r in rows if r.get('selected_model')}):
        selected=[r for r in rows if r.get('selected_model')==name]
        result[name+'_Branch_Time_s']=active_time(selected,'expert_started_s','label_returned_s')
        result[name+'_Assigned_Flows']=len(selected)
    return result
