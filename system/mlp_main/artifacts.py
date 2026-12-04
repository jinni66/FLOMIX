from pathlib import Path

def paths(source):
    source=Path(source)

    if (source/"mlp_router.pkl").is_file():
        return (source/"mlp_router.pkl",source/"reference_predictions.csv",source/"reference_summary.csv")
    packaged=(source/'router/frozen_router.pkl',source/'reference/reference_predictions.csv',
              source/'reference/reference_summary.csv')
    if any(p.exists() for p in packaged):
        if not all(p.is_file() for p in packaged):raise ValueError('Incomplete frozen asset package: '+str(source))
        return packaged
    return (source/'training/router/mlp_router.pkl',source/'final_test/parallel_routed_predictions.csv',
            source/'final_test/parallel_routed_summary.csv')
