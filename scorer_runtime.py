"""Require the native M3 scorer; no guessed fallback architecture in F2."""
from infogainvla_modules.scorer import SpatialGlobalMLPScorer

def scorer_origin():
    import inspect
    return inspect.getfile(SpatialGlobalMLPScorer)


def new_scorer(vision_dim=2176):
    """Construct the original InfoGainVLA scorer architecture."""
    return SpatialGlobalMLPScorer(
        vision_dim=vision_dim,
        hidden_dim=256,
        num_views=2,
        grid_size=(16, 16),
    )
