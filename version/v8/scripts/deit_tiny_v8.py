"""Declare the DeiT-Tiny/16 classifier using existing checked image providers."""
from version.v8.scripts.checked_vision_circuit_v8 import image_graph

SHA256 = "21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e"


def graph():
    return image_graph("deit_tiny", height=224, width=224, patch=16, merge=1,
                       channels=192, heads=3, inner=768, layers=12, output_width=1000,
                       tokens=197, projected_rows=1, output_rows=1,
                       patch_elements=196 * 192, norm_scratch=197 * 194)
