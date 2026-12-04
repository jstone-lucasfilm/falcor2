# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``artistic_ior`` clamps its edge color to [0, 1], as genglsl's does.

Gulbrandsen's mapping interpolates the index between n_max and n_min by the edge
color, so an edge color above 1 extrapolates past n_min to a negative index,
which the conductor Fresnel reads as a dielectric's: at a reflectivity of 0.99
an edge color of 1.03 gives an index near -10, which reflects 0.68 rather than
0.99. Such an edge color arises from a color converted into the working space,
which may leave [0, 1] at a saturated hue. Each case renders a conductor whose
edge color leaves [0, 1] in one channel against the same conductor with that
channel at the bound: the two must evaluate alike.
"""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

import falcor2 as f2
import falcor2.testing.helpers as helpers


def _document(reflectivity: str, edge_color: str) -> str:
    return f"""<materialx version="1.39" colorspace="lin_rec709">
  <artistic_ior name="ior" type="multioutput">
    <input name="reflectivity" type="color3" value="{reflectivity}" />
    <input name="edge_color" type="color3" value="{edge_color}" />
  </artistic_ior>
  <conductor_bsdf name="metal" type="BSDF">
    <input name="ior" type="color3" nodename="ior" output="ior" />
    <input name="extinction" type="color3" nodename="ior" output="extinction" />
    <input name="roughness" type="vector2" value="0.2, 0.2" />
  </conductor_bsdf>
  <surface name="surface" type="surfaceshader">
    <input name="bsdf" type="BSDF" nodename="metal" />
  </surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="surface" />
  </surfacematerial>
</materialx>"""


# (reflectivity, edge color past the bound, the same edge color at the bound)
_CASES = {
    "above_one": ("0.99, 0.73, 0.30", "1.03, 0.98, 0.71", "1.0, 0.98, 0.71"),
    "below_zero": ("0.6, 0.6, 0.6", "0.5, -0.2, 0.5", "0.5, 0.0, 0.5"),
}

_DEVICE_TYPES = [
    device_type
    for device_type in helpers.DEFAULT_DEVICE_TYPES
    if device_type in (spy.DeviceType.d3d12, spy.DeviceType.vulkan)
]


def _evaluate(device: spy.Device, document: str) -> np.ndarray:
    scene = f2.Scene.create(device)
    props = f2.Properties()
    props["mtlx_buffer"] = document
    props["mtlx_node_name"] = "M"
    material = scene.create_material(f2.MaterialXMaterial, props)
    scene.update()

    from falcor2.editor import SceneShaderHelper

    helper = SceneShaderHelper(device)
    source_module = spy.Module.load_from_file(device, "render/test_materialx_artistic_ior.slang")
    module, _ = helper.prepare(scene, source_module)
    probe = (
        module.artistic_ior_probe.as_func()
        .type_conformances(scene.requirements.type_conformances)
        .write(helper.bind_scene)
        .return_type(spy.Tensor)
    )
    # Normal incidence, and an oblique pair.
    wi = np.array([(0.0, 1.0, 0.0), (0.6, 0.8, 0.0)], dtype=np.float32)
    wo = np.array([(0.0, 1.0, 0.0), (-0.6, 0.8, 0.0)], dtype=np.float32)
    result = probe(
        material_id=int(material.material_id),
        uv=np.full((2, 2), 0.5, dtype=np.float32),
        wi=wi,
        wo=wo,
    )
    return np.asarray(result.to_numpy(), dtype=np.float64).reshape(2, 3)


@pytest.mark.parametrize("device_type", _DEVICE_TYPES)
@pytest.mark.parametrize("case", sorted(_CASES))
def test_an_edge_color_past_its_bound_shades_as_the_bound(device_type: spy.DeviceType, case: str) -> None:
    device = helpers.get_device(device_type)
    reflectivity, past, bound = _CASES[case]
    got = _evaluate(device, _document(reflectivity, past))
    expected = _evaluate(device, _document(reflectivity, bound))
    assert np.all(expected > 0.0)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-7)
