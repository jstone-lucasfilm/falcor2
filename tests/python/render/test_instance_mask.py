# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A geometry instance's ray-tracing instance mask, set from Python.

A ray meets an instance only where its inclusion mask shares a bit with the
instance's mask. An instance defaults to the regular-geometry bit every regular
ray includes; a renderer that clears it and sets bits of its own limits the
instance to the rays that include them, such as camera rays alone.
"""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

import falcor2 as f2
import falcor2.testing.helpers as helpers
from falcor2.editor import SceneShaderHelper

REGULAR_GEOMETRY = 0x01
OWN_BIT = 0x08


def _box_scene(device: spy.Device, instance_mask: int | None = None) -> tuple[f2.Scene, f2.GeometryInstance]:
    """A closed unit box below z = 0, its faces wound outward. ``instance_mask`` is set
    on the instance before it enters the scene, where one is given."""
    scene = f2.Scene.create(device)
    material = scene.create_material(f2.StandardMaterial)
    corners = np.array(
        [[x, y, z] for z in (0.0, -1.0) for y in (-1.0, 1.0) for x in (-1.0, 1.0)], dtype=np.float32
    )
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    positions, indices = [], []
    for quad in quads:
        base = len(positions)
        positions.extend(corners[list(quad)])
        indices.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])
    positions = np.array(positions, dtype=np.float32)
    normals = np.zeros_like(positions)
    for i in range(0, len(positions), 4):
        n = np.cross(positions[i + 1] - positions[i], positions[i + 2] - positions[i])
        normals[i : i + 4] = n / np.linalg.norm(n)
    geometry = scene.create_geometry(f2.StaticMeshGeometry)
    geometry.set_mesh_data(
        positions=positions,
        sub_mesh_indices=[np.array(indices, dtype=np.uint32)],
        normals=normals,
        name="box",
    )
    entity = scene.create_entity()
    instance = entity.create_component(f2.GeometryInstance)
    if instance_mask is not None:
        instance.instance_mask = instance_mask
    instance.geometry = geometry
    instance.materials = [material]
    scene.update()
    return scene, instance


def _meets(device: spy.Device, scene: f2.Scene, inclusion_mask: int) -> bool:
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_instance_mask.slang"))
    probe = (
        module.meets_geometry.as_func()
        .type_conformances(scene.requirements.type_conformances)
        .write(helper.bind_scene)
    )
    return bool(probe(inclusion_mask))


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_an_instance_defaults_to_regular_geometry(device_type: spy.DeviceType, device: spy.Device) -> None:
    scene, instance = _box_scene(device)
    assert instance.instance_mask == REGULAR_GEOMETRY
    assert _meets(device, scene, REGULAR_GEOMETRY)
    assert not _meets(device, scene, OWN_BIT)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_a_mask_set_on_a_live_instance_limits_it_to_the_rays_that_include_it(
    device_type: spy.DeviceType, device: spy.Device
) -> None:
    scene, instance = _box_scene(device)
    instance.instance_mask = OWN_BIT
    scene.update()
    assert instance.instance_mask == OWN_BIT
    assert not _meets(device, scene, REGULAR_GEOMETRY)
    assert _meets(device, scene, OWN_BIT)
    assert _meets(device, scene, REGULAR_GEOMETRY | OWN_BIT)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_a_mask_set_before_the_instance_is_built_applies(device_type: spy.DeviceType, device: spy.Device) -> None:
    scene, _ = _box_scene(device, instance_mask=OWN_BIT)
    assert not _meets(device, scene, REGULAR_GEOMETRY)
    assert _meets(device, scene, OWN_BIT)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_a_mask_survives_the_instance_being_rebuilt(device_type: spy.DeviceType, device: spy.Device) -> None:
    """A material change rebuilds the render instance; the mask goes with it."""
    scene, instance = _box_scene(device)
    instance.instance_mask = OWN_BIT
    scene.update()
    instance.materials = [scene.create_material(f2.StandardMaterial)]
    scene.update()
    assert not _meets(device, scene, REGULAR_GEOMETRY)
    assert _meets(device, scene, OWN_BIT)
