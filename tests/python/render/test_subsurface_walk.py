# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The path-traced subsurface walk against a host-side reference on a deep slab.

A slab much thicker than the mean free path and much wider than it is the
semi-infinite half-space the albedo inversion is defined on: a walk entering
through the top face and leaving through it again reflects the authored colour
(Chiang's inversion is fitted so that it does), whatever the radius. The
reference is the same walk run on the host (``_reference_reflectance``), so the
test pins the device walk to the model rather than to a fit tolerance; the
fit's own accuracy is checked separately against its published tolerance.

Under a forward-scattering phase function the inversion is scaled by
Wrenninge's anisotropy-aware fit (Pixar Technical Memo 17-07, section 6),
so the slab still reflects
the authored colour; at zero anisotropy it is Chiang's fit exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

import falcor2 as f2
import falcor2.testing.helpers as helpers
from falcor2.editor import SceneShaderHelper

# The slab: 2 x 2 wide and 1 deep, top face at z = 0, so a 0.002 mean free path
# puts the sides and bottom out of reach of all but a negligible share of walks.
HALF_WIDTH = 1.0
DEPTH = 1.0
RADIUS = 0.002
THREADS = 1 << 17


def _chiang(albedo: np.ndarray) -> np.ndarray:
    a = np.asarray(albedo, np.float64)
    return 1.0 - np.exp(-5.09406 * a + 2.61188 * a * a - 4.31805 * a**3)


def _wrenninge(albedo: np.ndarray, g: float) -> np.ndarray:
    """Wrenninge's anisotropy-aware single-scatter albedo, transcribed from the memo's fit."""
    a = np.asarray(albedo, np.float64)
    g2, g3, g4, g5, g6, g7 = (g**k for k in range(2, 8))
    aa = (1.8260523782 - 1.28451056436 * g - 1.79904629312 * g2 + 9.19393289202 * g3 - 22.8215585862 * g4
          + 32.0234874259 * g5 - 23.6264803333 * g6 + 7.21067002658 * g7)  # fmt: skip
    bb = 4.98511194385 + 0.127355959438 * np.exp(
        31.1491581433 * g - 201.847017512 * g2 + 841.576016723 * g3 - 2018.09288505 * g4
        + 2731.71560286 * g5 - 1935.41424244 * g6 + 559.009054474 * g7
    )  # fmt: skip
    cc = (1.09686102424 - 0.394704063468 * g + 1.05258115941 * g2 - 8.83963712726 * g3 + 28.8643230661 * g4
          - 46.8802913581 * g5 + 38.5402837518 * g6 - 12.7181042538 * g7)  # fmt: skip
    dd = (0.496310210422 + 0.360146581622 * g - 2.15139309747 * g2 + 17.8896899217 * g3 - 55.2984010333 * g4
          + 82.065982243 * g5 - 58.5106008578 * g6 + 15.8478295021 * g7)  # fmt: skip
    ee = 4.23190299701 + 0.00310603949088 * np.exp(
        76.7316253952 * g - 594.356773233 * g2 + 2448.8834203 * g3 - 5576.68528998 * g4
        + 7116.60171912 * g5 - 4763.54467887 * g6 + 1303.5318055 * g7
    )  # fmt: skip
    ff = (2.40602999408 - 2.51814844609 * g + 9.18494908356 * g2 - 79.2191708682 * g3 + 259.082868209 * g4
          - 403.613804597 * g5 + 302.85712436 * g6 - 87.4370473567 * g7)  # fmt: skip
    blend = a**0.25
    return (1.0 - blend) * aa * np.arctan(bb * a) ** cc + blend * dd * np.arctan(ee * a) ** ff


def _single_scatter_albedo(albedo: float, anisotropy: float) -> float:
    """The walk's inversion: Chiang's fit, scaled by Wrenninge's anisotropic over its isotropic value."""
    chiang = float(_chiang(albedo))
    if anisotropy <= 0.0:
        return chiang
    return float(np.clip(chiang * _wrenninge(albedo, anisotropy) / _wrenninge(albedo, 0.0), 0.0, 1.0))


def _henyey_greenstein_cosine(g: float, u: np.ndarray) -> np.ndarray:
    s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
    return (1.0 + g * g - s * s) / (2.0 * g)


def _reference_reflectance(
    albedo: float, ior: float = 1.0, anisotropy: float = 0.0, paths: int = 200_000, seed: int = 7
) -> float:
    """A host walk on a semi-infinite slab: the share of energy leaving the top.

    Entry is cosine-weighted into the slab. Total internal reflection at ``1/ior``
    is tested on the entry segment only, as the device walk does. A non-zero
    ``anisotropy`` deflects each direction by Henyey-Greenstein about a uniform
    azimuth; at zero it is drawn uniformly, as for isotropic scattering.
    """
    rng = np.random.default_rng(seed)
    alpha = _single_scatter_albedo(albedo, anisotropy)
    sin2_critical = 1.0 / (ior * ior) if ior > 1.0 else 1.0
    z = np.zeros(paths)
    mu = np.sqrt(rng.random(paths))
    weight = np.ones(paths)
    first = np.ones(paths, bool)
    alive = np.ones(paths, bool)
    out = 0.0
    for _ in range(20000):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        d = -np.log(1.0 - rng.random(idx.size))
        z_new = z[idx] + mu[idx] * d
        escaped = z_new < 0.0
        tir = escaped & first[idx] & (1.0 - mu[idx] ** 2 > sin2_critical)
        leave = escaped & ~tir
        out += weight[idx[leave]].sum()
        alive[idx[leave]] = False
        refl = idx[tir]
        z[refl] = 0.0
        mu[refl] = np.sqrt(rng.random(refl.size))
        inside = idx[~escaped]
        z[inside] = z_new[~escaped]
        weight[inside] *= alpha
        if anisotropy == 0.0:
            mu[inside] = 2.0 * rng.random(inside.size) - 1.0
        else:
            cos_theta = _henyey_greenstein_cosine(anisotropy, rng.random(inside.size))
            sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))
            phi = 2.0 * np.pi * rng.random(inside.size)
            m = mu[inside]
            mu[inside] = np.clip(
                m * cos_theta + np.sqrt(np.maximum(0.0, 1.0 - m * m)) * sin_theta * np.cos(phi), -1.0, 1.0
            )
        first[inside] = False
        low = inside[weight[inside] < 0.2]
        survive = rng.random(low.size) < weight[low] / 0.2
        weight[low[survive]] = 0.2
        alive[low[~survive]] = False
    return out / paths


def _slab_scene(
    device: spy.Device, depth: float = DEPTH, slabs: tuple[tuple[float, float], ...] | None = None
) -> f2.Scene:
    """A slab ``depth`` deep below z = 0, or one closed slab for each (top, bottom) of ``slabs``."""
    scene = f2.Scene.create(device)
    material = scene.create_material(f2.StandardMaterial)
    h = HALF_WIDTH
    # Outward-wound quads: top, bottom, and the four sides.
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    positions, indices = [], []
    for span in slabs or ((0.0, -depth),):
        corners = np.array([[x, y, z] for z in span for y in (-h, h) for x in (-h, h)], dtype=np.float32)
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
        name="slab",
    )
    entity = scene.create_entity()
    instance = entity.create_component(f2.GeometryInstance)
    instance.geometry = geometry
    instance.materials = [material]
    scene.update()
    return scene


def _device_reflectance(
    device: spy.Device,
    albedo: float,
    ior: float = 1.0,
    anisotropy: float = 0.0,
    slabs: tuple[tuple[float, float], ...] | None = None,
    to_outermost: bool = False,
) -> float:
    scene = _slab_scene(device, slabs=slabs)
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_subsurface_walk.slang"))
    walk = (
        module.subsurface_reflection.as_func()
        .type_conformances(scene.requirements.type_conformances)
        .write(helper.bind_scene)
        .return_type(spy.Tensor)
    )
    thread_ids = spy.Tensor.from_numpy(device, np.arange(THREADS, dtype=np.uint32))
    result = walk(
        thread_ids,
        1,
        spy.float3(0.0, 0.0, 0.0),
        spy.float3(0.0, 0.0, 1.0),
        spy.float3(albedo),
        spy.float3(RADIUS),
        anisotropy,
        ior,
        to_outermost,
    ).to_numpy()
    return float(np.asarray(result).reshape(-1, 3).mean(axis=0).mean())


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_single_scatter_albedo_is_chiangs_fit(device_type: spy.DeviceType, device: spy.Device) -> None:
    scene = _slab_scene(device)
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_subsurface_walk.slang"))
    for a in (0.05, 0.3, 0.7):
        value = module.single_scatter_albedo(spy.float3(a))
        np.testing.assert_allclose(np.array([value.x, value.y, value.z]), _chiang(a), rtol=1e-5)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("albedo", [0.1, 0.4, 0.8])
def test_slab_reflectance_matches_the_reference_walk(
    device_type: spy.DeviceType, device: spy.Device, albedo: float
) -> None:
    measured = _device_reflectance(device, albedo)
    expected = _reference_reflectance(albedo)
    assert measured == pytest.approx(expected, rel=0.03, abs=0.004)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_slab_reflectance_is_the_authored_albedo(device_type: spy.DeviceType, device: spy.Device) -> None:
    # The inversion's purpose: a semi-infinite slab reflects the authored colour.
    for albedo in (0.2, 0.5):
        assert _device_reflectance(device, albedo) == pytest.approx(albedo, rel=0.06)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_wrenninge_fit_matches_its_transcription(device_type: spy.DeviceType, device: spy.Device) -> None:
    scene = _slab_scene(device)
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_subsurface_walk.slang"))
    for g in (0.0, 0.3, 0.6, 0.8, 0.95):
        for a in (0.05, 0.3, 0.7):
            value = module.wrenninge_albedo(spy.float3(a), g)
            np.testing.assert_allclose(np.array([value.x, value.y, value.z]), _wrenninge(a, g), rtol=1e-4)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_isotropic_inversion_is_chiangs_fit_exactly(device_type: spy.DeviceType, device: spy.Device) -> None:
    # An isotropic walk is unchanged by the anisotropy-aware inversion, to the bit.
    scene = _slab_scene(device)
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_subsurface_walk.slang"))
    for a in (0.0, 0.05, 0.3, 0.7, 1.0):
        chiang = module.single_scatter_albedo(spy.float3(a))
        for g in (0.0, -0.3):
            value = module.anisotropic_single_scatter_albedo(spy.float3(a), g)
            assert (value.x, value.y, value.z) == (chiang.x, chiang.y, chiang.z)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_anisotropic_inversion_stays_an_albedo(device_type: spy.DeviceType, device: spy.Device) -> None:
    scene = _slab_scene(device)
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_subsurface_walk.slang"))
    for g in (0.3, 0.8, 1.0):
        for a in (0.0, 0.5, 1.0):
            value = module.anisotropic_single_scatter_albedo(spy.float3(a), g)
            assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in (value.x, value.y, value.z))
        value = module.anisotropic_single_scatter_albedo(spy.float3(0.5), g)
        assert value.x == pytest.approx(_single_scatter_albedo(0.5, g), rel=1e-4)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_anisotropic_slab_reflectance_matches_the_reference_walk(
    device_type: spy.DeviceType, device: spy.Device
) -> None:
    measured = _device_reflectance(device, 0.4, anisotropy=0.6)
    expected = _reference_reflectance(0.4, anisotropy=0.6)
    assert measured == pytest.approx(expected, rel=0.03, abs=0.004)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("anisotropy", [0.6, 0.8])
def test_anisotropic_slab_reflectance_is_the_authored_albedo(
    device_type: spy.DeviceType, device: spy.Device, anisotropy: float
) -> None:
    # Chiang's fit alone reflects 56-76% of the albedo at 0.6 and 33-57% at 0.8 here.
    for albedo in (0.3, 0.6):
        assert _device_reflectance(device, albedo, anisotropy=anisotropy) == pytest.approx(albedo, rel=0.06)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_entry_total_internal_reflection_matches_the_reference(
    device_type: spy.DeviceType, device: spy.Device
) -> None:
    measured = _device_reflectance(device, 0.4, ior=1.2)
    expected = _reference_reflectance(0.4, ior=1.2)
    assert measured == pytest.approx(expected, rel=0.03, abs=0.004)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("precise", [False, True])
def test_a_walk_stays_in_a_part_thinner_than_the_standard_step(
    device_type: spy.DeviceType, device: spy.Device, precise: bool
) -> None:
    # The standard step is at least 4.6e-5 units, so it starts the walk beyond the far
    # face of a thinner sheet, where it is lost. The least step that clears the entry
    # keeps the walk inside, and nearly every one then leaves through a face.
    scene = _slab_scene(device, depth=2e-5)
    helper = SceneShaderHelper(device)
    module, _ = helper.prepare(scene, spy.Module.load_from_file(device, "render/test_subsurface_walk.slang"))
    walk = (
        module.subsurface_walk_leaves.as_func()
        .constants({"ENABLE_PRECISE_RAY_OFFSETS": precise})
        .type_conformances(scene.requirements.type_conformances)
        .write(helper.bind_scene)
        .return_type(spy.Tensor)
    )
    thread_ids = spy.Tensor.from_numpy(device, np.arange(1 << 14, dtype=np.uint32))
    leaves = walk(
        thread_ids,
        spy.float3(0.1, 0.2, 1.0),
        spy.float3(0.0, 0.0, -1.0),
        spy.float3(0.9),
        spy.float3(1e-5),
    ).to_numpy()
    share = float(np.asarray(leaves).mean())
    assert share > 0.9 if precise else share == 0.0


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_a_walk_to_the_outermost_surface_takes_overlapping_parts_as_one(
    device_type: spy.DeviceType, device: spy.Device
) -> None:
    # A thin slab lies over a deep one and overlaps it by half its depth. A walk that
    # leaves at the first surface it meets does so at the deep slab's top, inside the
    # thin one. One that goes on to the outermost scatters as it does in a single slab.
    albedo = 0.5
    overlapping = ((0.0, -RADIUS), (-0.5 * RADIUS, -DEPTH))
    one_slab = _device_reflectance(device, albedo)
    first = _device_reflectance(device, albedo, slabs=overlapping)
    outermost = _device_reflectance(device, albedo, slabs=overlapping, to_outermost=True)
    assert abs(first - one_slab) > 0.1
    assert outermost == pytest.approx(one_slab, rel=0.02)
    # Alone, a closed slab has no surface inside it, and the switch changes nothing
    # beyond the rounding of a kernel compiled apart.
    assert _device_reflectance(device, albedo, to_outermost=True) == pytest.approx(one_slab, rel=1e-3)
