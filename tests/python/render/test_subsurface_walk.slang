// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import falcor2.render;
import falcor2.utils;

/// One subsurface walk per thread, entering a scene's geometry at ``entry_ws``
/// through its outward normal ``normal_ws`` along a cosine-weighted direction,
/// as a subsurface lobe samples it. Writes the walk's weight where it left the
/// geometry through a surface facing ``normal_ws`` (the entry face: a
/// reflection), and zero otherwise.
public float3 subsurface_reflection(
    uint thread_id,
    uint seed,
    float3 entry_ws,
    float3 normal_ws,
    float3 albedo,
    float3 radius,
    float anisotropy,
    float ior,
    bool to_outermost
)
{
    UniformSampleGenerator sg = UniformSampleGenerator(seed * 1048576u + thread_id);
    SubsurfaceParameters params = {};
    params.albedo = albedo;
    params.radius = radius;
    params.anisotropy = anisotropy;
    params.ior = ior;

    const Frame frame = Frame(-normal_ws);
    const float3 dir = frame.to_global(square_to_cosine_hemisphere_polar(next_float2(sg)));
    RayQuerySceneIntersector intersector = RayQuerySceneIntersector();
    const Conditional<float, ENABLE_PRECISE_RAY_OFFSETS> standard_offset
        = Conditional<float, ENABLE_PRECISE_RAY_OFFSETS>(0.0);
    const SubsurfaceExit exit
        = trace_subsurface_walk(intersector, entry_ws, normal_ws, dir, params, sg, standard_offset, to_outermost);
    if (!exit.valid)
        return float3(0.0);
    const SurfaceInteraction si = g_scene.make_surface_interaction(exit.hit.unpack(), normal_ws);
    return dot(si.normal_ws, normal_ws) > 0.5 ? exit.weight : float3(0.0);
}

/// 1 if a walk that enters where a ray from ``origin_ws`` along ``dir_ws`` first meets the
/// scene leaves it again, and 0 if it does not. The entry is a traced hit, so it carries its ``ray_offset``.
public float subsurface_walk_leaves(uint thread_id, float3 origin_ws, float3 dir_ws, float3 albedo, float3 radius)
{
    UniformSampleGenerator sg = UniformSampleGenerator(thread_id);
    SubsurfaceParameters params = {};
    params.albedo = albedo;
    params.radius = radius;

    RayQuerySceneIntersector intersector = RayQuerySceneIntersector();
    const SurfaceInteraction si
        = g_scene.make_surface_interaction(intersector.intersect(Ray(origin_ws, dir_ws)), -dir_ws);
    const float3 normal = si.front_normal_ws();
    const float3 dir = Frame(-normal).to_global(square_to_cosine_hemisphere_polar(next_float2(sg)));
    const SubsurfaceExit exit
        = trace_subsurface_walk(intersector, si.position_ws, normal, dir, params, sg, si.ray_offset);
    return exit.valid ? 1.0 : 0.0;
}

/// Chiang's inversion, for the host side to check against its own transcription.
public float3 single_scatter_albedo(float3 albedo)
{
    return subsurface_single_scatter_albedo(albedo);
}

/// The inversion at an anisotropy, as the walk's medium takes it.
public float3 anisotropic_single_scatter_albedo(float3 albedo, float anisotropy)
{
    return subsurface_single_scatter_albedo(albedo, anisotropy);
}

/// Wrenninge's fit, for the host side to check against its own transcription.
public float3 wrenninge_albedo(float3 albedo, float anisotropy)
{
    return subsurface_wrenninge_albedo(albedo, anisotropy);
}
