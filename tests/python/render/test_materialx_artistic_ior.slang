// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import slangpy;
import falcor2.render;
import falcor2.utils;

SurfaceInteraction make_surface_interaction(float2 uv, float3 wi)
{
    SurfaceInteraction si = {};
    si.position_ws = float3(uv, 0.0);
    si.wi_ws = wi;
    si.uv = uv;
    si.shading_frame_ws = Frame(float3(0.0, 1.0, 0.0));
    si.normal_ws = si.shading_frame_ws.normal;
    si.front_facing = dot(si.wi_ws, si.normal_ws) >= 0.0;
    si.exterior_ior = 1.0;
    return si;
}

/// The material's evaluation for one direction pair.
public float3 artistic_ior_probe(uint32_t material_id, float2 uv, float3 wi, float3 wo)
{
    const SurfaceInteraction si = make_surface_interaction(uv, wi);
    const ExplicitLodSampler lod_sampler = ExplicitLodSampler(0.0);
    let material = g_scene.get_material(MaterialID(material_id));
    let instance = material.setup_material_instance(si, lod_sampler, MaterialInstanceHints::none);
    return instance.eval(si, wo);
}
