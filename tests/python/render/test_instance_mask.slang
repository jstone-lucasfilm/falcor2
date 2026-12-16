// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import falcor2.render;
import falcor2.utils;

/// Whether a ray straight down onto the scene from z = 1 meets geometry, tracing
/// with ``inclusion_mask`` as the ray's instance inclusion mask.
public uint meets_geometry(uint inclusion_mask)
{
    RayQuerySceneIntersector intersector = RayQuerySceneIntersector(OpacityEvaluator(0), inclusion_mask);
    return uint(intersector.intersect(Ray(float3(0.0, 0.0, 1.0), float3(0.0, 0.0, -1.0))).valid);
}
