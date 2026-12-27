// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

implementing render;

// Shared render link-time options. Subsystem-specific options stay with their implementations.

// Fixed scene configuration
// Supplied by scene settings. Consumers must not override these independently of the scene.

/// Apply texture coordinate corrections for a lower-left UV origin, as specified by SceneConfig.uv_origin.
public extern static const bool UV_ORIGIN_LOWER_LEFT = false;

/// The scene's LSS geometry is built from native acceleration structure primitives, which ray queries must test for.
/// False where the device lacks them and the scene intersects LSS geometry procedurally. The native queries are then
/// left out of the shader, because their SPIR-V extension is one that such a device rejects.
public extern static const bool ENABLE_HARDWARE_LSS = true;

// Scene capabilities
// Supplied by scene settings from resolved requirements. Consumers must use the scene capability policy.

/// Retain hit information for scene-backed geometry property reads.
public extern static const bool ENABLE_GEOMETRY_PROPERTIES = true;

/// Scene shader capability; output writers still select which offered AOVs are consumed.
public extern static const bool ENABLE_MATERIAL_AOVS = true;

/// Allow renderers to track interiors required by solid-surface transmission.
public extern static const bool ENABLE_SOLID_TRANSMISSION = true;

/// Scene settings select material opacity evaluation from the resolved opacity capability.
public extern struct OpacityEvaluator : IOpacityEvaluator = AcceptAllHitsEvaluator;

// Renderer overrides
// Renderers may specialize these options when composing shaders.

/// Select eval_consistent when reconstructing or reusing sampled contributions through material evaluation.
/// Native preserves continuation estimators without requiring an additional full-response evaluation.
public extern static const MaterialSampleWeightPolicy MATERIAL_SAMPLE_WEIGHT_POLICY
    = MaterialSampleWeightPolicy::native;

/// Renderers can specialize this constant to enable conservative triangle ray offsets.
public extern static const bool ENABLE_PRECISE_RAY_OFFSETS = false;

/// Whether a MaterialX layer over a refracting base takes its closures in the order
/// a ray from behind meets them: the base first, then the top.
///
/// The specification's layer scales the base by the top's transmittance on either
/// face. Light leaving through a coated glass is then dimmed by the coat on its way
/// out, although it met the glass first. Specialized true, a hit on the back face
/// takes the base at its full weight, and scales the top by the base's transmittance.
/// A layer over a diffuse transmission, such as a coated cloth, keeps the
/// specification's order.
///
/// It is not energy conserving. The base transmits all that it does not reflect, and
/// the top then reflects a share of the same light, so a renderer opts in.
/// ``bsdf_mix`` layering reads it, and ``closure_tree`` does not.
public extern static const bool ENABLE_BACK_FACE_LAYER_ORDER = false;

/// Caller opt-in for hardware triangle backface culling on eligible instances.
public extern static const bool ENABLE_TRIANGLE_BACKFACE_CULLING = false;
