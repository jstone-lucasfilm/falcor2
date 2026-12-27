// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

implementing mtlx;

namespace mtlx {

namespace flat {

/// Whether a layer over a refracting base is met from behind (``ENABLE_BACK_FACE_LAYER_ORDER``).
public bool layer_met_from_behind(const bool front_facing)
{
    return ENABLE_BACK_FACE_LAYER_ORDER && !front_facing;
}

public float balance_probability(float3 albedo_a, float3 albedo_b)
{
    return mtlx::balance_probability(albedo_a, albedo_b);
}

// Mtlx BSDF eval_albedo follows the MaterialX 1.38 material instance contract, where
// transmission is layer pass-through and transmits[] separately controls real through-material
// transmission. OSL bsdf_mix layering uses BSDL albedo/filter_o directly, so these helpers
// reconstruct the old filter_o-compatible aggregate from codegen-known Mtlx BSDF data.
public enum LayerPassThroughAlbedoMode : int {
    // Use reflection + transmission from eval_albedo().
    scattering = 0,
    // Use reflection only; pass-through remains in filter_o transmission.
    reflection = 1,
    // Active transmissive scatter reports unity, matching BSDL microfacet albedo().
    transmissive_unity = 2,
};

public enum LayerPassThroughTransmissionMode : int {
    // Use physical eval_albedo().transmission.
    physical = 0,
    // Force an opaque filter_o pass-through.
    zero = 1,
    // Force a fully transparent filter_o pass-through.
    one = 2,
    // Add BSDL absorption to physical transmission for layer pass-through.
    absorption = 3,
    // Use absorption unless this is active transmissive scatter.
    absorption_unless_transmissive = 4,
    // Use physical transmission, or for active transmissive scatter the
    // reflection lobes' pass-through (1 - reflection), never the through-material
    // share.
    physical_unless_transmissive = 5,
};

public struct BsdfSummary
{
    public float3 albedo = float3(0.0);
    // The albedo as branch probabilities weigh it. Only sampling reads it, and it departs
    // from the albedo where a lobe's samples would be lost (refraction_sample_share).
    public float3 sample_weight = float3(0.0);
    public float3 opacity = float3(0.0);
    public float3 reflection = float3(0.0);
    public float3 transmission = float3(0.0);
    public RoughnessInformation roughness = RoughnessInformation();
    public float3 ior = float3(0.0);
};

public struct BsdfCompatibilityAlbedo
{
    // BSDL-style albedo used by bsdf_mix branch probabilities and aggregate
    // closure albedo. This is usually reflection + transmission, but some BSDL
    // BSDFs expose a different sample albedo through albedo_impl().
    public float3 sample_albedo = float3(0.0);

    // BSDL filter_o pass-through used by layer opacity. Layer(top, base)
    // attenuates the base by this value; it is not the same contract as
    // through-material transmission exposed by a Falcor material instance.
    public float3 filter_o_transmission = float3(0.0);

    // Through-material transmission reconstructed for the Falcor material
    // instance contract. This is kept separate from filter_o_transmission because
    // OSL/BSDL layer filtering may deliberately block the base while the BSDF
    // still has physical transmission.
    public float3 material_instance_transmission = float3(0.0);
};

public BsdfSummary summarize_bsdf<TBsdf : IBSDF>(
    TBsdf bsdf,
    const float3 bsdf_weight,
    const float3 local_wi,
    const BsdfCompatibilityAlbedo compatibility_albedo
)
{
    BsdfSummary result = {};
    if (mx_hmax(bsdf_weight) <= 0.0) {
        return result;
    }
    float3 sample_albedo = compatibility_albedo.sample_albedo;
    float3 filter_o_transmission = compatibility_albedo.filter_o_transmission;
    float3 graph_transmission = min(compatibility_albedo.material_instance_transmission, sample_albedo);
    float3 graph_reflection = sample_albedo - graph_transmission;
    result.albedo = bsdf_weight * sample_albedo;
    result.sample_weight = result.albedo;
    result.opacity = saturate(bsdf_weight * saturate(float3(1.0) - filter_o_transmission));

    // Rebuild material-instance AlbedoContributions from BSDL sample albedo and graph-aware
    // through-material transmission.
    AlbedoContributions weighted_albedo
        = mtlx::from_scattering_albedo(bsdf_weight * graph_reflection, bsdf_weight * graph_transmission);
    result.reflection = weighted_albedo.reflection;
    result.transmission = weighted_albedo.transmission;
    result.roughness = bsdf.eval_roughness(local_wi);
    result.ior = bsdf_weight * bsdf.ior_as_reflectance;
    return result;
}

float3 layer_pass_through_albedo(
    AlbedoContributions albedo,
    const LayerPassThroughAlbedoMode mode,
    const bool active_transmissive_scatter
)
{
    if (mode == LayerPassThroughAlbedoMode.transmissive_unity && active_transmissive_scatter) {
        return float3(1.0);
    }
    if (mode == LayerPassThroughAlbedoMode.reflection || mode == LayerPassThroughAlbedoMode.transmissive_unity) {
        return albedo.reflection;
    }
    return albedo.reflection + albedo.transmission;
}

float3 layer_pass_through_transmission(
    AlbedoContributions albedo,
    const LayerPassThroughTransmissionMode mode,
    const bool active_transmissive_scatter
)
{
    if (mode == LayerPassThroughTransmissionMode.zero) {
        return float3(0.0);
    }
    if (mode == LayerPassThroughTransmissionMode.one) {
        return float3(1.0);
    }
    if (mode == LayerPassThroughTransmissionMode.absorption_unless_transmissive && active_transmissive_scatter) {
        return float3(0.0);
    }
    float3 physical_transmission = albedo.transmission;
    if (mode == LayerPassThroughTransmissionMode.physical_unless_transmissive) {
        // A transmissive scatter mode's eval_albedo().transmission is light
        // leaving the material, not the layer pass-through; but the pass-through
        // is not zero either. The specification's vertical-layering transmittance
        // of an interface is 1 - E_o over its reflection lobes alone, so a
        // transmissive top hands its base whatever its reflection half does not
        // reflect: everything, for a T-only lobe (reflection 0), which is the
        // leaf every LamaDielectric coat carries beneath its reflection lobe.
        // Zero here dropped the base of every layer(T, base). The closure-tree
        // path computes the same quantity untinted in each lobe's layer_opacity.
        if (active_transmissive_scatter)
            return saturate(float3(1.0) - albedo.reflection);
        // An inert lobe, whose tints leave it neither reflecting nor
        // transmitting, reflects nothing and so passes its base everything,
        // whatever its scatter mode, as its layer_opacity of zero has it on the
        // closure-tree path. Its eval_albedo reports it as absorbing, which read
        // as a pass-through would hide the base: a dielectric that only refracts
        // is a zero-tint reflection lobe over a transmission lobe. Through-material
        // transmission is not this row's (material_instance_transmission), so an
        // inert lobe still transmits nothing out of the material.
        if (all(albedo.reflection <= float3(0.0)) && all(albedo.transmission <= float3(0.0)))
            return float3(1.0);
        return physical_transmission;
    }
    if (mode == LayerPassThroughTransmissionMode.absorption
        || mode == LayerPassThroughTransmissionMode.absorption_unless_transmissive) {
        return physical_transmission + albedo.absorption_r;
    }
    return physical_transmission;
}

float3 material_instance_transmission(
    AlbedoContributions albedo,
    const LayerPassThroughAlbedoMode albedo_mode,
    const LayerPassThroughTransmissionMode transmission_mode,
    const bool active_transmissive_scatter
)
{
    float3 physical_transmission = albedo.transmission;
    if (transmission_mode == LayerPassThroughTransmissionMode.one) {
        return float3(1.0);
    }
    if (transmission_mode == LayerPassThroughTransmissionMode.physical_unless_transmissive) {
        return active_transmissive_scatter ? physical_transmission : float3(0.0);
    }
    if (albedo_mode == LayerPassThroughAlbedoMode.reflection
        || transmission_mode == LayerPassThroughTransmissionMode.zero
        || transmission_mode == LayerPassThroughTransmissionMode.absorption
        || transmission_mode == LayerPassThroughTransmissionMode.absorption_unless_transmissive) {
        return float3(0.0);
    }
    return physical_transmission;
}

// Mtlx bsdf_mix layering has to rebuild the BSDL closure-preparation view
// from Falcor-facing IBSDF data. A normal BSDF eval_albedo() tells us the
// physical reflection/transmission split used by Falcor material instances, but
// OSL/BSDL layering also uses two older BSDF contracts:
//
// - albedo_impl(): drives composite sampling mass and the closure-tree albedo.
// - filter_o(wo): drives pass-through of a layer into its base closure.
//
// Most BSDFs map directly: albedo_impl() is reflection + transmission and
// filter_o() is physical transmission. The mode enums encode the exceptions:
//
// - Transmissive dielectric/generalized-Schlick scatter uses albedo_impl() =
//   unity in BSDL, while filter_o() is the reflection lobes' pass-through
//   (1 - reflection, the specification's vertical-layering transmittance of an
//   interface), so layer(top, base) shows the base through the transmitted
//   share. The real transmission still exists for the material instance, so it
//   is preserved separately.
// - Reflection-only dielectric/generalized-Schlick exposes only reflection as
//   sample albedo; any pass-through sits in filter_o().
// - Sheen is reflection-only: its BSDL filter_o() represents upper-hemisphere
//   absorption, not through-material transmission.
// - Transparent/surface-unlit and simple BTDF BSDFs can force full
//   pass-through, because they are transport through the surface rather than
//   upper-layer opacity.
//
// Keeping these rules here lets generated bsdf_mix shaders ask for one opaque
// compatibility bundle instead of spelling out the BSDL-specific conversions at
// every BSDF site.
public BsdfCompatibilityAlbedo bsdf_compatibility_albedo(
    AlbedoContributions albedo,
    const LayerPassThroughAlbedoMode albedo_mode,
    const LayerPassThroughTransmissionMode transmission_mode,
    const bool active_transmissive_scatter
)
{
    BsdfCompatibilityAlbedo result = {};
    result.sample_albedo = layer_pass_through_albedo(albedo, albedo_mode, active_transmissive_scatter);
    result.filter_o_transmission
        = layer_pass_through_transmission(albedo, transmission_mode, active_transmissive_scatter);
    result.material_instance_transmission
        = material_instance_transmission(albedo, albedo_mode, transmission_mode, active_transmissive_scatter);
    return result;
}

/// Whether a mixture's leaf scatters into a lobe type the context's hint accepts.
///
/// A caller that excludes lobe types (a path tracer allowing no caustics, after a
/// diffuse bounce) narrows ``BSDFContext.sample_lobe_types_hint``; a leaf all of
/// whose types it leaves out contributes nothing to the mixture's value or
/// density, and a sample of it is rejected, so the mixture's density stays the
/// one its accepted leaves are sampled with. The leaf's types are read from the
/// kind it reports (``bsdf_kind_lobe_types``), and only where the hint narrows.
public bool accepts_leaf<TBsdf : IBSDF>(TBsdf bsdf, const float3 local_wi, const BSDFContext bc)
{
    if (bc.sample_lobe_types_hint == BSDFFlags::all)
        return true;
    const BSDFFlags types = bsdf_kind_lobe_types(bsdf.eval_roughness(local_wi).kind);
    return (uint(types) & uint(bc.sample_lobe_types_hint)) != 0;
}

public BSDFEval eval_bsdf_with_pdf<TBsdf : IBSDF>(
    TBsdf bsdf,
    const float3 bsdf_weight,
    Frame bsdf_frame,
    const float3 wi,
    const float3 wo,
    const BSDFContext bc
)
{
    if (mx_hmax(bsdf_weight) <= 0.0) {
        return BSDFEval();
    }
    float3 local_wi = bsdf_frame.to_local(wi);
    if (!accepts_leaf(bsdf, local_wi, bc))
        return BSDFEval();
    float3 local_wo = bsdf_frame.to_local(wo);
    BSDFEval result = bsdf.eval_with_pdf(local_wi, local_wo, bc);
    result.value *= bsdf_weight;
    return result;
}

public bool sample_bsdf<TBsdf : IBSDF>(
    TBsdf bsdf,
    const float3 bsdf_weight,
    Frame bsdf_frame,
    const float3 wi,
    const BSDFSampleInput input,
    const BSDFContext bc,
    out BSDFSample sample
)
{
    sample = {};

    if (mx_hmax(bsdf_weight) <= 0.0) {
        return false;
    }
    float3 local_wi = bsdf_frame.to_local(wi);
    if (!accepts_leaf(bsdf, local_wi, bc))
        return false;
    BSDFSample local_sample = {};
    bool valid = bsdf.sample(local_wi, input, bc, local_sample);
    if (!valid)
        return false;
    sample = local_sample;
    sample.wo = bsdf_frame.to_global(local_sample.wo);
    sample.weight *= bsdf_weight;
    return true;
}

} // namespace flat

} // namespace mtlx
