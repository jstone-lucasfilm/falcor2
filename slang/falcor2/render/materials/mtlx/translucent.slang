// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//
// Translucent BSDF ported from OSL/BSDL MTX.
// BSDL: external/dbg_OSL/src/libbsdl/include/BSDL/MTX/bsdf_translucent_impl.h

implementing mtlx;

namespace mtlx {

public struct MxTranslucentBSDF : ILayerableBSDF
{
    public float3 albedo_value = {};

    public __init() { }

    public __init(float3 albedo_value) { this.albedo_value = albedo_value; }

    // ILayerableBSDF


    // TODO: Remove the eval()/eval_pdf() overrides below when
    // https://github.com/shader-slang/slang/issues/12814 is fixed.
    public override float3 eval(
        const float3 wi,
        const float3 wo,
        const BSDFContext bc,
        const BSDFComponent component = BSDFComponent::full_response
    )
    {
        return eval_with_pdf(wi, wo, bc, component).value;
    }

    public override float eval_pdf(
        const float3 wi,
        const float3 wo,
        const BSDFContext bc,
        const BSDFComponent component = BSDFComponent::full_response
    )
    {
        return eval_with_pdf(wi, wo, bc, component).pdf;
    }

    public BSDFEval eval_with_pdf(
        const float3 wi,
        const float3 wo,
        const BSDFContext bc,
        const BSDFComponent component = BSDFComponent::full_response
    )
    {
        MxBsdfSample r = eval_bsdf_sample(wi, wo);
        return BSDFEval(r.pdf > 0.0 ? r.weight * r.pdf : float3(0.0), r.pdf);
    }

    public bool sample(const float3 wi, const BSDFSampleInput input, const BSDFContext bc, out BSDFSample sample)
    {
        sample = {};
        MxBsdfSample r = sample_bsdf_sample(wi, float3(input.u_dir, input.u_lobe));
        if (r.pdf <= 0.0)
            return false;
        sample.wo = r.wo;
        sample.pdf = r.pdf;
        sample.weight = r.weight;
        sample.flags = BSDFFlags::diffuse_transmission;
        return true;
    }


    public AlbedoContributions eval_albedo(const float3 wi)
    {
        // The color as the lobe evaluates it, floored at 0 but not held to 1: a
        // color above 1 transmits more than reaches it, as the lobe renders and
        // as RenderMan's Lama renders it, and the property stream reports what
        // the lobe does. Saturating it here read a color graded to 3.1 as 1.
        // The absorption row holds at 0 where the color passes 1.
        const float3 transmission = max(albedo_value, float3(0.0));
        return AlbedoContributions(float3(0.0), float3(0.0), transmission, max(float3(0.0), float3(1.0) - transmission));
    }

    public RoughnessInformation eval_roughness(const float3 wi)
    {
        // Translucent has no roughness control; treat as fully diffuse.
        RoughnessInformation result = RoughnessInformation(float2(1.0, 1.0), float3(0.0));
        result.kind = k_bsdf_kind_translucent;
        return result;
    }

    public float3 directional_albedo(const float3 wi) { return albedo_value; }

    public float3 layer_opacity(const float3 wi) { return float3(1.0); }

    public property float3 ior_as_reflectance
    {
        get {
            return float3(0.0);
        }
    }

    // Implementation

    // BSDL: bsdf_translucent_impl.h:25-34 eval_impl
    // BSDL ignores the view direction; we keep that contract after translating
    // to Falcor wi/wo naming.
    private MxBsdfSample eval_bsdf_sample(const float3 wi, const float3 wo)
    {
        if (wo.z >= 0.0)
            return MxBsdfSample();
        return MxBsdfSample(wo, albedo_value, abs(wo.z) * float.INV_PI, 1.0);
    }

    // BSDL: bsdf_translucent_impl.h:36-44 sample_impl
    private MxBsdfSample sample_bsdf_sample(const float3 wi, const float3 rnd)
    {
        float3 wo = square_to_cosine_hemisphere_concentric(rnd.xy);
        wo.z = -wo.z;
        return eval_bsdf_sample(wi, wo);
    }
};

public MxTranslucentBSDF create_mx_translucent(float3 color, float3 normal)
{
    return MxTranslucentBSDF(color);
}

} // namespace mtlx
