// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// clang-format off: replacement blocks below are not standalone Slang syntax.
public struct $MxMaterialInstanceName : IMaterialInstance
{
    typealias mtlx_ns = $MxAliasesName;
    public Frame shading_frame_ws;
    public mtlx_ns::RootBSDF bsdf;
    public float3 emissive_radiance = {};
    public BSDFEval eval_with_pdf<let Hints : BSDFEvalHints = BSDFEvalHints::both>(
        const SurfaceInteraction si,
        const float3 wo_ws,
        const BSDFComponent component = BSDFComponent::full_response
    )
    {
        float3 wi_ls = shading_frame_ws.to_local(si.wi_ws);
        float3 wo_ls = shading_frame_ws.to_local(wo_ws);
        return bsdf.eval_with_pdf(wi_ls, wo_ls, BSDFContext());
    }
    // The context for a caller that excludes lobe types: the rest as the hint a
    // mixture restricts its leaves to (flat_layering's ``accepts_leaf``); every
    // type, as before, where nothing is excluded.
    static BSDFContext lobe_context(const BSDFFlags excluded) {
        BSDFContext bc = BSDFContext();
        bc.sample_lobe_types_hint = BSDFFlags(uint(BSDFFlags::all) & ~uint(excluded));
        return bc;
    }
    public override BSDFEval eval_lobes_with_pdf(const SurfaceInteraction si, const float3 wo_ws, const BSDFFlags excluded) {
        // A root of one BSDF is restricted whole, a mixture leaf by leaf.
        if (excluded != BSDFFlags::none && !lobes_remain(($MxLobes), excluded))
            return BSDFEval();
        float3 wi_ls = shading_frame_ws.to_local(si.wi_ws);
        float3 wo_ls = shading_frame_ws.to_local(wo_ws);
        return bsdf.eval_with_pdf(wi_ls, wo_ls, lobe_context(excluded));
    }
    public bool sample(const SurfaceInteraction si, const MaterialSampleInput input, out MaterialSample sample) {
        sample = {};
        if (input.lobes_excluded != BSDFFlags::none && !lobes_remain(($MxLobes), input.lobes_excluded))
            return false;
        float3 wi_ls = shading_frame_ws.to_local(si.wi_ws);
        BSDFSample bsdf_sample;
        bool valid = bsdf.sample(wi_ls, input, lobe_context(input.lobes_excluded), bsdf_sample);
        sample.wo_ws = shading_frame_ws.to_global(bsdf_sample.wo);
        sample.pdf = bsdf_sample.pdf;
        sample.weight = bsdf_sample.weight;
        sample.flags = bsdf_sample.flags;
        if (bsdf_sample.has_flag(BSDFFlags::subsurface)) {
            sample.subsurface.albedo = bsdf_sample.subsurface_albedo;
            sample.subsurface.radius = bsdf_sample.subsurface_radius;
            sample.subsurface.anisotropy = bsdf_sample.subsurface_anisotropy;
        }
        return valid;
    }
    public override bool is_emissive() { return any(emissive_radiance > 0.0); }
    public override float3 eval_emissive_radiance() { return emissive_radiance; }
    $MxCollectPropertiesMethod$MxCollectExtraBsdfPropertiesMethod public BSDFFlags
    get_lobe_types(const SurfaceInteraction si)
    {
        return $MxLobes;
    }
};

// clang-format on
