// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//
// MaterialX generalized Schlick BSDF ported from OSL/BSDL MTX.
// BSDL: external/dbg_OSL/src/libbsdl/include/BSDL/MTX/bsdf_schlick_impl.h
// BSDL: external/dbg_OSL/src/libbsdl/include/BSDL/MTX/bsdf_schlick_decl.h
//
// Reuses the dielectric BVN refraction path (DielectricBSDF<SchlickFresnel> in
// BSDL); mtlx inlines the same math here with Schlick-specific Fresnel.

implementing mtlx;

namespace mtlx {

public struct MxCompensatedGeneralizedSchlickBSDF<
    TFresnel : IMxRefractiveFresnelPolicy,
    TCompensation : IMxRefractiveCompensationPolicy,
    TScatter : IMxScatterModePolicy> : ILayerableBSDF
{
    public float2 roughness_xy;
    public TFresnel fresnel;
    public float3 reflection_tint;
    public float3 transmission_tint;
    public bool retroreflective;
    public bool backfacing;

    public __init() { }

    public __init(
        float2 roughness_xy,
        TFresnel fresnel,
        float3 reflection_tint,
        float3 transmission_tint,
        bool retroreflective,
        bool backfacing
    )
    {
        this.roughness_xy = roughness_xy;
        this.fresnel = fresnel;
        this.reflection_tint = reflection_tint;
        this.transmission_tint = transmission_tint;
        this.retroreflective = retroreflective;
        this.backfacing = backfacing;
    }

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
        // MaterialX retroreflection affects reflection events only; transmission directions remain unchanged.
        const float3 eval_wi = retroreflective && wi.z * wo.z > 0.0 ? mx_retroreflect(wi) : wi;
        MxBsdfSample r = eval_bsdf_sample(eval_wi, wo);
        // The hint conditions the proposal density, including for directions with a
        // nonzero physical value that the restricted sampler cannot produce.
        const float pdf = bc.sample_lobe_types_hint == BSDFFlags::all
            ? r.pdf
            : spec_eval(eval_wi, wo, bc.sample_lobe_types_hint).pdf;
        return BSDFEval(r.pdf > 0.0 ? r.weight * r.pdf : float3(0.0), pdf);
    }

    public bool sample(const float3 wi, const BSDFSampleInput input, const BSDFContext bc, out BSDFSample sample)
    {
        sample = {};
        MxBsdfSample r = sample_bsdf_sample(wi, float3(input.u_dir, input.u_lobe), bc.sample_lobe_types_hint);
        if (r.pdf <= 0.0)
            return false;
        sample.wo = retroreflective && wi.z * r.wo.z > 0.0 ? mx_retroreflect(r.wo) : r.wo;
        sample.pdf = r.pdf;
        sample.weight = r.weight;
        sample.flags = sample_lobe_types(wi, sample.wo);
        return true;
    }


    public AlbedoContributions eval_albedo(const float3 wi)
    {
        if (!dorefl() && !dorefr())
            return AlbedoContributions(float3(0.0), float3(1.0), float3(0.0), float3(0.0));

        const float E_ms = layer_energy(wi);
        float3 reflection;
        float3 transmission;
        if (!dorefr()) {
            // The reflection-only transmission is the layer pass-through the
            // generated bsdf_mix code reads, so it must obey the layering
            // invariant: built from the F0/F90 that define this lobe's
            // reflectance, not from the eta-keyed energy tables, and reduced
            // to the achromatic scalar mean of genglsl's avgDirAlbedo -- an
            // artistic tint's colour is absorption, not pass-through.
            //
            // The reflection row is the lobe's own Fresnel at the query angle,
            // as the dielectric leaf reports it, so the property stream's
            // normal-incidence query reads color0 at every roughness. Reporting
            // the directional albedo here made it the analytic fit's F90 term at
            // a sharp width and its energy loss at a rough one: +6% of color0 at
            // alpha 0.0001 and -66% at alpha 1, which a consumer inverting it as
            // an F0 reads as a reflectance error of that size. The pass-through
            // below and layer_opacity keep the directional albedo, which is what
            // the base actually receives (pass_through_albedo, which on a
            // backfacing hit is the lobe's own, total internal reflection
            // included).
            // The bsdf_mix root also reads this row as the lobe's sample
            // albedo, so it sets the share of samples a Schlick top draws: the
            // estimator is unbiased under either value, and the old one
            // oversampled a near-mirror top over transmission (the
            // transmission isolate's render RMSE 0.1015 -> 0.0834 at 64 spp
            // with its BSDF unchanged).
            reflection = reflection_tint * fresnel.eval(abs(wi.z));
            transmission = float3(1.0 - pass_through_albedo(wi));
        } else {
            const float3 F = fresnel.eval(abs(wi.z));
            reflection = F * (1.0 - E_ms) * reflection_tint;
            transmission = (float3(1.0) - F) * (1.0 - E_ms) * transmission_tint;
        }

        reflection = saturate(reflection);
        transmission = saturate(transmission);
        return AlbedoContributions(
            reflection,
            max(float3(0.0), float3(1.0) - reflection - transmission),
            transmission,
            float3(0.0)
        );
    }

    public RoughnessInformation eval_roughness(const float3 wi)
    {
        // A Schlick leaf has no complex ior, so the conductor rows carry its
        // authored curve instead: extinction holds color90 and ior.x the
        // exponent, the kind telling a consumer which reading applies. Without
        // them the property stream saw only F0, and a textured color90 could
        // only be recovered as a constant.
        RoughnessInformation result = RoughnessInformation(
            roughness_xy, float3(0.0), fresnel.schlick_color90(), float3(fresnel.schlick_exponent(), 0.0, 0.0)
        );
        result.kind = k_bsdf_kind_generalized_schlick;
        return result;
    }

    public float3 directional_albedo(const float3 wi)
    {
        if (dorefr())
            return float3(1.0);
        // The same lobe pass_through_albedo measures, so a layer's top/base sample
        // split and its base scale describe one energy budget on either face.
        return reflection_tint * (backfacing ? reflection_albedo_estimate(wi) : layer_directional_albedo(wi));
    }

    // The layering invariant: what this lobe does not reflect it hands down, so
    // its opacity is its own directional albedo -- built from the F0/F90 that
    // define its reflectance, not from the derived eta the energy tables key on
    // (a dielectric model that never consults the Schlick colours, under which
    // a lobe reflecting nothing still occluded everything beneath it). The
    // reduction to a scalar mean and the exclusion of reflection_tint both
    // match genglsl's avgDirAlbedo: transmittance is the untinted unreflected
    // share, so an artistic tint's colour is absorption, not pass-through.
    // eval_albedo's reflection-only transmission is 1 minus this same scalar,
    // because the generated bsdf_mix layering reads the pass-through from
    // there rather than from this method.
    //
    // The transmittance is over the reflection lobes alone (the specification's
    // vertical-layering transmittance), so a transmissive scatter mode does not
    // make the top opaque: a T-only lobe passes everything and an RT lobe passes
    // what its reflection half does not reflect. See dielectric.slang.
    public float3 layer_opacity(const float3 wi)
    {
        if (!dorefl())
            return float3(0.0);
        return saturate(float3(pass_through_albedo(wi)));
    }

    public property float3 ior_as_reflectance
    {
        get {
            return fresnel.eval(1.0);
        }
    }

    // Implementation

    private bool dorefl() { return TScatter::dorefl(reflection_tint); }

    private bool dorefr() { return TScatter::dorefr(transmission_tint); }

    private float3 layer_directional_albedo(const float3 wi)
    {
        return fresnel.layer_directional_albedo(abs(wi.z), microfacet_average_alpha(roughness_xy));
    }

    // The scalar share of incident light this reflection-only lobe keeps from the
    // layers beneath it: the layer equation's E_top, reduced to the achromatic mean
    // genglsl's avgDirAlbedo takes. On the front face it is the analytic albedo fit
    // of F0/F90, as genglsl computes it. On a backfacing hit that fit is the wrong
    // lobe: the Fresnel policy carries the inverted index there and reflects
    // everything past the critical angle, so the lobe as it evaluates reflects far
    // more than the front-face fit says, and a base beneath it was handed the
    // difference as well -- light arriving from inside a Schlick-over-diffuse
    // layer left with 1.30 of what arrived. The backfacing share is therefore
    // the lobe's own directional albedo, estimated from its GGX distribution and
    // Fresnel policy as dielectric.slang's reflection_albedo_estimate does, so the
    // total internal reflection is smeared by the roughness exactly as the lobe
    // smears it. Front-facing results are unchanged.
    private float pass_through_albedo(const float3 wi)
    {
        if (!backfacing)
            return dot(layer_directional_albedo(wi), float3(1.0 / 3.0));
        return dot(reflection_albedo_estimate(wi), float3(1.0 / 3.0));
    }

    /// The share of samples this lobe draws beside others, relative to its full share.
    /// Less than one only for a lobe that only refracts, met from the denser side: past
    /// the critical angle its microfacets reflect everything, and a sample of it is lost.
    public float refraction_sample_share(const float3 wi)
    {
        if (dorefl() || !dorefr() || fresnel.refraction_eta() >= 1.0)
            return 1.0;
        return refracted_sample_share(make_ggx_dist(roughness_xy), fresnel, wi);
    }

    private float3 reflection_albedo_estimate(const float3 wi)
    {
        const float3 wi_up = float3(wi.x, wi.y, abs(wi.z));
        MxGGXDist dist = make_ggx_dist(roughness_xy);
        const float roughness = microfacet_roughness(roughness_xy);
        float3 sum = float3(0.0);
        for (uint k = 0; k < LAYER_ALBEDO_SAMPLES; ++k) {
            const float2 rnd = hammersley_2d(k, LAYER_ALBEDO_SAMPLES);
            const float3 m = dist.sample_for_refl(wi_up, rnd.x, rnd.y);
            const float3 wo = reflect(-wi_up, m);
            if (wo.z <= 0.0)
                continue;
            const float3 F = fresnel.eval(dot(m, wi_up));
            sum += eval_ggx_reflection_lobe(
                dist, F, TCompensation::reflection_scale(roughness, wi_up.z, F), wi_up, wo
            ).weight;
        }
        return saturate(sum / float(LAYER_ALBEDO_SAMPLES));
    }

    private float layer_energy(float3 wi)
    {
        return TCompensation::layer_energy(
            dorefl(),
            dorefr(),
            backfacing,
            fresnel.refraction_eta(),
            microfacet_roughness(roughness_xy),
            wi.z
        );
    }

    private MxBsdfSample spec_eval(const float3 wi, const float3 wo, BSDFFlags sample_lobe_types_hint)
    {
        // Restrict the sampling distribution, not the physical scatter mode used by compensation.
        const bool do_reflect = dorefl() && is_set(sample_lobe_types_hint, BSDFFlags::reflection);
        const bool do_refract = dorefr() && is_set(sample_lobe_types_hint, BSDFFlags::transmission);
        if ((!do_reflect && wo.z >= 0.0) || (!do_refract && wo.z <= 0.0))
            return MxBsdfSample();
        MxGGXDist dist = make_ggx_dist(roughness_xy);
        const float roughness = microfacet_roughness(roughness_xy);
        if (!dorefr()) {
            const float3 m = normalize(wi + wo);
            const float3 F = fresnel.eval(dot(m, wi));
            return eval_ggx_reflection_lobe(dist, F, TCompensation::reflection_scale(roughness, wi.z, F), wi, wo);
        }

        const float cos_NO = wi.z;
        const float cos_NI = wo.z;
        const bool both_scatter = do_reflect && do_refract;
        if (cos_NI > 0.0) {
            if (!do_reflect)
                return MxBsdfSample();
            const float3 m = normalize(wi + wo);
            const float cos_MO = dot(m, wi);
            if (cos_MO <= 0.0)
                return MxBsdfSample();
            const float D = dist.D(m);
            const float G1 = dist.G1(wi);
            const float3 F = fresnel.eval(cos_MO);
            const float Fmax = mx_hmax(F);
            if (Fmax <= 0.0)
                return MxBsdfSample();
            const float D_refl_D = dist.D_refl_D(wi, m);
            const float D_refl = D_refl_D * D;
            // BSDL's MTX Schlick helper is a combined R/T helper. Advanced
            // layering can feed us as a T-only IBSDF; in that case reflection
            // is absent and the Fresnel branch probability must be one only
            // for true combined R/T BSDFs.
            const float branch_pdf = both_scatter ? balance_probability(F, float3(1.0) - F) : 1.0;
            const float3 out_value = F * TCompensation::refractive_reflection_scale(roughness, wi.z, F)
                * (dist.G2_G1(wo, wi) * G1 / (D_refl_D * branch_pdf));
            const float pdf = D_refl / (4.0 * cos_NO) * branch_pdf;
            return MxBsdfSample(wo, out_value, pdf, 0.0);
        } else if (cos_NI < 0.0) {
            if (!do_refract)
                return MxBsdfSample();
            float3 Ht = normalize(fresnel.refraction_eta() * wo + wi) * ((fresnel.refraction_eta() > 1.0) ? -1.0 : 1.0);
            const float cos_HO = dot(Ht, wi);
            const float cos_HI = dot(Ht, wo);
            if (cos_HO <= 0.0 || cos_HI >= 0.0)
                return MxBsdfSample();
            const float3 Ft = float3(1.0) - fresnel.eval(cos_HO);
            const float Ftmax = mx_hmax(Ft);
            if (Ht.z <= 0.0 || Ftmax <= 0.0)
                return MxBsdfSample();
            const float D = dist.D(Ht);
            const float G1 = dist.G1(wi);
            const float eta_refract = fresnel.refraction_eta();
            const float denom = cos_HI * eta_refract + cos_HO;
            const float J = (-cos_HI * cos_HO * eta_refract * eta_refract) / (wi.z * denom * denom);
            const float D_refl_D = dist.D_refl_D(wi, Ht);
            const float D_refl = D_refl_D * D;
            const float branch_pdf = both_scatter ? balance_probability(Ft, float3(1.0) - Ft) : 1.0;
            if (branch_pdf <= 0.0)
                return MxBsdfSample();
            const float pdf = D_refl * J * branch_pdf;
            const float3 out_value = Ft * (dist.G2_G1(float3(wo.x, wo.y, -wo.z), wi) * G1 / (D_refl_D * branch_pdf));
            return MxBsdfSample(wo, out_value, pdf, 0.0);
        }
        return MxBsdfSample();
    }

    private MxBsdfSample spec_sample(const float3 wi, const float3 rnd, BSDFFlags sample_lobe_types_hint)
    {
        const bool do_reflect = dorefl() && is_set(sample_lobe_types_hint, BSDFFlags::reflection);
        const bool do_refract = dorefr() && is_set(sample_lobe_types_hint, BSDFFlags::transmission);
        if (!do_reflect && !do_refract)
            return MxBsdfSample();
        if (!dorefr()) {
            return sample_ggx_reflection_lobe<TFresnel, TCompensation>(
                make_ggx_dist(roughness_xy),
                fresnel,
                microfacet_roughness(roughness_xy),
                wi,
                rnd
            );
        }

        MxGGXDist dist = make_ggx_dist(roughness_xy);
        float3 m = dist.sample_for_refl(wi, rnd.x, rnd.y);
        const float cos_MO = dot(wi, m);
        if (cos_MO <= 0.0)
            return MxBsdfSample();
        const float3 F = fresnel.eval(cos_MO);
        const float Fmax = mx_hmax(F);
        const bool both_scatter = do_reflect && do_refract;
        // Fresnel roulette applies only when both physical branches remain in the
        // sampling mask. A single allowed branch receives all samples.
        const float reflect_probability
            = both_scatter ? balance_probability(F, float3(1.0) - F) : (do_reflect ? 1.0 : 0.0);
        const bool choose_reflect = rnd.z < reflect_probability;
        const float3 wo = choose_reflect ? reflect(-wi, m) : mx_refract(wi, m, fresnel.refraction_eta());
        if ((choose_reflect && wo.z <= 0.0) || (!choose_reflect && wo.z >= 0.0))
            return MxBsdfSample();
        return spec_eval(wi, wo, sample_lobe_types_hint);
    }

    private float3 tint(float cos_NI) { return cos_NI > 0.0 ? reflection_tint : transmission_tint; }

    private MxBsdfSample
    eval_bsdf_sample(const float3 wi, const float3 wo, BSDFFlags sample_lobe_types_hint = BSDFFlags::all)
    {
        if (!dorefl() && !dorefr())
            return MxBsdfSample();
        MxBsdfSample s = spec_eval(wi, wo, sample_lobe_types_hint);
        if (dorefr()) {
            s.weight *= TCompensation::refraction_scale(
                dorefl(),
                dorefr(),
                backfacing,
                fresnel.refraction_eta(),
                microfacet_roughness(roughness_xy),
                wi.z
            );
        }
        s.weight *= tint(s.wo.z);
        s.roughness = microfacet_roughness(roughness_xy);
        return s;
    }

    private MxBsdfSample sample_bsdf_sample(const float3 wi, const float3 rnd, BSDFFlags sample_lobe_types_hint)
    {
        if (!dorefl() && !dorefr())
            return MxBsdfSample();
        MxBsdfSample s = spec_sample(wi, rnd, sample_lobe_types_hint);
        if (dorefr()) {
            s.weight *= TCompensation::refraction_scale(
                dorefl(),
                dorefr(),
                backfacing,
                fresnel.refraction_eta(),
                microfacet_roughness(roughness_xy),
                wi.z
            );
        }
        if (mx_hmax(abs(s.wo)) < BSDL_EPSILON)
            return MxBsdfSample();
        s.weight *= tint(s.wo.z);
        s.roughness = microfacet_roughness(roughness_xy);
        return s;
    }

    private BSDFFlags sample_lobe_types(const float3 wi, const float3 wo)
    {
        return wi.z * wo.z > 0.0 ? BSDFFlags::glossy_reflection : BSDFFlags::glossy_transmission;
    }
};

public typealias MxGeneralizedSchlickBSDF
    = MxCompensatedGeneralizedSchlickBSDF<MxSchlickFresnel, MxTurquinLutDielectricCompensation, MxScatterRuntimeMode>;
public typealias MxGeneralizedSchlickTurquinAnalyticCompensationBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickFresnel,
    MxTurquinAnalyticDielectricCompensation,
    MxScatterRuntimeMode>;
public typealias MxGeneralizedSchlickNoCompensationBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickFresnel,
    MxNoCompensationDielectricCompensation,
    MxScatterRuntimeMode>;

public typealias MxGeneralizedSchlickColor82BSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickColor82Fresnel,
    MxTurquinLutDielectricCompensation,
    MxScatterRuntimeMode>;
public typealias MxGeneralizedSchlickColor82TurquinAnalyticCompensationBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickColor82Fresnel,
    MxTurquinAnalyticDielectricCompensation,
    MxScatterRuntimeMode>;
public typealias MxGeneralizedSchlickColor82NoCompensationBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickColor82Fresnel,
    MxNoCompensationDielectricCompensation,
    MxScatterRuntimeMode>;

public typealias MxGeneralizedSchlickAiryBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickAiryFresnel,
    MxTurquinLutDielectricCompensation,
    MxScatterRuntimeMode>;
public typealias MxGeneralizedSchlickAiryTurquinAnalyticCompensationBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickAiryFresnel,
    MxTurquinAnalyticDielectricCompensation,
    MxScatterRuntimeMode>;
public typealias MxGeneralizedSchlickAiryNoCompensationBSDF = MxCompensatedGeneralizedSchlickBSDF<
    MxSchlickAiryFresnel,
    MxNoCompensationDielectricCompensation,
    MxScatterRuntimeMode>;

public MxSchlickFresnel make_schlick_fresnel(float3 color0, float3 color90, float exponent, bool backfacing)
{
    const float refraction_ior = schlick_refraction_ior_from_color0(color0);
    return MxSchlickFresnel(color0, color90, exponent, refraction_ior, backfacing);
}

public MxSchlickColor82Fresnel
make_schlick_color82_fresnel(float3 color0, float3 color82, float3 color90, float exponent, bool backfacing)
{
    const float refraction_ior = schlick_refraction_ior_from_color0(color0);
    return MxSchlickColor82Fresnel(color0, color82, color90, exponent, refraction_ior, backfacing);
}

public MxSchlickAiryFresnel make_schlick_airy_fresnel(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    bool backfacing,
    float thinfilm_thickness,
    float thinfilm_ior
)
{
    const float refraction_ior = schlick_refraction_ior_from_color0(color0);
    return MxSchlickAiryFresnel(
        color0,
        color82,
        color90,
        exponent,
        refraction_ior,
        backfacing,
        thinfilm_thickness,
        thinfilm_ior
    );
}

public MxGeneralizedSchlickBSDF create_mx_generalized_schlick(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickBSDF(
        roughness,
        make_schlick_fresnel(color0, color90, exponent, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickColor82BSDF create_mx_generalized_schlick_color82(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickColor82BSDF(
        roughness,
        make_schlick_color82_fresnel(color0, color82, color90, exponent, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickAiryBSDF create_mx_generalized_schlick_airy(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickAiryBSDF(
        roughness,
        make_schlick_airy_fresnel(color0, color82, color90, exponent, backfacing, thinfilm_thickness, thinfilm_ior),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickTurquinAnalyticCompensationBSDF create_mx_generalized_schlick_comp_turquin_analytic(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickTurquinAnalyticCompensationBSDF(
        roughness,
        make_schlick_fresnel(color0, color90, exponent, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickNoCompensationBSDF create_mx_generalized_schlick_comp_no_compensation(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickNoCompensationBSDF(
        roughness,
        make_schlick_fresnel(color0, color90, exponent, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickColor82TurquinAnalyticCompensationBSDF
create_mx_generalized_schlick_color82_comp_turquin_analytic(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickColor82TurquinAnalyticCompensationBSDF(
        roughness,
        make_schlick_color82_fresnel(color0, color82, color90, exponent, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickColor82NoCompensationBSDF create_mx_generalized_schlick_color82_comp_no_compensation(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickColor82NoCompensationBSDF(
        roughness,
        make_schlick_color82_fresnel(color0, color82, color90, exponent, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickAiryTurquinAnalyticCompensationBSDF create_mx_generalized_schlick_airy_comp_turquin_analytic(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickAiryTurquinAnalyticCompensationBSDF(
        roughness,
        make_schlick_airy_fresnel(color0, color82, color90, exponent, backfacing, thinfilm_thickness, thinfilm_ior),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

public MxGeneralizedSchlickAiryNoCompensationBSDF create_mx_generalized_schlick_airy_comp_no_compensation(
    float3 color0,
    float3 color82,
    float3 color90,
    float exponent,
    float2 roughness,
    bool retroreflective,
    float thinfilm_thickness,
    float thinfilm_ior,
    float3 normal,
    float3 tangent,
    int distribution,
    int scatter_mode,
    bool front_facing = true
)
{
    const bool backfacing = !front_facing;
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, float3(1.0));
    return MxGeneralizedSchlickAiryNoCompensationBSDF(
        roughness,
        make_schlick_airy_fresnel(color0, color82, color90, exponent, backfacing, thinfilm_thickness, thinfilm_ior),
        scatter_tints.reflection,
        scatter_tints.transmission,
        retroreflective,
        backfacing
    );
}

} // namespace mtlx
