// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//
// MaterialX dielectric BSDF ported from OSL/BSDL MTX.
// BSDL: external/dbg_OSL/src/libbsdl/include/BSDL/MTX/bsdf_dielectric_impl.h
// BSDL: external/dbg_OSL/src/libbsdl/include/BSDL/MTX/bsdf_dielectric_decl.h
//
// Implements the BSDLConfig::use_bvn_refraction=true path (config.h:94 default).
// "BVN" = Bounded VNDF (Eto-Tokuyoshi, "Bounded VNDF Sampling for Smith-GGX
// Reflections"), used in DielectricBSDF::eval / sample.

implementing mtlx;

namespace mtlx {

public struct MxCompensatedDielectricBSDF<
    TFresnel : IMxRefractiveFresnelPolicy,
    TCompensation : IMxRefractiveCompensationPolicy,
    TScatter : IMxScatterModePolicy> : ILayerableBSDF
{
    public float2 roughness_xy;
    public TFresnel fresnel;
    public float3 reflection_tint;
    public float3 transmission_tint;
    public float3 absorption;
    public bool retroreflective;
    public bool backfacing;

    public __init() { }

    public __init(
        float2 roughness_xy,
        TFresnel fresnel,
        float3 reflection_tint,
        float3 transmission_tint,
        float3 absorption,
        bool retroreflective,
        bool backfacing
    )
    {
        this.roughness_xy = roughness_xy;
        this.fresnel = fresnel;
        this.reflection_tint = reflection_tint;
        this.transmission_tint = transmission_tint;
        this.absorption = absorption;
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


    [ForceInline]
    public AlbedoContributions eval_albedo(const float3 wi)
    {
        if (!dorefl() && !dorefr())
            return AlbedoContributions(float3(0.0), float3(1.0), float3(0.0), float3(0.0));

        const float E_ms = layer_energy(wi);
        float3 reflection;
        float3 transmission;
        if (!dorefr()) {
            // The reflection row stays the interface's own Fresnel, which the
            // property stream reports and the F0 inversion depends on being
            // roughness invariant. The transmission row is the pass-through a
            // base beneath this lobe receives (flat_layering's base scale),
            // and that is the layer equation's 1 - E_top of the lobe as it
            // evaluates -- roughness and, on a backfacing hit, the smeared
            // total internal reflection included. See layer_opacity.
            reflection = reflection_tint * (1.0 - E_ms);
            transmission = (float3(1.0) - reflection_albedo_estimate(wi)) * wi_absorption(wi);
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
        // The dielectric's own index, in ior.x: the albedo row carries only its
        // F0, which identifies the index for a lone interface but not for a
        // transmission lobe whose material sets reflection and refraction apart.
        // A layer that reflects through a Schlick lobe and refracts through this
        // dielectric has one index from its F0 (0.1 implies 1.86) and another
        // from this leaf's ior (say 1.52); a consumer reading the F0 writes the
        // former. Recovered from the oriented eta, so either face reports the
        // same base index; zero when index matched.
        const float index = fresnel.index_matched() ? 0.0 : dielectric_base_ior(fresnel.refraction_eta());
        RoughnessInformation result = RoughnessInformation(roughness_xy, float3(0.0), float3(0.0), float3(index, 0.0, 0.0));
        result.kind = k_bsdf_kind_dielectric;
        return result;
    }

    [ForceInline]
    public float3 directional_albedo(const float3 wi)
    {
        return !dorefr() ? reflection_tint * (1.0 - layer_energy(wi)) : float3(1.0);
    }

    // What a reflection-only top hands its base is the layer equation's
    // 1 - E_top, with E_top the directional albedo of the lobe *as it
    // evaluates*: estimated below from the lobe's own GGX distribution, Fresnel
    // policy, and compensation scale. Deliberately not layer_energy's
    // smooth-interface Fresnel, which is roughness-blind: it over-attenuated a
    // rough top's base at grazing on the front face, and on backfacing hits it
    // applied a hard total-internal-reflection cutoff at the critical angle
    // where the same rough lobe still transmits a substantial, smeared share
    // -- a closed shell of rough glass rendering 35% dark against a thin
    // panel's 2%. layer_energy itself is untouched: the property stream reports
    // through it, and the F0 inversion depends on that report staying
    // roughness invariant. Only what the base receives changes here.
    //
    // The specification's vertical-layering transmittance of an interface BSDF
    // is 1 - E_o over its *reflection* lobes alone, so that light transmitted
    // rather than reflected by a transmissive scatter mode continues to the
    // layers beneath. A transmissive top therefore still passes 1 - E_R: a
    // T-only lobe has no reflection lobe and passes everything, and an RT lobe
    // passes what its reflection half does not reflect. Returning full opacity
    // for any dorefr() top dropped the whole base of every layer(T, base) --
    // the construction every LamaDielectric coat carries beneath its reflection
    // lobe, so a Lama-coated conductor rendered as a clear glass. The interior
    // absorption applies only to the reflection-only coat case, as before.
    public float3 layer_opacity(const float3 wi)
    {
        if (!dorefl())
            return float3(0.0);
        const float3 layer_transmission = (float3(1.0) - reflection_albedo_estimate(wi)) * wi_absorption(wi);
        return saturate(float3(1.0) - layer_transmission);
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

    // The reflection lobe's directional albedo over a fixed Hammersley set of
    // its own bounded-VNDF samples: each sample weight is f * cos / pdf by
    // construction (eval returns weight * pdf), so their mean is the albedo,
    // including the compensation scale the lobe applies. The Fresnel policy
    // carries the side's eta, so total internal reflection on a backfacing hit
    // arrives per microfacet and is smeared by the roughness exactly as the
    // lobe smears it. Deterministic, so bakes and renders reproduce bit for bit.
    private float3 reflection_albedo_estimate(const float3 wi)
    {
        if (fresnel.index_matched())
            return float3(0.0);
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

    public property float3 ior_as_reflectance
    {
        get {
            return float3(0.0);
        }
    }

    // Implementation

    [ForceInline]
    private bool dorefl()
    {
        return TScatter::dorefl(reflection_tint);
    }

    [ForceInline]
    private bool dorefr() { return TScatter::dorefr(transmission_tint); }

    [ForceInline]
    private float layer_energy(float3 wi)
    {
        // An index-matched interface does not exist optically, so the limits
        // are exact: everything transmits, nothing is lost. This cannot come
        // out of the policies below, because the eta they receive is already
        // clamped to 1.001 (see index_matched in fresnel.slang) -- both the
        // analytic Fresnel and the BSDL tables then charge the base for a
        // grazing sliver the authored material does not have. Reflection-only
        // layer_energy is the transmitted share; with refraction present it is
        // the multiple-scattering loss.
        if (fresnel.index_matched())
            return dorefr() ? 0.0 : 1.0;
        return TCompensation::layer_energy(
            dorefl(),
            dorefr(),
            backfacing,
            fresnel.refraction_eta(),
            microfacet_roughness(roughness_xy),
            wi.z
        );
    }

    // BSDL: bsdf_dielectric_impl.h:110-177 DielectricBSDF::eval (BVN branch)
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
            const float3 F = fresnel.eval(dot(normalize(wo + wi), wi));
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
            // The full visible-normal density, D_vis = G1 * D * cos_MO / cos_NO: spec_sample
            // draws a refractive interface's microfacet normal from the whole cap.
            const float D_refl_D = G1;
            const float D_refl = D_refl_D * D;
            // BSDL's MTX dielectric is a combined R/T helper. Advanced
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
            const float D_refl_D = G1;
            const float D_refl = D_refl_D * D;
            const float branch_pdf = both_scatter ? balance_probability(Ft, float3(1.0) - Ft) : 1.0;
            const float pdf = D_refl * J * branch_pdf;
            const float3 out_value = Ft * (dist.G2_G1(float3(wo.x, wo.y, -wo.z), wi) * G1 / (D_refl_D * branch_pdf));
            return MxBsdfSample(wo, out_value, pdf, 0.0);
        }
        return MxBsdfSample();
    }

    // BSDL: bsdf_dielectric_impl.h:179-206 DielectricBSDF::sample (BVN branch)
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
        // The full cap of visible normals, not the cap bounded for reflection
        // (sample_for_refl): the normals that bound leaves out reflect below the
        // horizon, and refract. Sampling within it left those refractions to
        // light sampling alone, with a density that integrated above one.
        float3 m = dist.sample(wi, rnd.x, rnd.y);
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

    // tint(s.wo.z) is safe when s.wo == (0,0,0) (sample failure) because the
    // companion s.pdf == 0 zeros the weight regardless of which branch is picked.
    private float3 tint(float cos_NI) { return cos_NI > 0.0 ? reflection_tint : transmission_tint; }

    // BSDL: bsdf_dielectric_impl.h:285-299 DielectricLobe::eval_impl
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

    // BSDL: bsdf_dielectric_impl.h:301-319 DielectricLobe::sample_impl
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

    [ForceInline]
    private float3 wi_absorption(const float3 wi)
    {
        if (mx_hmax(absorption) <= 0.0 || !dorefl() || dorefr())
            return float3(1.0);
        const float sin2_NO = 1.0 - wi.z * wi.z;
        const float inveta2 = (1.0 / fresnel.refraction_eta()) * (1.0 / fresnel.refraction_eta());
        const float cos_p = sqrt(1.0 - min(1.0, inveta2 * sin2_NO));
        const float dist = 1.0 / max(cos_p, float.MIN);
        return exp(-absorption * dist);
    }
};

public typealias MxDielectricBSDF
    = MxCompensatedDielectricBSDF<MxDielectricFresnel, MxTurquinLutDielectricCompensation, MxScatterRuntimeMode>;
public typealias MxDielectricTurquinAnalyticCompensationBSDF
    = MxCompensatedDielectricBSDF<MxDielectricFresnel, MxTurquinAnalyticDielectricCompensation, MxScatterRuntimeMode>;
public typealias MxDielectricNoCompensationBSDF
    = MxCompensatedDielectricBSDF<MxDielectricFresnel, MxNoCompensationDielectricCompensation, MxScatterRuntimeMode>;

public typealias MxDielectricAiryBSDF
    = MxCompensatedDielectricBSDF<MxDielectricAiryFresnel, MxTurquinLutDielectricCompensation, MxScatterRuntimeMode>;
public typealias MxDielectricAiryTurquinAnalyticCompensationBSDF = MxCompensatedDielectricBSDF<
    MxDielectricAiryFresnel,
    MxTurquinAnalyticDielectricCompensation,
    MxScatterRuntimeMode>;
public typealias MxDielectricAiryNoCompensationBSDF = MxCompensatedDielectricBSDF<
    MxDielectricAiryFresnel,
    MxNoCompensationDielectricCompensation,
    MxScatterRuntimeMode>;

public MxDielectricBSDF create_mx_dielectric(
    float3 tint,
    float ior,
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
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, tint);
    const bool backfacing = !front_facing;
    return MxDielectricBSDF(
        roughness,
        MxDielectricFresnel(ior, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        float3(0.0),
        retroreflective,
        backfacing
    );
}

public MxDielectricAiryBSDF create_mx_dielectric_airy(
    float3 tint,
    float ior,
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
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, tint);
    const bool backfacing = !front_facing;
    return MxDielectricAiryBSDF(
        roughness,
        MxDielectricAiryFresnel(ior, backfacing, thinfilm_thickness, thinfilm_ior),
        scatter_tints.reflection,
        scatter_tints.transmission,
        float3(0.0),
        retroreflective,
        backfacing
    );
}

public MxDielectricTurquinAnalyticCompensationBSDF create_mx_dielectric_comp_turquin_analytic(
    float3 tint,
    float ior,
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
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, tint);
    const bool backfacing = !front_facing;
    return MxDielectricTurquinAnalyticCompensationBSDF(
        roughness,
        MxDielectricFresnel(ior, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        float3(0.0),
        retroreflective,
        backfacing
    );
}

public MxDielectricNoCompensationBSDF create_mx_dielectric_comp_no_compensation(
    float3 tint,
    float ior,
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
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, tint);
    const bool backfacing = !front_facing;
    return MxDielectricNoCompensationBSDF(
        roughness,
        MxDielectricFresnel(ior, backfacing),
        scatter_tints.reflection,
        scatter_tints.transmission,
        float3(0.0),
        retroreflective,
        backfacing
    );
}

public MxDielectricAiryTurquinAnalyticCompensationBSDF create_mx_dielectric_airy_comp_turquin_analytic(
    float3 tint,
    float ior,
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
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, tint);
    const bool backfacing = !front_facing;
    return MxDielectricAiryTurquinAnalyticCompensationBSDF(
        roughness,
        MxDielectricAiryFresnel(ior, backfacing, thinfilm_thickness, thinfilm_ior),
        scatter_tints.reflection,
        scatter_tints.transmission,
        float3(0.0),
        retroreflective,
        backfacing
    );
}

public MxDielectricAiryNoCompensationBSDF create_mx_dielectric_airy_comp_no_compensation(
    float3 tint,
    float ior,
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
    MxScatterTints scatter_tints = split_scatter_tints(scatter_mode, tint);
    const bool backfacing = !front_facing;
    return MxDielectricAiryNoCompensationBSDF(
        roughness,
        MxDielectricAiryFresnel(ior, backfacing, thinfilm_thickness, thinfilm_ior),
        scatter_tints.reflection,
        scatter_tints.transmission,
        float3(0.0),
        retroreflective,
        backfacing
    );
}

} // namespace mtlx
