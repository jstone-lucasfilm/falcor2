// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

implementing render;

import falcor2.utils;

/** Low-level interface for BSDF functions.

    Conventions:
    - All operations are done in a local coordinate frame.
    - The local frame has normal N=(0,0,1), tangent T=(1,0,0) and bitangent B=(0,1,0).
    - The incident and outgoing direction point away from the shading location.
    - For surface BSDFs, the incident direction (wi) is always in the positive hemisphere.
    - Curve BSDFs, such as hair scattering in a curve frame, may evaluate and sample over the full sphere.
    - The outgoing direction (wo) is sampled.
    - Surface BSDF eval() returns f(wi, wo) * abs(dot(wo, n)). Curve BSDF eval() returns the model
      scattering response and does not apply an extra surface foreshortening term. Curve-specific measure
      terms and Jacobians belong to the BSDF and its pdf
      (see https://pbr-book.org/4ed/Reflection_Models/Scattering_from_Hair).
*/

/// Minimum cos(theta) for the incident and outgoing vectors.
/// Some BSDF functions are not robust for cos(theta) == 0.0,
/// so using a small epsilon for consistency.
public static const float BSDF_MIN_COS_THETA = 1e-6;

/// Uniform sample coordinates and auxiliary random bits for BSDF sampling.
/// These inputs are independent of the shading coordinate frame.
public struct BSDFSampleInput
{
    /// Uniform sample in [0, 1) for selecting a lobe or scattering branch.
    public float u_lobe;
    /// Uniform sample in [0, 1)^2 for sampling a direction within the selected lobe.
    public float2 u_dir;
    /// Uniform random bits for auxiliary sampling; every uint value is valid.
    /// Preserved when routing to a selected child.
    public uint aux_seed;
    /// Lobe types the caller rejects: a path tracer that allows no caustics
    /// excludes the specular lobes after a diffuse bounce, so that light
    /// reaches a diffuse surface through no specular one. A material that honors it
    /// samples only the rest, and one that does not leaves the caller to reject
    /// a sample of an excluded type. ``none``, the default and the zero value,
    /// excludes nothing, so a zero-initialized input samples every lobe. Not a
    /// random dimension: ``make_bsdf_sample_input`` draws none for it.
    public BSDFFlags lobes_excluded = BSDFFlags::none;

    /// Preserve direction coordinates and seed while conditioning a selected mixture interval.
    public BSDFSampleInput with_remapped_lobe(float cdf_begin, float probability)
    {
        BSDFSampleInput result = this;
        result.u_lobe = remap_sample_selector(u_lobe, cdf_begin, probability);
        return result;
    }

    /// Convert the auxiliary seed to a uniform sample in [0, 1).
    public float aux_seed_as_float() { return (aux_seed >> 8) * 0x1p-24; }

    /// Create a local random sequence for auxiliary sampling coordinates.
    public UniformSampleGenerator make_aux_rng() { return UniformSampleGenerator(jenkins_hash(aux_seed ^ 0x415558u)); }
}

/// Consume exactly four scalar dimensions in field order, preserving all seed bits.
/// No lobe type is excluded. The ``= {}`` is what applies that field's default:
/// Slang leaves a struct declared without an initializer undefined.
public BSDFSampleInput make_bsdf_sample_input<S : ISampleGenerator>(inout S sg)
{
    BSDFSampleInput input = {};
    input.u_lobe = next_float(sg);
    input.u_dir = next_float2(sg);
    input.aux_seed = sg.next_uint();
    return input;
}

/// Remap a selector to its selected probability interval for a nested choice.
/// The caller supplies a positive proposal probability and its preceding CDF value.
/// Clamp rounding at either boundary so the child always receives a value in [0, 1).
public float remap_sample_selector(float selector, float cdf_begin, float probability)
{
    return clamp((selector - cdf_begin) * (1.0 / probability), 0.0, 0x1.fffffep-1);
}

/// Select a binary branch and replace selector with its conditional residual.
/// Uses the mx_choose_branch convention: strict comparison, clamped probability,
/// and an unchanged selector for deterministic choices. Returns true for the first branch.
public bool choose_sample_branch(inout float selector, float p_first)
{
    p_first = clamp(p_first, 0.0, 1.0);
    if (p_first <= 0.0)
        return false;
    if (p_first >= 1.0)
        return true;
    bool first = selector < p_first;
    selector = remap_sample_selector(selector, first ? 0.0 : p_first, first ? p_first : 1.0 - p_first);
    return first;
}

public enum BSDFFlags : uint {
    none = 0x00,

    diffuse_reflection = 0x01,
    glossy_reflection = 0x02,
    delta_reflection = 0x04,

    diffuse_transmission = 0x10,
    glossy_transmission = 0x20,
    delta_transmission = 0x40,

    glossy_curve = 0x80,

    /// The sampled direction enters the surface for a path-traced subsurface
    /// walk (render/subsurface_walk.slang): the path continues from where the
    /// walk leaves, not along the sampled direction. Not part of any aggregate
    /// mask, so a tracer that does not handle it never asks for it.
    subsurface = 0x100,

    diffuse = diffuse_reflection | diffuse_transmission,
    glossy = glossy_reflection | glossy_transmission,
    delta = delta_reflection | delta_transmission,
    curve = glossy_curve,

    reflection = diffuse_reflection | glossy_reflection | delta_reflection,
    transmission = diffuse_transmission | glossy_transmission | delta_transmission,

    non_delta = diffuse | glossy | curve,
    non_delta_reflection = diffuse_reflection | glossy_reflection,
    non_delta_transmission = diffuse_transmission | glossy_transmission,

    all = reflection | transmission | curve,
};

/// Material-defined contribution selector. Other values are local to a compatible component layout.
/// A component can represent a group of lobes; it identifies the returned contribution, not the proposal lobe.
public enum class BSDFComponent : uint {
    full_response = 0xffffffff,
};

/// Result of a BSDF sample.
public struct BSDFSample : IDifferentiable
{
    /// Outgoing direction.
    public float3 wo;
    /// Marginal pdf with respect to solid angle for outgoing direction wo (0 for delta events).
    public float pdf;
    /// For continuous events, selected component value divided by its joint component/direction PDF.
    /// Delta events carry integrated weights and retain the zero-PDF sentinel.
    public float3 weight;
    /// Flags describing the sampled scattering event (see BSDFFlags).
    public BSDFFlags flags;
    /// Contribution represented by weight; full_response denotes the entire BSDF response.
    /// Other indices are local to this BSDF's component layout.
    public BSDFComponent component = BSDFComponent::full_response;
    /// For a ``BSDFFlags::subsurface`` sample, the walk's multiple-scattering
    /// albedo and mean free path (render/subsurface_walk.slang); zero otherwise.
    public float3 subsurface_albedo;
    public float3 subsurface_radius;
    public float subsurface_anisotropy;

    /// Return true if the sample contains any of the specified flags.
    public bool has_flag(const BSDFFlags flags) { return is_set(this.flags, flags); }
}

/// Compile-time hints specifying which components eval_with_pdf() must return.
/// Implementations may compute components that were not requested, but callers must not rely on them.
public enum BSDFEvalHints : uint {
    none = 0x0,
    eval = 0x1,
    pdf = 0x2,
    both = eval | pdf,
}

/// Result of evaluating a BSDF and its directional sampling density together.
public struct BSDFEval : IDifferentiable
{
    /// BSDF value using the same convention as IBSDF.eval().
    public float3 value;
    /// Directional pdf using the same convention as IBSDF.eval_pdf().
    public float pdf;

    [Differentiable]
    public __init()
    {
        value = float3(0.0);
        pdf = 0.0;
    }

    [Differentiable]
    public __init(float3 value, float pdf)
    {
        this.value = value;
        this.pdf = pdf;
    }
}

/// Albedo is split into four components. They have to sum up to 1.0.
public struct AlbedoContributions
{
    /// Energy reflected into upper hemisphere.
    public float3 reflection;
    /// Energy absorbed in upper hemisphere.
    public float3 absorption_r;
    /// Energy transmitted into lower hemisphere.
    public float3 transmission;
    /// Energy absorbed in lower hemisphere.
    public float3 absorption_t;

    public __init(float3 reflection, float3 absorption_r, float3 transmission, float3 absorption_t)
    {
        this.reflection = reflection;
        this.absorption_r = absorption_r;
        this.transmission = transmission;
        this.absorption_t = absorption_t;
    }
};

AlbedoContributions operator +(const AlbedoContributions a, const AlbedoContributions b)
{
    return AlbedoContributions(
        a.reflection + b.reflection,
        a.absorption_r + b.absorption_r,
        a.transmission + b.transmission,
        a.absorption_t + b.absorption_t
    );
}

AlbedoContributions operator +=(inout AlbedoContributions a, const AlbedoContributions b)
{
    a.reflection += b.reflection;
    a.absorption_r += b.absorption_r;
    a.transmission += b.transmission;
    a.absorption_t += b.absorption_t;

    return a;
}

AlbedoContributions operator*(const AlbedoContributions a, const AlbedoContributions b)
{
    return AlbedoContributions(
        a.reflection * b.reflection,
        a.absorption_r * b.absorption_r,
        a.transmission * b.transmission,
        a.absorption_t * b.absorption_t
    );
}

AlbedoContributions operator*(const float f, const AlbedoContributions b)
{
    return AlbedoContributions(f * b.reflection, f * b.absorption_r, f * b.transmission, f * b.absorption_t);
}

/// Leaf closure kinds for the property stream's kind row. Small integers exact
/// in half precision; 0 stays "unreported" so aggregates, forwarding wrappers
/// and non-MaterialX materials report nothing rather than something false.
/// Reported for property extraction, and read in transport only to restrict a
/// mixture to the lobe types a caller accepts (``bsdf_kind_lobe_types``).
public static const float k_bsdf_kind_none = 0.f;
public static const float k_bsdf_kind_conductor = 1.f;
public static const float k_bsdf_kind_dielectric = 2.f;
public static const float k_bsdf_kind_oren_nayar_diffuse = 3.f;
public static const float k_bsdf_kind_burley_diffuse = 4.f;
public static const float k_bsdf_kind_sheen = 5.f;
public static const float k_bsdf_kind_generalized_schlick = 6.f;
public static const float k_bsdf_kind_translucent = 7.f;
public static const float k_bsdf_kind_subsurface = 8.f;
public static const float k_bsdf_kind_hair = 9.f;
/// A sheen in its zeltner mode, whose roughness is the LTC parameter rather than
/// the Conty-Kulla width ``k_bsdf_kind_sheen`` reports.
public static const float k_bsdf_kind_sheen_zeltner = 10.f;

/// The lobe types a leaf of ``kind`` scatters into, as a caustics policy
/// classes them: the diffuse, translucent and subsurface leaves are diffuse,
/// and the dielectric, conductor, Schlick, sheen and hair leaves specular
/// (glossy or delta here, and the hair's curve lobe). An unreported kind
/// scatters into every type, so it is never excluded.
public BSDFFlags bsdf_kind_lobe_types(const float kind)
{
    if (kind == k_bsdf_kind_oren_nayar_diffuse || kind == k_bsdf_kind_burley_diffuse)
        return BSDFFlags::diffuse_reflection;
    if (kind == k_bsdf_kind_translucent)
        return BSDFFlags::diffuse_transmission;
    if (kind == k_bsdf_kind_subsurface)
        return BSDFFlags(uint(BSDFFlags::diffuse_reflection) | uint(BSDFFlags::subsurface));
    if (kind == k_bsdf_kind_none)
        return BSDFFlags::all;
    return BSDFFlags(uint(BSDFFlags::glossy) | uint(BSDFFlags::delta) | uint(BSDFFlags::curve));
}

/// Whether a BSDF of these lobe types scatters into any type ``excluded`` leaves.
public bool lobes_remain(const BSDFFlags lobe_types, const BSDFFlags excluded)
{
    return (uint(lobe_types) & ~uint(excluded)) != 0;
}

public struct RoughnessInformation
{
    /// The (mostly meaningless) non-universal roughness of the BSDF.
    public float2 roughness;
    public float3 scratch;
    /// Extinction coefficient k, for conductors; for a subsurface leaf
    /// (``k_bsdf_kind_subsurface``), its mean free path per channel in scene
    /// units; zero otherwise. Reported for property extraction only; nothing in
    /// transport reads it. The subsurface radius shares this row rather than
    /// taking its own because ``ExtraBsdfPropertiesReadback`` sits just under
    /// D3D12's 2048-byte structured-buffer element limit, and ``kind`` tells the
    /// two apart.
    public float3 extinction;
    /// Refractive index n of the same complex IOR, zero for non-conductors.
    /// Reported beside k for the same reason and read by nothing in transport:
    /// (F0, k) alone determines n only up to a two-root quadratic whose branch
    /// has to be chosen by a physical argument, and reporting n retires that
    /// ambiguity outright. For a subsurface leaf, its anisotropy in every
    /// channel, for the same reason the radius shares the extinction row.
    public float3 ior;
    /// Which leaf closure reported these quantities (a ``k_bsdf_kind_*``
    /// value), so a consumer no longer infers the kind from a discriminator
    /// constant in the roughness itself. Set by each leaf's own
    /// ``eval_roughness``; every constructor defaults it to "none" so
    /// aggregates and wrappers cannot claim a kind by accident.
    public float kind;

    public __init()
    {
        roughness = float2(0.f);
        scratch = float3(0.f);
        extinction = float3(0.f);
        ior = float3(0.f);
        kind = k_bsdf_kind_none;
    }

    public __init(float2 roughness, float3 scratch)
    {
        this.roughness = roughness;
        this.scratch = scratch;
        this.extinction = float3(0.f);
        this.ior = float3(0.f);
        this.kind = k_bsdf_kind_none;
    }

    public __init(float2 roughness, float3 scratch, float3 extinction)
    {
        this.roughness = roughness;
        this.scratch = scratch;
        this.extinction = extinction;
        this.ior = float3(0.f);
        this.kind = k_bsdf_kind_none;
    }

    public __init(float2 roughness, float3 scratch, float3 extinction, float3 ior)
    {
        this.roughness = roughness;
        this.scratch = scratch;
        this.extinction = extinction;
        this.ior = ior;
        this.kind = k_bsdf_kind_none;
    }
}

public struct BSDFContext
{
    /// Index of refraction from incidence medium.
    public float ior_i;
    /// Index of refraction from transmission medium.
    public float ior_t;
    /// Soft sampling-efficiency hint from a higher-level material.
    ///
    /// The caller expects sampled lobes outside this mask to be discarded by
    /// surrounding material logic, so a BSDF may avoid sampling them and report
    /// the matching hinted sampling PDF. Ignoring this hint is still correct
    /// BSDF behavior; it only spends samples on events the caller will later
    /// reject.
    public BSDFFlags sample_lobe_types_hint;

    public __init()
    {
        ior_i = 1.0;
        ior_t = 1.0;
        sample_lobe_types_hint = BSDFFlags::all;
    }

    public __init(float ior_i, float ior_t)
    {
        this.ior_i = ior_i;
        this.ior_t = ior_t;
        sample_lobe_types_hint = BSDFFlags::all;
    }

    public __init(float ior_i, float ior_t, BSDFFlags sample_lobe_types_hint)
    {
        this.ior_i = ior_i;
        this.ior_t = ior_t;
        this.sample_lobe_types_hint = sample_lobe_types_hint;
    }
};

public interface IBSDF
{
    /// Evaluates the selected contribution. Surface BSDF values include outgoing foreshortening;
    /// curve BSDFs return their scattering response without an extra surface cosine.
    /// @param wi Incident direction.
    /// @param wo Outgoing direction.
    /// @param bc BSDF context.
    /// @param component Contribution to evaluate, or full_response for the entire response.
    /// @return For surface BSDFs, returns f(wi, wo) * abs(dot(wo, n)). Curve BSDFs return their scattering
    /// response without an extra surface foreshortening factor.
    public float3 eval(
        const float3 wi,
        const float3 wo,
        const BSDFContext bc,
        const BSDFComponent component = BSDFComponent::full_response
    )
    {
        return eval_with_pdf(wi, wo, bc, component).value;
    }

    /// Specific components return their physical contribution and joint component/direction density.
    /// Full response returns the entire response and marginal directional density. Full-response-only BSDFs
    /// ignore the selector. Component-aware BSDFs return zero for unknown indices and keep inactive indices stable.
    /// @param wi Incident direction.
    /// @param wo Outgoing direction.
    /// @param bc BSDF context.
    /// @param component Contribution to evaluate, or full_response for the entire response and marginal PDF.
    /// @return The selected BSDF value and solid-angle density returned by eval() and eval_pdf(), respectively.
    public BSDFEval eval_with_pdf(
        const float3 wi,
        const float3 wo,
        const BSDFContext bc,
        const BSDFComponent component = BSDFComponent::full_response
    );

    /// Samples the BSDF using caller-owned coordinates.
    /// @param wi Incident direction.
    /// @param[out] sample BSDF sample. Only valid if the function returns true.
    /// @param input Uniform sample coordinates and auxiliary random bits; see BSDFSampleInput.
    /// @param bc BSDF context.
    /// @return Returns true if successful.
    public bool sample(const float3 wi, const BSDFSampleInput input, const BSDFContext bc, out BSDFSample sample);

    /// Returns the selected joint density, or the marginal density for full response (zero for delta events).
    /// @param wi Incident direction.
    /// @param wo Outgoing direction.
    /// @param bc BSDF context.
    /// @param component Contribution whose joint density is requested, or full_response for the marginal density.
    /// @return Solid-angle density including component selection probability, or zero for delta events.
    public float eval_pdf(
        const float3 wi,
        const float3 wo,
        const BSDFContext bc,
        const BSDFComponent component = BSDFComponent::full_response
    )
    {
        return eval_with_pdf(wi, wo, bc, component).pdf;
    }

    /// Evaluate albedos (hemispherical reflectance) of the BSDF. Reflection + transmission hemisphere should be <= 1.0.
    /// Curve BSDFs may report an approximate full-sphere scattering albedo.
    /// @param wi Incident direction.
    /// @return Returns the albedo contributions.
    public AlbedoContributions eval_albedo(const float3 wi);

    /// Information about roughness of the BSDF in (various) forms.
    /// @param wi Incident direction.
    /// @return Returns the roughness.
    public RoughnessInformation eval_roughness(const float3 wi);

    /// Unattenuated reflectance at normal incidence primarily used to get a common-form IOR.
    public property float3 ior_as_reflectance { get; }
};
