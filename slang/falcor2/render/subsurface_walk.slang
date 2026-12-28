// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

implementing render;

/// Path-traced subsurface scattering: a random walk inside a closed mesh.
///
/// A subsurface lobe (``BSDFFlags::subsurface``) samples a direction into the
/// surface and hands the path to this walk, which scatters it through a
/// homogeneous medium derived from the lobe's colour and radius until it leaves
/// the mesh, and returns the exit point to continue the path from. The model
/// follows the production path-traced subsurface of [Chiang2016]:
///
/// * The authored colour is the multiple-scattering albedo a semi-infinite slab
///   reflects; it is inverted to the single-scatter albedo of the medium with
///   Chiang's fit, ``alpha = 1 - exp(-5.09406 a + 2.61188 a^2 - 4.31805 a^3)``,
///   which is fitted for isotropic scattering. Under a non-zero anisotropy it is
///   scaled by the anisotropy's effect in the fit of [Wrenninge2017], so that the
///   slab still reflects the authored colour (``subsurface_single_scatter_albedo``).
/// * The radius is the mean free path per channel: extinction is its inverse,
///   and scattering is ``alpha * extinction``. The RGB walk samples distances
///   from one channel at a time (a hero channel, picked in proportion to the
///   path weight), and weights by the mixture.
/// * Directions scatter isotropically, or by Henyey-Greenstein for a non-zero
///   anisotropy.
/// * A path leaves the mesh wherever it next meets the surface, through a
///   diffuse exit lobe, except that the entry segment alone may be turned back
///   by total internal reflection at the interface's relative index.
/// * On request, a walk passes the surfaces that lie inside the one it entered, and
///   leaves at the outermost. Parts that overlap then scatter as one body.
///
/// [Chiang2016] Chiang, M. J.-Y., Kutz, P., and Burley, B. "Practical and
/// controllable subsurface scattering for production path tracing." ACM
/// SIGGRAPH 2016 Talks.
///
/// [Wrenninge2017] Wrenninge, M., Villemin, R., and Hery, C. "Path traced
/// subsurface scattering using anisotropic phase functions and non-exponential
/// free flights." Pixar Technical Memo 17-07, 2017, section 6.

/// Whether subsurface lobes walk (``MxSubsurfaceBSDF``). A path tracer that handles
/// ``BSDFFlags::subsurface`` samples exports it true; everything else (the
/// reference path tracer, property and BSDF-data kernels) keeps the default and
/// sees the lobe as the diffuse reflection of its colour, as before the walk.
///
/// A walking lobe evaluates to zero and its sample weight is the walk's to
/// complete, so its samples do not reconstruct through material evaluation: a
/// renderer that requires ``MaterialSampleWeightPolicy::eval_consistent`` must
/// leave this off.
public extern static const bool ENABLE_SUBSURFACE_WALK = false;

/// Parameters of one subsurface lobe, carried from the sampled lobe to the walk.
public struct SubsurfaceParameters
{
    /// Multiple-scattering albedo the medium reflects on a semi-infinite slab.
    public float3 albedo = {};
    /// Mean free path per channel, in scene units.
    public float3 radius = {};
    /// Henyey-Greenstein anisotropy of the phase function.
    public float anisotropy = 0.0;
    /// Relative index of the interface for the entry segment's total internal
    /// reflection test; 1 disables it.
    public float ior = 1.0;
}

/// Chiang's inversion of a multiple-scattering albedo to a single-scatter albedo,
/// for isotropic scattering.
public float3 subsurface_single_scatter_albedo(const float3 albedo)
{
    const float3 a = saturate(albedo);
    const float3 a2 = a * a;
    return 1.0 - exp(-5.09406 * a + 2.61188 * a2 - 4.31805 * a2 * a);
}

/// The single-scatter albedo of Wrenninge's anisotropy-aware fit, for a
/// Henyey-Greenstein medium of anisotropy ``g`` in [0, 1] (section 6 of
/// [Wrenninge2017]).
public float3 subsurface_wrenninge_albedo(const float3 albedo, const float g)
{
    const float g2 = g * g;
    const float g3 = g2 * g;
    const float g4 = g3 * g;
    const float g5 = g4 * g;
    const float g6 = g5 * g;
    const float g7 = g6 * g;
    const float aa = 1.8260523782 - 1.28451056436 * g - 1.79904629312 * g2 + 9.19393289202 * g3
        - 22.8215585862 * g4 + 32.0234874259 * g5 - 23.6264803333 * g6 + 7.21067002658 * g7;
    const float bb = 4.98511194385
        + 0.127355959438
            * exp(31.1491581433 * g - 201.847017512 * g2 + 841.576016723 * g3 - 2018.09288505 * g4
                  + 2731.71560286 * g5 - 1935.41424244 * g6 + 559.009054474 * g7);
    const float cc = 1.09686102424 - 0.394704063468 * g + 1.05258115941 * g2 - 8.83963712726 * g3
        + 28.8643230661 * g4 - 46.8802913581 * g5 + 38.5402837518 * g6 - 12.7181042538 * g7;
    const float dd = 0.496310210422 + 0.360146581622 * g - 2.15139309747 * g2 + 17.8896899217 * g3
        - 55.2984010333 * g4 + 82.065982243 * g5 - 58.5106008578 * g6 + 15.8478295021 * g7;
    const float ee = 4.23190299701
        + 0.00310603949088
            * exp(76.7316253952 * g - 594.356773233 * g2 + 2448.8834203 * g3 - 5576.68528998 * g4
                  + 7116.60171912 * g5 - 4763.54467887 * g6 + 1303.5318055 * g7);
    const float ff = 2.40602999408 - 2.51814844609 * g + 9.18494908356 * g2 - 79.2191708682 * g3
        + 259.082868209 * g4 - 403.613804597 * g5 + 302.85712436 * g6 - 87.4370473567 * g7;
    const float3 a = saturate(albedo);
    const float3 blend = pow(a, 0.25);
    return (1.0 - blend) * aa * pow(atan(bb * a), cc) + blend * dd * pow(atan(ee * a), ff);
}

/// The single-scatter albedo for a medium of Henyey-Greenstein anisotropy
/// ``anisotropy``. Chiang's fit is for isotropic scattering, under which a
/// forward-scattering medium reflects well below the authored albedo (at 0.8 a
/// quarter to a half of it); Wrenninge's fit holds for any anisotropy in [0, 1].
/// Chiang's fit is scaled by the ratio of Wrenninge's at the anisotropy to
/// Wrenninge's isotropic value, so that an isotropic medium keeps Chiang's fit
/// exactly. A negative anisotropy, outside both fits, keeps Chiang's fit.
public float3 subsurface_single_scatter_albedo(const float3 albedo, const float anisotropy)
{
    const float3 chiang = subsurface_single_scatter_albedo(albedo);
    if (!(anisotropy > 0.0))
        return chiang;
    const float g = min(anisotropy, 1.0);
    const float3 isotropic = subsurface_wrenninge_albedo(albedo, 0.0);
    const float3 anisotropic = subsurface_wrenninge_albedo(albedo, g);
    return saturate(select(isotropic > 0.0, chiang * anisotropic / max(isotropic, 1e-30), chiang));
}

/// The homogeneous medium a subsurface lobe's parameters describe.
public HomogeneousMediumProperties subsurface_medium(const SubsurfaceParameters params)
{
    // A zero radius is no scattering at all: an extinction too large to travel.
    const float3 sigma_t = select(params.radius > 0.0, 1.0 / max(params.radius, 1e-30), float3(1e30));
    const float3 sigma_s = subsurface_single_scatter_albedo(params.albedo, params.anisotropy) * sigma_t;
    HomogeneousMediumProperties medium = {};
    medium.sigma_s = sigma_s;
    medium.sigma_a = sigma_t - sigma_s;
    medium.anisotropy = params.anisotropy;
    return medium;
}

/// Where a walk left the medium, and the weight it carries out.
public struct SubsurfaceExit
{
    /// The surface the walk left through, packed (``PackedHitInfo.unpack()``).
    public PackedHitInfo hit = {};
    /// Throughput multiplier of the walk, colour included.
    public float3 weight = {};
    /// Direction of the walk's last segment, which left the medium through ``hit``.
    public float3 exit_dir_ws = {};
    /// True if the walk reached a surface; false if it was absorbed or terminated.
    public bool valid = false;
}

/// The most steps a walk takes, and the weight below which it plays Russian roulette.
public static const uint SUBSURFACE_MAX_STEPS = 256;
public static const float SUBSURFACE_ROULETTE_THRESHOLD = 0.2;

/// The most surfaces one segment of a walk passes on its way to the outermost.
public static const uint SUBSURFACE_MAX_CROSSINGS = 64;

/// Run a subsurface walk.
///
/// The walk is a renderer-level routine of unbounded length, so unlike BSDF and
/// phase-function sampling it draws its own coordinates from the generator.
///
/// @param intersector Scene intersector for the walk's segments.
/// @param position_ws Entry point on the surface.
/// @param normal_ws Outward geometric normal at the entry point.
/// @param dir_ws Sampled direction into the surface (``dot(dir_ws, normal_ws) < 0``).
/// @param params The lobe's parameters.
/// @param sg Sample generator.
/// @param ray_offset The entry hit's ``SurfaceInteraction.ray_offset``. Where it is given, the
///     walk leaves a surface by the least step that clears it; zero takes the standard step,
///     which passes over a gap or a part thinner than itself.
/// @param to_outermost Whether the walk leaves only at the outermost surface. It counts the
///     surfaces it is inside of by the way each one faces, so their normals must point
///     outward. Otherwise it leaves at the first surface it meets.
public SubsurfaceExit trace_subsurface_walk<I : ISceneIntersector, S : ISampleGenerator>(
    I intersector,
    const float3 position_ws,
    const float3 normal_ws,
    float3 dir_ws,
    const SubsurfaceParameters params,
    inout S sg,
    const Conditional<float, ENABLE_PRECISE_RAY_OFFSETS> ray_offset
    = Conditional<float, ENABLE_PRECISE_RAY_OFFSETS>(0.0),
    const bool to_outermost = false
)
{
    SubsurfaceExit result = {};
    const HomogeneousMediumProperties medium = subsurface_medium(params);
    const HomogeneousVolumeSampler sampler = HomogeneousVolumeSampler(medium);
    const HenyeyGreensteinPhaseFunction phase = HenyeyGreensteinPhaseFunction(params.anisotropy);

    // The walk's own throughput, separate from the path's: the colour is the
    // walk's to produce, so it starts white.
    float3 throughput = float3(1.0);
    // The walk's position, and the origin its rays are traced from. They differ
    // only while the walk sits on a surface (the entry, or a total internal
    // reflection), where the traced ray is offset off the surface to avoid
    // hitting it again. Distances are measured from the position, so the offset
    // counts as distance already travelled: at a radius of a few times the
    // offset, an offset taken as a fresh start would begin the walk measurably
    // deep.
    float3 position = position_ws;
    float3 trace_origin = offset_surface_ray_origin(position_ws, -normal_ws, ray_offset);
    bool first_segment = true;
    // The surfaces the walk is inside of, the one it entered included.
    int inside = 1;

    for (uint step = 0; step < SUBSURFACE_MAX_STEPS; ++step) {
        float distance;
        if (!sampler.sample_distance(throughput, make_volume_distance_sample_input(sg), distance))
            return result;

        IHitInfo hit;
        SurfaceInteraction si;
        float hit_distance;
        for (uint crossing = 0;; ++crossing) {
            hit = intersector.intersect(Ray(trace_origin, dir_ws, 0.0, float.MAX));
            if (!hit.valid || crossing > SUBSURFACE_MAX_CROSSINGS) {
                // The mesh is not closed along this direction: the walk is lost.
                return result;
            }
            si = g_scene.make_surface_interaction(hit, -dir_ws);
            hit_distance = length(si.position_ws - position);
            if (!to_outermost || distance < hit_distance)
                break;
            // The segment reaches this surface, and goes on through it unless it is the outermost.
            const bool leaves = dot(si.normal_ws, dir_ws) > 0.0;
            inside += leaves ? -1 : 1;
            if (inside <= 0)
                break;
            const float3 onward = leaves ? si.normal_ws : -si.normal_ws;
            trace_origin = offset_surface_ray_origin(si.position_ws, onward, si.ray_offset);
        }

        if (distance >= hit_distance) {
            // The segment reaches the surface before scattering.
            throughput *= sampler.eval_surface_weight(throughput, hit_distance);
            // The entry segment may be reflected back in by total internal
            // reflection. Later segments are not tested.
            const float cos_exit = abs(dot(dir_ws, si.normal_ws));
            if (first_segment && params.ior > 1.0 && cos_exit * cos_exit < 1.0 - 1.0 / (params.ior * params.ior)) {
                const float3 inward = dot(si.normal_ws, dir_ws) > 0.0 ? -si.normal_ws : si.normal_ws;
                position = si.position_ws;
                trace_origin = offset_surface_ray_origin(si.position_ws, inward, si.ray_offset);
                dir_ws = cosine_direction(inward, next_float2(sg));
                first_segment = true;
                inside = 1;
                continue;
            }
            result.hit = hit.pack();
            result.weight = throughput;
            result.exit_dir_ws = dir_ws;
            result.valid = all(isfinite(throughput)) && any(throughput > 0.0);
            return result;
        }

        // Scatter inside the medium.
        throughput *= sampler.eval_event_weight(throughput, distance);
        position += dir_ws * distance;
        trace_origin = position;
        PhaseFunctionSample phase_sample;
        if (!phase.sample(-dir_ws, make_phase_function_sample_input(sg), phase_sample))
            return result;
        dir_ws = phase_sample.wo_ws;
        throughput *= phase_sample.weight;
        first_segment = false;

        // Russian roulette on the walk's weight.
        const float importance = max(throughput.x, max(throughput.y, throughput.z));
        if (importance < SUBSURFACE_ROULETTE_THRESHOLD) {
            const float survival = importance / SUBSURFACE_ROULETTE_THRESHOLD;
            if (next_float(sg) >= survival)
                return result;
            throughput /= survival;
        }
    }
    return result;
}

/// A cosine-weighted direction about ``normal``.
float3 cosine_direction(const float3 normal, const float2 u)
{
    const Frame frame = Frame(normal);
    return frame.to_global(square_to_cosine_hemisphere_polar(u));
}
