// ---------------------------------------------------------------
// mesh.frag.hlsl
//
// Unchanged in spirit from the vertex-pipeline version — a fragment shader
// neither knows nor cares whether its inputs came from a vertex shader or a
// mesh shader. The interpolants arrive the same way.
//
// The one addition is the meshlet tint, so you can SEE the clustering.
// ---------------------------------------------------------------

[[vk::binding(1, 0)]] Texture2D    baseColour : register(t1);
[[vk::binding(1, 0)]] SamplerState baseSampler : register(s1);

// Must match MeshPush in mesh.mesh.hlsl exactly — one range, two stages.
struct MeshPush
{
    uint entryBase;      // unused here
    uint showMeshlets;   // 1 = flat meshlet colours instead of shading
};
[[vk::push_constant]] MeshPush pc;

struct VertexOut
{
    float4 position     : SV_Position;
    float3 normal       : NORMAL0;
    float2 texCoord     : TEXCOORD0;
    float3 meshletColor : COLOR0;
};

float4 main(VertexOut input) : SV_Target
{
    if (pc.showMeshlets != 0)
    {
        return float4(input.meshletColor, 1.0);
    }

    float3 n = normalize(input.normal);

    // A fixed key light plus a little ambient. Deliberately plain: this
    // project is about what gets submitted, not about what it looks like.
    float3 lightDir = normalize(float3(0.4, 0.8, 0.35));
    float  ndotl = saturate(dot(n, lightDir));

    float3 albedo = baseColour.Sample(baseSampler, input.texCoord).rgb;
    float3 lit = albedo * (0.25 + 0.75 * ndotl);

    return float4(lit, 1.0);
}
