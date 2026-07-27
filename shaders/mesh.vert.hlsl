// mesh.vert.hlsl
// dxc -spirv -T vs_6_0 -E main -fspv-target-env=vulkan1.3 mesh.vert.hlsl -Fo mesh.vert.spv

struct VSInput
{
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv       : TEXCOORD0;
};

struct VSOutput
{
    float4 position                     : SV_Position;   // vertex OUT only
    [[vk::location(0)]] float3 worldNormal : NORMAL;
    [[vk::location(1)]] float2 uv          : TEXCOORD0;
};

// PER-FRAME. Written once by the CPU before the draw loop starts.
struct UniformBufferObject
{
    float4x4 view;
    float4x4 proj;
};

[[vk::binding(0, 0)]] ConstantBuffer<UniformBufferObject> ubo;

// PER-DRAW. Not a buffer and not a descriptor — the value is written straight
// into the command buffer by vkCmdPushConstants and typically lands in
// registers. That is why changing it between draws costs almost nothing,
// where rebinding a descriptor set would not.
struct PushConstants
{
    float4x4 model;
};

[[vk::push_constant]] PushConstants pc;

VSOutput main(VSInput input)
{
    VSOutput output;

    float4 worldPos = mul(pc.model, float4(input.position, 1.0));
    output.position = mul(ubo.proj, mul(ubo.view, worldPos));

    // Rotating the normal by the model matrix's upper 3x3 is correct for
    // rotation and UNIFORM scale, which is all this scene uses. Non-uniform
    // scale needs the inverse transpose instead, or normals come out skewed
    // and the lighting goes subtly wrong on stretched objects.
    output.worldNormal = mul((float3x3)pc.model, input.normal);

    output.uv = input.uv;

    return output;
}
