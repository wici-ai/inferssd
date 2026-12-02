#include "explicit-fixture-inputs.h"
// A retired ABI slot (Q2's cold admission) must reject callers while draining actual
// explicit-format CUDA work before releasing its cache-owned weights.
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gpu-services.h"
#include "vram-tier.cpp"
#include "test-ssd-vram-format-fixture.h"
#include "ergo-iq2s-fixture.h"
#include <cstdio>

namespace {
void require(bool ok,const char * message){if(!ok)throw std::runtime_error(message);}

void ungated_decode(fixture_inputs & inputs) {
    constexpr int width = ergo_width, count = 2;
    constexpr uint64_t role_bytes = ergo_role_bytes;
    constexpr size_t elements = ergo_elements;
    const auto dequantize = ggml_get_type_traits(GGML_TYPE_IQ2_S)->to_float;
    require(dequantize != nullptr, "IQ2_S CPU reference unavailable");
    ssd_expert_format format = {};
    format.role[SSD_EXPERT_UP] = format.role[SSD_EXPERT_DOWN] =
        {GGML_TYPE_IQ2_S, width, width, sizeof(block_iq2_s), role_bytes};
    const ssd_expert_layer layer = {0, 0, nullptr};
    ssd_expert_layout layout = {};
    layout.version = SSD_EXPERT_LAYOUT_VERSION;
    layout.size = sizeof(layout);
    layout.latent = layout.hidden = width;
    layout.experts = count;
    layout.n_formats = layout.n_layers = 1;
    layout.formats = &format;
    layout.layers = &layer;
    tier t(32ULL << 20, inputs.tier_policy());
    t.declare(layout);
    t.reserve();
    t.phase_complete(true);
    t.begin(37, 1, true);
    require(!t.table && !t.arena && !t.decode_engine_device, "ungated residency was allocated before decode prepare");

    block_iq2_s * source = nullptr;
    cuda_check(cudaMallocHost(reinterpret_cast<void **>(&source), count * 2 * role_bytes));
    const std::unique_ptr<block_iq2_s, decltype(&cudaFreeHost)> pinned(source, cudaFreeHost);
    std::vector<float> reference(count * 2 * elements);
    std::array<ssd_vram_request, count> requests = {};
    std::vector<float> input(width), output(count * width), expected(output.size());
    for (int i = 0; i < width; ++i) { input[i] = std::cos(float(i + 5) * 0.13f); }
    for (int e = 0; e < count; ++e) {
        auto & req = requests[e];
        req.expert = e;
        req.weight = 1.f;
        req.role[SSD_EXPERT_UP] = {1, 2, 4 * role_bytes, 2 * e * role_bytes, role_bytes, 3, 4, 5, 6};
        req.role[SSD_EXPERT_DOWN] = {1, 2, 4 * role_bytes, (2 * e + 1) * role_bytes, role_bytes, 3, 4, 5, 6};
        float * up = reference.data() + 2 * e * elements, * down = up + elements;
        ergo_iq2s_matrix(source + 2 * e * width, up, 2 * e, dequantize);
        ergo_iq2s_matrix(source + (2 * e + 1) * width, down, 2 * e + 1, dequantize);
        ergo_raw_output(up, down, input.data(), expected.data() + size_t(e) * width);
    }
    const ssd_vram_activation activation = {SSD_VRAM_ACTIVATION_RELU_SQR, 0, 0, 0};
    constexpr size_t stride = width * sizeof(float);
    int slots[count] = {};
    t.prepare_format(requests.data(), 1, slots);
    require(t.table && t.decode_engine_device && slots[0] == -1, "ungated lazy cache did not initialize");
    t.launch_activation(input.data(), stride, &activation);
    const void * first_roles[] = {source, nullptr, source + width};
    t.admit(requests[0], first_roles, true);
    t.finish(output.data(), width);

    t.begin(37, 2, true);
    t.prepare_format(requests.data(), count, slots);
    require(slots[0] >= 0 && slots[1] == -1, "ungated resident slot was not reused");
    t.launch_activation(input.data(), stride, &activation);
    const ssd_vram_host_job job = {1, 1.f, {source + 2 * width, nullptr, source + 3 * width}};
    int accepted = 0;
    t.launch_host(&job, 1, &accepted);
    require(accepted == 1, "ungated host expert was not accepted");
    t.finish(output.data(), width);
    const double resident_nmse = ergo_output_nmse(output.data(), expected.data());
    const double pinned_nmse = ergo_output_nmse(output.data() + width, expected.data() + width);
    // The CUDA lane quantizes both activations to Q8; the reference uses dequantized weights and FP32 operands.
    require(resident_nmse < 0.001 && pinned_nmse < 0.001, "incorrect unweighted two-role IQ2_S expert contribution");
    std::printf("REAL_CUDA_ERGO_UNGATED_DECODE_PASS resident=1 host=1 type=iq2_s nmse=%.9g/%.9g\n", resident_nmse, pinned_nmse);
}
}
int main(int argc,char ** argv){
    fixture_inputs inputs; inputs.set_runtime_services(test_gpu_services());try{
    inputs.set("tier.min_count", "0");
    inputs.set("tier.policy", "lru");
    if(argc==2 && std::strcmp(argv[1],"--ergo-ungated-decode")==0){ungated_decode(inputs);return 0;}
    const auto role=lifecycle_role_bytes();std::vector<unsigned char> payload(role,0);
    const void * data[]={payload.data(),payload.data(),payload.data()};
    ssd_vram_request request={};request.layer=1;request.expert=0;request.weight=1;
    for(int i=0;i<3;++i)request.role[i]={1,2,1000000,uint64_t(i)*role,role,3,4,5,6};
    tier t(32ULL<<20, inputs.tier_policy());int slot=-1;std::vector<float> input(256,0),output(256);char error[256]={};
    auto warm=[&]{t.begin(17,1,true);lifecycle_prepare(t,&request,1,&slot);t.admit(request,data,true);t.finish(output.data(),256);};
    warm();require(t.table && t.arena,"explicit cache was not allocated");
    t.begin(17,2,true);lifecycle_prepare(t,&request,1,&slot);require(slot>=0,"explicit cache hit absent");
    lifecycle_launch(t,input);
    int admitted=99;
    require(prefill_cold_admission_active(&t)==0 &&
        prefill_admit_cold(&t,&request,data[0],data[1],data[2],&admitted,error,sizeof(error))!=0 &&
        !admitted && std::strstr(error,"Q2 cold admission retired") && !t.table && !t.arena && t.done && t.pending_uploads.empty(),
        "retired cold admission returned with CUDA work or cache still live");
    std::puts("REAL_CUDA_FORMAT_COMPAT_DRAIN_PASS checks=3");return 0;
}catch(const std::exception & e){std::fprintf(stderr,"FORMAT_COMPAT_DRAIN_FAIL: %s\n",e.what());return 1;}}
