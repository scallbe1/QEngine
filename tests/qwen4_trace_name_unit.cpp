#include "../src/qwen4/activation_trace.h"
#include <cassert>
int main(){
    using qwen4::reference_trace_name;
    assert(reference_trace_name("hc_init"));
    assert(reference_trace_name("result_norm"));
    assert(reference_trace_name("hc_mixed-0"));
    assert(reference_trace_name("linear_attn_out-39"));
    assert(reference_trace_name("attn_output-3"));
    assert(reference_trace_name("ffn_out-17"));
    assert(reference_trace_name("l_last-39"));
    for(const char* n:{"hc_mixed-0 (view)","hc_mixed-0 (reshaped)","hc_mixed-0.extra",
                       "hc_mixed-","hc_mixed-00","hc_mixed-40","hc_mixed-../x",
                       "hc_init (view)","result_norm (view)","cache_k_l3 (view)"})
        assert(!reference_trace_name(n));
}
