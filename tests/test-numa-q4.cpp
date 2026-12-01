#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "ggml-cpu/repack.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct matrix {
    int cols;
    int rows;
    std::vector<block_q4_K> blocks;
};

// Read a real local slice. A smaller output-row sample is sufficient for the slow scalar oracle.
static matrix load_matrix(const char * file, const char * name, int axis, int rank) {
    gguf_context_ptr meta(gguf_init_from_file(file, {true, nullptr}));
    check(meta != nullptr, "invalid GGUF");
    const auto id = gguf_find_tensor(meta.get(), name);
    check(id >= 0 && gguf_get_tensor_type(meta.get(), id) == GGML_TYPE_Q4_K, "expected Q4_K weight");
    const auto * ne = gguf_get_tensor_ne(meta.get(), id);
    check(ne[2] == 1 && ne[3] == 1 && ne[0] > 0 && ne[1] > 0 && ne[0] <= INT32_MAX && ne[1] <= INT32_MAX,
          "expected nonempty 2D matrix");
    check((axis == 0 || axis == 1) && (rank == 0 || rank == 1) && ne[axis] % 2 == 0, "invalid slice");
    matrix m{int(ne[0] / (axis == 0 ? 2 : 1)), int(ne[1] / (axis == 1 ? 2 : 1)), {}};
    check(m.cols % QK_K == 0 && m.rows % 8 == 0, "unsupported local tile shape");
    const size_t row = ggml_row_size(GGML_TYPE_Q4_K, m.cols);
    const size_t stride = ggml_row_size(GGML_TYPE_Q4_K, ne[0]);
    m.blocks.resize(size_t(m.rows) * (m.cols / QK_K));
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    const size_t base = gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), id);
    for (int r = 0; r < m.rows; ++r) {
        const size_t offset = axis == 0 ? r * stride + rank * row : (r + size_t(rank) * m.rows) * stride;
        in.seekg(base + offset);
        in.read(reinterpret_cast<char *>(m.blocks.data()) + r * row, row);
    }
    return m;
}

static matrix synthetic(int rows) {
    matrix m{3 * QK_K, rows, {}};
    m.blocks.resize(m.rows * (m.cols / QK_K));
    std::mt19937 rng(12440);
    for (auto & b : m.blocks) {
        for (auto & q : b.qs)     { q = uint8_t(rng()); }
        for (auto & s : b.scales) { s = uint8_t(rng()); }
        b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d    = ggml_fp32_to_fp16(float(rng() % 1024) / 16384.0f);
        b.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin = ggml_fp32_to_fp16(float(rng() % 1024) / 8192.0f);
    }
    return m;
}

struct error_stats {
    double squared_error = 0, squared_ref = 0, max_abs = 0;
    void add(double got, double ref, double magnitude) {
        const double delta = std::abs(got - ref);
        check(std::isfinite(delta) && delta <= 2e-6 * magnitude + 1e-8, "kernel exceeds FP64 dot-product error bound");
        squared_error += delta * delta;
        squared_ref += ref * ref;
        max_abs = std::max(max_abs, delta);
    }
    double rel_l2() const { return std::sqrt(squared_error / std::max(squared_ref, 1e-30)); }
};

// Decode the canonical GGUF fields directly. No production dot or dequantization helper is used.
static double reference(const block_q4_K * w, const block_q8_K * x, int nb, double & magnitude) {
    double sum = 0;
    magnitude = 0;
    for (int b = 0; b < nb; ++b) {
        const auto & v = w[b];
        const double d = ggml_fp16_to_fp32(v.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
        const double dm = ggml_fp16_to_fp32(v.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
        for (int g = 0; g < 8; ++g) {
            const int s = g < 4 ? v.scales[g] & 63 : (v.scales[g + 4] & 15) + 16 * (v.scales[g - 4] >> 6);
            const int m = g < 4 ? v.scales[g + 4] & 63 : (v.scales[g + 4] >> 4) + 16 * (v.scales[g] >> 6);
            for (int j = 0; j < 32; ++j) {
                int q = (v.qs[(g / 2) * 32 + j] >> (4 * (g % 2))) & 15;
                double a = double(x[b].d) * x[b].qs[32 * g + j];
                sum += (d * s * q - dm * m) * a;
                magnitude += (std::abs(d * s * q) + std::abs(dm * m)) * std::abs(a);
            }
        }
    }
    return sum;
}

// Compare normal F32 graph dispatch, including activation quantization and mixed GEMM/GEMV tails.
static void graph_controls(const matrix & m, ggml_tensor * local, ggml_tensor * upstream, const float * data,
                           const std::vector<block_q8_K> & quantized) {
    for (int batch : {1, 4, 17, 20}) {
        const size_t arena = (1u << 20) + sizeof(float) * batch * (size_t(m.cols) * 3 + size_t(m.rows) * 4);
        ggml_context_ptr ctx(ggml_init({arena, nullptr, true}));
        auto * plain = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, m.cols, m.rows);
        plain->data = const_cast<block_q4_K *>(m.blocks.data());
        ggml_set_no_alloc(ctx.get(), false);
        auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, m.cols, batch);
        memcpy(x->data, data, ggml_nbytes(x));
        auto * g = ggml_new_graph_custom(ctx.get(), 32, false);
        auto * a = ggml_mul_mat(ctx.get(), plain, x);
        auto * b = ggml_mul_mat(ctx.get(), upstream, x);
        auto * c = ggml_mul_mat(ctx.get(), local, x);
        auto * fixed_x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_K, m.cols, batch);
        memcpy(fixed_x->data, quantized.data(), ggml_nbytes(fixed_x));
        auto * fixed_plain = ggml_mul_mat(ctx.get(), plain, fixed_x);
        for (auto * node : {a, b, c, fixed_plain}) { ggml_build_forward_expand(g, node); }
        check(ggml_graph_compute_with_ctx(ctx.get(), g, 2) == GGML_STATUS_SUCCESS, "graph execution failed");
        check(!memcmp(c->data, b->data, ggml_nbytes(c)), "NUMA result differs from ordinary CPU_REPACK graph");
        double diff = 0, norm = 0;
        for (int64_t j = 0; j < ggml_nelements(c); ++j) {
            double expected = static_cast<float *>(a->data)[j];
            double actual = static_cast<float *>(c->data)[j];
            check(std::isfinite(expected) && std::isfinite(actual), "nonfinite graph output");
            diff += (actual - expected) * (actual - expected);
            norm += expected * expected;
        }
        error_stats fixed;
        const int blocks = m.cols / QK_K;
        const int samples = std::min(128, m.rows);
        for (int i = 0; i < batch; ++i) {
            for (int sample = 0; sample < samples; ++sample) {
                const auto row = int64_t(sample) * (m.rows - 1) / (samples - 1);
                double magnitude;
                double ref = reference(m.blocks.data() + row * blocks, quantized.data() + i * blocks, blocks, magnitude);
                fixed.add(static_cast<float *>(fixed_plain->data)[i * m.rows + row], ref, magnitude);
            }
        }
        printf("graph batch=%d upstream_packed_byte_equal=yes plain_to_packed_rel_L2=%.8g fixed_plain_fp64_rel_L2=%.8g\n",
               batch, std::sqrt(diff / std::max(norm, 1e-30)), fixed.rel_l2());
    }
}

static void fallback_controls() {
    ggml_context_ptr ctx(ggml_init({1u << 20, nullptr, false}));
    auto * base = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, QK_K, 16);
    auto * view = ggml_view_2d(ctx.get(), base, QK_K, 8, base->nb[1], 0);
    for (auto * t : {view, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, QK_K, 7),
                     ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q6_K, QK_K, 8),
                     ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_K, QK_K, 8, 2)}) {
        t->flags |= GGML_TENSOR_FLAG_MATMUL_WEIGHT;
        check(!ggml_backend_cpu_repack_q4_K_alias(t), "unsupported weight accepted");
    }
}

static void test(const matrix & m, const char * activations) {
    ggml_context_ptr ctx(ggml_init({1u << 20, nullptr, true}));
    auto * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, m.cols, m.rows);
    auto * cpu = ggml_backend_cpu_buffer_type();
    const size_t bytes = ggml_nbytes(t);
    ggml_backend_buffer_ptr owner(ggml_backend_buft_alloc_buffer(cpu, bytes));
    check(owner && ggml_backend_tensor_alloc(owner.get(), t, ggml_backend_buffer_get_base(owner.get())) == GGML_STATUS_SUCCESS,
          "could not allocate test tensor");
    check(!ggml_backend_cpu_repack_q4_K_alias(t), "unmarked tensor was packed");
    t->flags |= GGML_TENSOR_FLAG_MATMUL_WEIGHT;
    ggml_backend_buffer_ptr alias(ggml_backend_cpu_repack_q4_K_alias(t));
    check(alias != nullptr, "supported matrix rejected");
    t->buffer = alias.get();
    ggml_backend_buffer_init_tensor(alias.get(), t);
    auto * ordinary = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, m.cols, m.rows);
    ggml_backend_buffer_ptr packed(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_repack_buffer_type(), bytes));
    check(packed && ggml_backend_tensor_alloc(packed.get(), ordinary, ggml_backend_buffer_get_base(packed.get())) == GGML_STATUS_SUCCESS,
          "could not allocate upstream CPU_REPACK tensor");
    ggml_backend_tensor_set(ordinary, m.blocks.data(), 0, bytes);
    std::vector<uint8_t> decoded(bytes);
    ggml_backend_tensor_set(t, m.blocks.data(), 0, bytes);
    ggml_backend_tensor_get(t, decoded.data(), 0, bytes);
    check(!memcmp(t->data, ordinary->data, bytes), "stored representation differs from upstream CPU_REPACK");
    check(!memcmp(decoded.data(), m.blocks.data(), bytes), "weight or metadata round trip failed");

    const size_t row = t->nb[1];
    const size_t offset = m.rows > 8 ? 8 * row - 3 : row - 3;
    ggml_backend_tensor_memset(t, 0x9b, offset, 11);
    memset(decoded.data() + offset, 0x9b, 11);
    std::vector<uint8_t> readback(bytes);
    ggml_backend_tensor_get(t, readback.data(), 0, bytes);
    check(decoded == readback, "partial tile update damaged neighboring bytes");
    ggml_backend_buffer_clear(alias.get(), 0x53);
    ggml_backend_tensor_get(t, readback.data(), 0, bytes);
    check(std::all_of(readback.begin(), readback.end(), [](uint8_t v) { return v == 0x53; }), "canonical clear failed");
    std::vector<uint8_t> strided((row + 3) * m.rows);
    for (int r = 0; r < m.rows; ++r) {
        memcpy(strided.data() + r * (row + 3), reinterpret_cast<const char *>(m.blocks.data()) + r * row, row);
    }
    ggml_backend_tensor_set_2d(t, strided.data(), 0, row, m.rows, row, row + 3);
    check(!memcmp(t->data, ordinary->data, bytes), "strided transfer differs from upstream packing");

    constexpr int batch = 20; // exercise 16-token and four-token GEMM tiles
    const int nb = m.cols / QK_K;
    std::vector<float> input(size_t(batch) * m.cols);
    if (activations) {
        std::ifstream in(activations, std::ios::binary | std::ios::ate);
        const auto size = in.tellg();
        check(size >= std::streamoff(m.cols * sizeof(float)), "activation fixture too small");
        in.seekg(0);
        const size_t count = std::min<size_t>(size_t(size) / sizeof(float), input.size());
        in.read(reinterpret_cast<char *>(input.data()), count * sizeof(float));
        check(bool(in), "short activation read");
        for (size_t i = count; i < input.size(); ++i) { input[i] = input[i % count]; }
    } else {
        std::mt19937 rng(153);
        for (auto & v : input) { v = (int(rng() % 8193) - 4096) / 1024.0f; }
        std::fill_n(input.begin(), QK_K, 0.f);
    }
    std::vector<block_q8_K> x(batch * nb);
    for (int i = 0; i < batch; ++i) {
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input.data() + i * m.cols, x.data() + i * nb, m.cols);
    }
    // Interleave the same quantized operands, including their sums. Do not quantize the four rows again.
    std::vector<block_q8_Kx4> x4(batch / 4 * nb);
    for (int i = 0; i < batch; ++i) {
        for (int b = 0; b < nb; ++b) {
            const int lane = i % 4;
            const auto & src = x[i * nb + b];
            auto & dst = x4[i / 4 * nb + b];
            dst.d[lane] = src.d;
            for (int j = 0; j < QK_K; ++j) { dst.qs[j / 8 * 32 + lane * 8 + j % 8] = src.qs[j]; }
            for (int j = 0; j < QK_K / 16; ++j) { dst.bsums[j / 4 * 16 + lane * 4 + j % 4] = src.bsums[j]; }
        }
    }
    size_t changed_codes = 0, changed_scales = 0, changed_values = 0;
    for (int group = 0; group < batch / 4; ++group) {
        std::vector<block_q8_Kx4> production(nb);
        ggml_quantize_mat_q8_K_4x8(input.data() + group * 4 * m.cols, production.data(), m.cols);
        for (int b = 0; b < nb; ++b) {
            const auto & fixed = x4[group * nb + b];
            for (int j = 0; j < QK_K * 4; ++j) {
                const int lane = j / 8 % 4;
                changed_codes += fixed.qs[j] != production[b].qs[j];
                changed_values += fixed.d[lane] * fixed.qs[j] != production[b].d[lane] * production[b].qs[j];
            }
            for (int lane = 0; lane < 4; ++lane) { changed_scales += fixed.d[lane] != production[b].d[lane]; }
        }
    }
    printf("upstream one-row vs four-row activation quantization: changed codes=%zu/%zu scales=%zu/%zu effective_values=%zu/%zu\n",
           changed_codes, input.size(), changed_scales, x.size(), changed_values, input.size());
    graph_controls(m, t, ordinary, input.data(), x);
    std::vector<float> gemm(size_t(batch) * m.rows), gemv(gemm.size());
    ggml_gemm_q4_K_8x8_q8_K(m.cols, gemm.data(), m.rows, t->data, x4.data(), batch, m.rows);
    for (int i = 0; i < batch; ++i) {
        ggml_gemv_q4_K_8x8_q8_K(m.cols, gemv.data() + i * m.rows, m.rows, t->data, x.data() + i * nb, 1, m.rows);
    }
    error_stats plain, mv, mm;
    const int samples = std::min(128, m.rows);
    for (int i = 0; i < batch; ++i) {
        for (int sample = 0; sample < samples; ++sample) {
            int r = int(int64_t(sample) * (m.rows - 1) / (samples - 1));
            const auto * weights = m.blocks.data() + size_t(r) * nb;
            const auto * act = x.data() + i * nb;
            float dot;
            ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot(m.cols, &dot, 0, weights, 0, act, 0, 1);
            double magnitude;
            double ref = reference(weights, act, nb, magnitude);
            plain.add(dot, ref, magnitude);
            mv.add(gemv[i * m.rows + r], ref, magnitude);
            mm.add(gemm[i * m.rows + r], ref, magnitude);
        }
    }
    printf("shape=%dx%d bytes=%zu dots=%d rel_L2 plain=%.8g gemv=%.8g gemm=%.8g max_abs=%.8g/%.8g/%.8g\n",
           m.cols, m.rows, bytes, samples * batch, plain.rel_l2(), mv.rel_l2(), mm.rel_l2(), plain.max_abs, mv.max_abs, mm.max_abs);
}

// Exercise scatter/gather and clear through the same public meta-buffer allocation used by the loader.
static int meta_transfers() {
    ggml_backend_load_all();
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_name("NUMA0"), ggml_backend_dev_by_name("NUMA1") };
    if (!devs[0] || !devs[1]) { return 77; }
    auto split = [](const ggml_tensor * t, void *) {
        ggml_backend_meta_split_state state{};
        state.axis = t->ne[1] == 32 ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_1;
        state.nr[0] = state.n_segments = 1;
        state.ne[0] = state.ne[1] = t->ne[state.axis] / 2;
        return state;
    };
    auto * device = ggml_backend_meta_device(devs, 2, split, nullptr);
    ggml_context_ptr ctx(ggml_init({1u << 20, nullptr, true}));
    auto * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, 2 * QK_K, 32);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, 3 * QK_K, 48);
    auto * fallback = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, 2 * QK_K, 14);
    for (auto * t : {a, b, fallback}) { t->flags |= GGML_TENSOR_FLAG_MATMUL_WEIGHT; }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(device)));
    check(buffer && !ggml_backend_buffer_is_host(buffer.get()), "split storage must use staged transfer");
    for (auto * t : {a, b, fallback}) {
        std::mt19937 rng(37);
        std::vector<uint8_t> data(ggml_nbytes(t)), out(data.size());
        for (auto & byte : data) { byte = uint8_t(rng()); }
        ggml_backend_tensor_set(t, data.data(), 0, data.size());
        ggml_backend_tensor_get(t, out.data(), 0, out.size());
        check(data == out, "split transfer changed canonical data");
        ggml_backend_buffer_clear(buffer.get(), 0x62);
        ggml_backend_tensor_get(t, out.data(), 0, out.size());
        check(std::all_of(out.begin(), out.end(), [](uint8_t v) { return v == 0x62; }), "split clear changed canonical data");
    }
    return 0;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (!ggml_cpu_has_avx2()) { return 77; }
    try {
        if (argc == 2 && !strcmp(argv[1], "--meta")) { return meta_transfers(); }
        fallback_controls();
        if (argc == 1) {
            test(synthetic(8), nullptr);
            test(synthetic(40), nullptr);
        }
        else if (argc == 5 || argc == 6) { test(load_matrix(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4])), argc == 6 ? argv[5] : nullptr); }
        else { throw std::runtime_error("usage: test-numa-q4 [model.gguf tensor split_axis rank [activation.f32]]"); }
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
