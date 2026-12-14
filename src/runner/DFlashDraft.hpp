#pragma once

#include <cstddef>
#include <exception>
#include <string>
#include <vector>

#include "sample_log.h"
#include "LLMLayer.hpp"

// Minimal runner for the compiled DFlash draft model.
//
// Contract of the POC axmodel:
//   input  target_hidden   [1, ctx, layers * hidden] float32
//   input  noise_embedding [1, block, hidden]        float32
//   output hidden          [1, block, hidden]        float32
struct DFlashDraft
{
    ax_runner_t runner;
    bool loaded = false;
    int hidden = 0;
    int ctx = 0;
    int block = 0;
    int layers = 0;

    bool init(const std::string &model_path, int hidden_size, int context_tokens,
              int block_size, int num_target_layers)
    {
        if (loaded) return true;
        hidden = hidden_size;
        ctx = context_tokens;
        block = block_size;
        layers = num_target_layers;
        if (runner.init(model_path.c_str(), -1) != 0)
        {
            ALOGE("dflash draft init failed: %s", model_path.c_str());
            return false;
        }
        try
        {
            const auto &t_target = runner.get_input("target_hidden");
            const auto &t_noise = runner.get_input("noise_embedding");
            const auto &t_out = runner.get_output("hidden");
            const size_t target_bytes =
                (size_t)ctx * (size_t)layers * (size_t)hidden * sizeof(float);
            const size_t noise_bytes = (size_t)block * (size_t)hidden * sizeof(float);
            const size_t out_bytes = (size_t)block * (size_t)hidden * sizeof(float);
            if ((size_t)t_target.nSize < target_bytes ||
                (size_t)t_noise.nSize < noise_bytes ||
                (size_t)t_out.nSize < out_bytes)
            {
                ALOGE("dflash draft io size mismatch: target=%d need=%zu noise=%d need=%zu out=%d need=%zu",
                      t_target.nSize, target_bytes, t_noise.nSize, noise_bytes,
                      t_out.nSize, out_bytes);
                runner.deinit();
                return false;
            }
        }
        catch (const std::exception &e)
        {
            ALOGE("dflash draft io lookup failed: %s", e.what());
            runner.deinit();
            return false;
        }
        loaded = true;
        ALOGI("dflash draft loaded: %s ctx=%d block=%d hidden=%d layers=%d",
              model_path.c_str(), ctx, block, hidden, layers);
        return true;
    }

    void deinit()
    {
        if (loaded)
        {
            runner.deinit();
            loaded = false;
        }
    }

    bool run(const std::vector<float> &target_hidden,
             const std::vector<float> &noise_embedding,
             std::vector<float> &out_hidden)
    {
        if (!loaded) return false;
        const size_t target_elems = (size_t)ctx * (size_t)layers * (size_t)hidden;
        const size_t noise_elems = (size_t)block * (size_t)hidden;
        if (target_hidden.size() < target_elems || noise_embedding.size() < noise_elems)
            return false;

        auto &t_target =
            const_cast<ax_runner_tensor_t &>(runner.get_input("target_hidden"));
        auto &t_noise =
            const_cast<ax_runner_tensor_t &>(runner.get_input("noise_embedding"));
        const auto &t_out = runner.get_output("hidden");
        const int devid = runner.get_devid();

        llm_h2d(LLM_WADDR(t_target), target_hidden.data(),
                target_elems * sizeof(float), devid);
        llm_h2d(LLM_WADDR(t_noise), noise_embedding.data(),
                noise_elems * sizeof(float), devid);
        if (runner.inference() != 0)
        {
            ALOGE("dflash draft inference failed");
            return false;
        }
        out_hidden.resize(noise_elems);
        llm_d2h(out_hidden.data(), LLM_RADDR(t_out), noise_elems * sizeof(float), devid);
        return true;
    }
};
