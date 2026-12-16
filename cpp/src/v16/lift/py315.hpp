// SPDX-License-Identifier: MIT
#pragma once

// Single-authority CPython 3.15 / 3.15t bytecode lifter into v16::prim SSA.

#include <cstdint>
#include <memory>
#include <string>

#include <Python.h>

#include "runtime/registry.hpp"

namespace v16::py {

struct CompileRequest {
    PyFunctionObject*     fn             = nullptr;
    FnMeta*               meta           = nullptr;
    PyObject* const*      sample_args    = nullptr;
    Py_ssize_t            nargs          = 0;
    const prim::val_rep*  explicit_reps  = nullptr;
    uint64_t              widened_mask   = 0;
    uint8_t               expected_rets  = 1;
    bool                  use_type_hints = true;
    bool                  force_generic  = false;
    bool                  install_exec   = true;
    substrate::TargetArch target_arch    = substrate::host_arch();
};

struct CompileOutcome {
    substrate::compiled_unit*         unit       = nullptr;
    std::unique_ptr<UnitRuntimeData>  ud;
    prim::sig_key                     key{};
    uint32_t                          dep_epoch  = 0;
    bool                              is_generic = false;
    prim::reject_reason               reject     = V16_REJECT_UNSUPPORTED_OPCODE;
    std::string                       error;
};

[[nodiscard]] uint8_t pep3118_rep_tag(char fmt_ch, Py_ssize_t itemsize) noexcept;
[[nodiscard]] uint8_t parse_pep3118_format(const char* fmt, Py_ssize_t itemsize) noexcept;
[[nodiscard]] CompileOutcome compile_py315_function(const CompileRequest& req) noexcept;

} // namespace v16::py
