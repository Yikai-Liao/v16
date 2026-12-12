// SPDX-License-Identifier: MIT
#pragma once

// Single top-level umbrella header for v16::prim and v16::substrate public contracts.
// Leaks zero <Python.h>, zero <hwy/highway.h>, and zero OS headers.

#include "substrate/abi.hpp"
#include "substrate/debug.hpp"
#include "substrate/prim/ir.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/prim/ssa_builder.hpp"
#include "substrate/prim/stepper.hpp"
#include "substrate/runtime/arena.hpp"
#include "substrate/runtime/code_pool.hpp"
