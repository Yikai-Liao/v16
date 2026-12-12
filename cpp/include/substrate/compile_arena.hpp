// SPDX-License-Identifier: MIT
#pragma once

#include "substrate/runtime/arena.hpp"

namespace v16::substrate {

using CompileArena = compile_arena;

template <typename T>
using ArenaVec = arena_vec<T>;

template <typename K, typename V, typename Hash = detail::arena_key_hash<K>>
using ArenaHashMap = arena_hash_map<K, V, Hash>;

template <typename K, typename Hash = detail::arena_key_hash<K>>
using ArenaHashSet = arena_hash_set<K, Hash>;

} // namespace v16::substrate
