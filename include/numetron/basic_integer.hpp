// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) 2025 Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#pragma once

#include <limits>
#include <concepts>
#include <new>
#include <tuple>
#include <bit>
#include <memory>
#include <functional>
#include <algorithm>
#include <string_view>
#include <span>
#include <compare>
#include <iosfwd>
#include <sstream>
#include <cstring>
#include <cmath>

#include "integer_view.hpp"
#include "integer_view_arithmetic.hpp"

namespace numetron::detail {

struct limbs_data
{
    uint32_t allocated_size : 31;
    uint32_t sign : 1;
    uint32_t size;
};

template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
requires (N * sizeof(LimbT) >= sizeof(limbs_data*))
struct integer_holder : AllocatorT
{
    // important note:
    // any function started with 'inplaced_' must be called only if is_inplaced = true
    // any function started with 'allocated_' must be called only if is_inplaced = false
    
    static constexpr bool overwritten_limb_flag = N * sizeof(LimbT) == sizeof(void*);

    static constexpr size_t limb_bits = std::numeric_limits<LimbT>::digits;
    static constexpr LimbT no_mask = (std::numeric_limits<LimbT>::max)();
    static constexpr LimbT in_place_mask = LimbT(1) << (limb_bits - 1);
    static constexpr LimbT sign_mask = LimbT(1) << (limb_bits - 2);
    static constexpr size_t significand_limb_count_bits = numetron::arithmetic::consteval_log2(N) + ((N & (N - 1)) ? 1u : 0);
    static constexpr LimbT significand_limb_count_mask = ((LimbT(1) << significand_limb_count_bits) - 1) << (limb_bits - 2 - significand_limb_count_bits);
    static constexpr LimbT last_limb_mask_bits = significand_limb_count_bits + 2; // takes into account in_place_mask, sign_mask, significand_limb_count_mask
    static constexpr LimbT last_significand_limb_mask = static_cast<LimbT>(~(((uintmax_t(1) << last_limb_mask_bits) - 1) << (limb_bits - last_limb_mask_bits)));
    static constexpr size_t limbs_data_sizeof_in_limbs = (sizeof(limbs_data) + sizeof(LimbT) - 1) / sizeof(LimbT);

    using allocator_type = AllocatorT;
    using alloc_traits_t = std::allocator_traits<allocator_type>;

    alignas(limbs_data*) alignas(LimbT) LimbT inplace_limbs_[N];

    LimbT * allocate(size_t sz)
    {
        return alloc_traits_t::allocate(static_cast<allocator_type&>(*this), sz);
    }

    void deallocate(LimbT * ptr, size_t sz)
    {
        alloc_traits_t::deallocate(static_cast<allocator_type&>(*this), ptr, sz);
    }

    // small size optimized allocator
    struct inplace_allocator_type
    {
        using value_type = LimbT;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using propagate_on_container_move_assignment = std::true_type;

        template <typename U> requires std::is_same_v<LimbT, U> struct rebind
        {
            using other = inplace_allocator_type;
        };

        integer_holder& holder_;
        bool inplace_allocation_ = false;
        inline explicit inplace_allocator_type(integer_holder& h) noexcept : holder_{ h } {}

        LimbT* allocate(size_t cnt)
        {
            if (cnt <= N && !inplace_allocation_) {
                inplace_allocation_ = true;
                return holder_.inplace_limbs_;
            } else {
                return holder_.allocate(cnt + limbs_data_sizeof_in_limbs) + limbs_data_sizeof_in_limbs;
            }
        }

        void deallocate(LimbT* ptr, size_t sz)
        {
            LimbT * ibuff = holder_.inplace_limbs_;
            if (!std::equal_to<LimbT*>{}(ptr, ibuff)) {
                holder_.deallocate(ptr - limbs_data_sizeof_in_limbs, sz + limbs_data_sizeof_in_limbs);
            } else {
                inplace_allocation_ = false;
            }
        }
    };

    inline inplace_allocator_type inplace_allocator() noexcept { return inplace_allocator_type{ *this }; }

    // Like inplace_allocator_type, but the special (first) allocation targets THIS HOLDER'S
    // OWN existing storage when it is already large enough, instead of always starting from an
    // empty holder. This is what lets basic_integer::assign_mul() reuse an already-allocated
    // destination across a series of multiplications instead of allocating+freeing a fresh
    // result every call (mirrors GMP's mpz_mul(rop, op1, op2), whose rop keeps its buffer
    // between calls -- see the "1 vs 1*" rows in bench/mul_bench.cpp for why that matters).
    //
    // Crucially, allocate() never frees or otherwise mutates the holder's pre-existing buffer
    // -- it only ever reads it (to decide whether it's already big enough) or hands out a brand
    // new one. That means the holder is left completely untouched until init() -- called after
    // the whole computation, including any Karatsuba/Toom scratch allocations, has already
    // succeeded -- actually commits the new value. So if anything throws first, the holder is
    // exactly as it was before the call (strong exception guarantee), and the caller (see
    // assign_mul()) is responsible for freeing the now-superseded old buffer only *after* init()
    // has returned successfully, via free_old_if_replaced() below.
    struct reuse_allocator_type
    {
        using value_type = LimbT;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using propagate_on_container_move_assignment = std::true_type;

        template <typename U> requires std::is_same_v<LimbT, U> struct rebind
        {
            using other = reuse_allocator_type;
        };

        integer_holder& holder_;
        // Guards against a second allocate() call within the same operation being mistaken for
        // the special (result) one -- e.g. Karatsuba/Toom's own scratch "slab" allocation, which
        // uses this same allocator instance. Only the first call may target holder_'s storage;
        // every call after that is unconditionally a plain, independent heap allocation.
        bool consumed_ = false;

        // holder_'s heap state captured once, at construction time (before mul() has touched
        // anything) -- allocate() (to test whether the old buffer is already big enough),
        // free_old_if_replaced() and fixup_allocated_size() (both to test whether it still is
        // the buffer) all read this same captured snapshot instead of each re-deriving it from
        // holder_ independently. Crucially, this snapshot is what stays valid and correct
        // through the rest of this operation even though the allocator instance itself does
        // not: mul()/umul() pass their allocator argument *by value* internally (see
        // umul()'s signature), so the instance whose allocate()
        // actually runs is a copy of this one, not this one -- any state set *during* an
        // allocate() call (on that copy) never makes it back here. State captured before the
        // call, on this original instance, is unaffected by that and remains reliable.
        bool was_heap_;
        LimbT* old_limbs_ = nullptr;
        uint32_t old_allocated_size_ = 0;

        inline explicit reuse_allocator_type(integer_holder& h) noexcept
            : holder_{ h }, was_heap_{ !h.is_inplaced() }
        {
            if (was_heap_) {
                auto [ldata, limbs] = h.allocated_data_and_limbs();
                old_limbs_ = limbs;
                old_allocated_size_ = ldata->allocated_size;
            }
        }

        LimbT* allocate(size_t cnt)
        {
            if (consumed_) {
                return holder_.allocate(cnt + limbs_data_sizeof_in_limbs) + limbs_data_sizeof_in_limbs;
            }
            consumed_ = true;

            if (cnt <= N) {
                return holder_.inplace_limbs_;
            }
            if (was_heap_ && old_allocated_size_ >= cnt) {
                return old_limbs_; // pure reuse of the existing buffer -- no allocation at all
            }
            return holder_.allocate(cnt + limbs_data_sizeof_in_limbs) + limbs_data_sizeof_in_limbs;
        }

        void deallocate(LimbT* ptr, size_t sz)
        {
            if (std::equal_to<LimbT*>{}(ptr, holder_.inplace_limbs_)) {
                consumed_ = false;
                return;
            }
            if (was_heap_ && std::equal_to<LimbT*>{}(ptr, old_limbs_)) {
                consumed_ = false;
                return; // freeing holder_'s own (still untouched) buffer -- nothing to do
            }
            holder_.deallocate(ptr - limbs_data_sizeof_in_limbs, sz + limbs_data_sizeof_in_limbs);
        }

        // Patches holder_'s freshly-init()'d allocated_size back to the buffer's true capacity
        // when the special allocation above was satisfied by "pure reuse" of the pre-existing
        // buffer captured at construction -- init() always records exactly what was requested
        // (see mul()'s and umul()'s returned tuples), which under-reports capacity in that one
        // case. Detected by comparing holder_'s *new* (post-init()) buffer pointer against
        // old_limbs_ rather than by having allocate() flag it directly: as the comment on
        // old_limbs_ above explains, allocate() usually runs on a copy of this instance, so
        // anything it sets is invisible here -- but old_limbs_ itself, captured before that
        // copying ever happens, is not. Left uncorrected, a *later* assign_mul() call reads this
        // too-small size as its own old_allocated_size_ and hands it to deallocate() when this
        // same buffer is eventually replaced -- freeing it with a size that doesn't match what
        // it was actually allocated with, corrupting the allocator's own bookkeeping (observed
        // as a debug-heap "invalid pointer" abort on MSVC).
        void fixup_allocated_size() const noexcept
        {
            if (!was_heap_ || holder_.is_inplaced()) return;
            auto [ldata, limbs] = holder_.allocated_data_and_limbs();
            if (limbs == old_limbs_) {
                ldata->allocated_size = old_allocated_size_;
            }
        }

        // Frees holder_'s *previous* heap buffer -- captured at construction, above -- unless
        // the operation ended up keeping that exact buffer. Must be called only after init() has
        // committed the new value on holder_ (so is_inplaced()/allocated_data_and_limbs() below
        // reflect the *new* state, to compare against the captured *old* one).
        void free_old_if_replaced() const noexcept
        {
            if (!was_heap_) return;
            bool kept = !holder_.is_inplaced();
            if (kept) {
                auto [ldata, limbs] = holder_.allocated_data_and_limbs();
                kept = std::equal_to<LimbT*>{}(limbs, old_limbs_);
            }
            if (!kept) {
                holder_.deallocate(old_limbs_ - limbs_data_sizeof_in_limbs, old_allocated_size_ + limbs_data_sizeof_in_limbs);
            }
        }
    };

    inline reuse_allocator_type reuse_allocator() noexcept { return reuse_allocator_type{ *this }; }

    inline integer_holder() noexcept
    {
        init_zero();
    }

    inline explicit integer_holder(AllocatorT const& alloc) noexcept : allocator_type{ alloc }
    {
        init_zero();
    }

    template <typename BuilderT, typename AllocT>
    requires(requires{ std::declval<BuilderT const&>()(std::declval<integer_holder&>()); })
    inline integer_holder(BuilderT const& iftor, AllocT&& alloc) : allocator_type{ std::forward<AllocT>(alloc) }
    {
        iftor(*this);
    }

    template <typename AllocT>
    integer_holder(basic_integer_view<LimbT> const& rhs, AllocT&& alloc)
        : allocator_type{ std::forward<AllocT>(alloc) }
    {
        init_copy<false>(rhs.data(), rhs.size(), rhs.sgn(), rhs.last_significand_limb_mask());
    }

    template <std::integral T, typename AllocT>
    integer_holder(T value, AllocT && alloc)
        : allocator_type{ std::forward<AllocT>(alloc) }
    {
        ctl_limb(inplace_limbs_) = 0;
        init(to_limbs<LimbT>(value, inplace_allocator()));
    }

    template <size_t N2, typename AllocatorT2>
    explicit integer_holder(integer_holder<LimbT, N2, AllocatorT2>&& rhs)
        : allocator_type{ std::move(static_cast<AllocatorT2&>(rhs)) }
    {
        do_move(rhs);
    }

    integer_holder(integer_holder const& rhs)
        : allocator_type{ static_cast<allocator_type const&>(rhs) }
    {
        LimbT rlimb = rhs.ctl_limb();
        if (integer_holder::is_inplaced(rlimb)) {
            if constexpr (N > 1) {
                std::copy(rhs.inplace_limbs_, rhs.inplace_limbs_ + integer_holder::inplaced_size(rlimb), inplace_limbs_);
            }
            integer_holder::ctl_limb(inplace_limbs_) = rlimb;
        } else {
            auto [rhs_ldata, rhs_limbs] = rhs.allocated_data_and_limbs();
            
            if (rhs_ldata->size < N || (rhs_ldata->size == N && !(rhs_limbs[rhs_ldata->size - 1] & ~last_significand_limb_mask))) {
                // use inplace allocation
                std::copy(rhs_limbs, rhs_limbs + rhs_ldata->size, inplace_limbs_);
                // When rhs_ldata->size < N, the copy above doesn't touch every element of
                // inplace_limbs_ -- in particular, for size == 0 (an allocated-but-zero rhs) it
                // touches none of them, leaving ctl_limb(inplace_limbs_) (== inplace_limbs_[N-1])
                // uninitialized right up until inplaced_set_masks reads it (`ctl & last_significand_
                // limb_mask`, intending to preserve the just-copied value bits) -- reading garbage
                // instead. init_copy (below) already guards this exact case the same way; mirror it.
                if (N > rhs_ldata->size) integer_holder::ctl_limb(inplace_limbs_) = 0;
                inplaced_set_masks(rhs_ldata->size, rhs_ldata->sign ? -1 : 1);
            } else {
                LimbT* limbsdata = allocate(rhs_ldata->size + limbs_data_sizeof_in_limbs);
                std::copy(rhs_limbs, rhs_limbs + rhs_ldata->size, limbsdata + limbs_data_sizeof_in_limbs);
                detail::limbs_data * ldata = new (limbsdata) detail::limbs_data{ *rhs_ldata };
                ldata->allocated_size = (uint32_t)rhs_ldata->size;
                set_allocated(ldata);
            }
        }
    }

    template <size_t N2, typename AllocT>
    integer_holder(integer_holder<LimbT, N2, AllocT> const& rhs)
        : allocator_type{ static_cast<AllocT const&>(rhs) }
    {
        using rhs_t = integer_holder<LimbT, N2, AllocT>;
        LimbT ctl = rhs.ctl_limb();
        if (rhs_t::is_inplaced(ctl)) {
            LimbT const* rhs_limbs = rhs.inplace_limbs_;
            if constexpr (N2 == 1) {
                static_assert(N != 1);
                inplace_limbs_[0] = rhs_limbs[0] & rhs_t::last_significand_limb_mask;
                integer_holder::ctl_limb(inplace_limbs_) = in_place_mask | (rhs_t::inplaced_is_negative(ctl) ? sign_mask : 0);
            } else {
                size_t sz = rhs_t::inplaced_size(ctl);
                init_copy<N >= N2>(rhs_limbs, sz, rhs_t::inplaced_is_negative(ctl) ? -1 : 1, sz == N2 ? rhs_t::last_significand_limb_mask : no_mask);
            }
        } else {
            auto [rhs_ldata, rhs_limbs] = rhs.allocated_data_and_limbs();
            size_t sz = rhs_ldata->size;
            init_copy<false>(rhs_limbs, sz, rhs_ldata->sign ? -1 : 1);
        }
    }

    inline ~integer_holder()
    {
        do_free();
    }

    integer_holder& operator= (integer_holder const&) = delete;
    integer_holder& operator= (integer_holder &&) = delete;

    // initilize by inplace value = 0
    inline void init_zero() noexcept
    {
        inplace_limbs_[N - 1] = in_place_mask;
        if constexpr (N > 1) {
            *inplace_limbs_ = 0;
        }
    }

    // max inplaced value
    void init_abs_max(int sign) noexcept
    {
        LimbT maxlimb = (std::numeric_limits<LimbT>::max)();
        if constexpr (N > 1) {
            std::fill(inplace_limbs_, inplace_limbs_ + N - 1, maxlimb);
        }
        maxlimb &= last_significand_limb_mask | in_place_mask;
        if constexpr (significand_limb_count_bits) {
            maxlimb |= significand_limb_count_mask;
        }
        if (sign < 0) {
            maxlimb |= sign_mask;
        }
        inplace_limbs_[N - 1] = maxlimb;
    }

    // (limbs, size, allocated size, sign)
    inline void init(std::tuple<LimbT*, size_t, size_t, int>&& tpl)
    {
        LimbT* limbsdata;
        auto& [limbs, sz, asz, sign] = tpl;
        if (!limbs) {
            init_zero();
            return;
        }

        if (std::equal_to<LimbT*>()(limbs, inplace_limbs_)) {
            // assert (sz <= N);
            if (sz < N || !(limbs[N - 1] & ~last_significand_limb_mask)) { // sso case
                if (sz) inplaced_set_masks(sz, sign);
                else init_zero();
                return;
            } else { // need allocate
                limbsdata = allocate(sz + limbs_data_sizeof_in_limbs);
                std::memcpy(limbsdata + limbs_data_sizeof_in_limbs, limbs, sz * sizeof(LimbT));
            }
        } else { // libsdata is already allocated, but not initialized
            limbsdata = limbs - limbs_data_sizeof_in_limbs;
        }
        if (!sz) { // normalize zero representation
            assert(asz);
            *limbs = 0;
            ++sz;
        }
        new (limbsdata) limbs_data{ .allocated_size = static_cast<uint32_t>(asz), .sign = (sign < 0) ? 1u : 0, .size = static_cast<uint32_t>(sz) };
        set_allocated(reinterpret_cast<limbs_data*>(limbsdata));
    }

    // sometimes we know that the value must be inplaced (ForceInplaceV = true)
    template <bool ForceInplaceV>
    void init_copy(LimbT const* rhs_limbs, size_t sz, int sign, LimbT most_significant_limb_mask = no_mask)
    {
        if (!sz) {
            init_zero();
        } else if (ForceInplaceV || sz < N || (N == sz && (!(rhs_limbs[sz - 1] & most_significant_limb_mask & ~last_significand_limb_mask)))) {
            std::memcpy(inplace_limbs_, rhs_limbs, sizeof(LimbT) * sz);
            *(inplace_limbs_ + sz - 1) &= most_significant_limb_mask;
            if (N > sz) ctl_limb(inplace_limbs_) = 0;
            inplaced_set_masks(sz, sign);
        } else {
            LimbT* limbsdata = allocate(sz + limbs_data_sizeof_in_limbs);
            LimbT* limbs = limbsdata + limbs_data_sizeof_in_limbs;
            std::memcpy(limbs, rhs_limbs, sizeof(LimbT) * sz);
            limbs[sz - 1] &= most_significant_limb_mask;
            new (limbsdata) limbs_data{ .allocated_size = static_cast<uint32_t>(sz), .sign = (sign < 0) ? 1u : 0, .size = static_cast<uint32_t>(sz) };
            set_allocated(reinterpret_cast<limbs_data*>(limbsdata));
        }
    }

    inline void negate()
    {
        LimbT & ctl = ctl_limb();
        if (is_inplaced(ctl)) {
            ctl ^= sign_mask;
        } else {
            allocated_data()->sign ^= 1;
        }
    }
    
    inline LimbT const* laundered_data() const noexcept { return std::launder(inplace_limbs_); }
    inline LimbT* laundered_data() noexcept { return std::launder(inplace_limbs_); }

    inline static LimbT& ctl_limb(LimbT * data) noexcept { return data[N - 1]; }
    inline static LimbT ctl_limb(LimbT const* data) noexcept { return data[N - 1]; }

    // ctl limb is the last limb
    // 'no launder' optimization for the case if the last limb is not overwritten by a pointer to limbs_data
    inline LimbT& ctl_limb() noexcept
    {
        if constexpr (overwritten_limb_flag) {
            LimbT& r = ctl_limb(laundered_data());
            return is_inplaced(r) ? ctl_limb(inplace_limbs_) : r;
        } else return ctl_limb(inplace_limbs_);
    }
    inline LimbT ctl_limb() const noexcept
    {
        if constexpr (overwritten_limb_flag) return ctl_limb(laundered_data());
        else return ctl_limb(inplace_limbs_);
    }

    inline static bool is_inplaced(LimbT ctl) noexcept { return !!(ctl & in_place_mask); }
    inline bool is_inplaced() const noexcept { return is_inplaced(ctl_limb()); }

    inline LimbT const* data() const noexcept
    {
        LimbT const* laundered_limbs = laundered_data();
        LimbT ctl = ctl_limb(laundered_limbs);
        // do not launder limbs if they store inplace data
        return is_inplaced(ctl) ? inplace_limbs_ : laundered_limbs;
    }

    inline LimbT * data() noexcept
    {
        LimbT * laundered_limbs = laundered_data();
        LimbT ctl = ctl_limb(laundered_limbs);
        // do not launder limbs if they store inplace data
        return is_inplaced(ctl) ? inplace_limbs_ : laundered_limbs;
    }

    inline static bool inplaced_is_negative(LimbT ctl) noexcept { return !!(ctl & sign_mask); }
    inline bool inplaced_is_negative() const noexcept { return inplaced_is_negative(ctl_limb()); }
        
    inline static size_t inplaced_size(LimbT ctl) noexcept
    {
        if constexpr (significand_limb_count_bits) {
            return 1 + ((ctl & significand_limb_count_mask) >> (limb_bits - significand_limb_count_bits - 2)); // 2 bits are sso and sign bits
        } else {
            return 1;
        }
    }
    inline size_t inplaced_size() const noexcept { return inplaced_size(ctl_limb()); }

    // returns count of first used inplace_limbs_. ctl limb isn't taken into account if it doesn't contain value bits
    inline static size_t raw_significant_size(LimbT ctl)
    {
        if (is_inplaced(ctl)) return inplaced_size(ctl);
        return sizeof(limbs_data*) / sizeof(LimbT); // limbs used to store the pointer to limbs_data
    }

    inline std::span<const LimbT> inplaced_copy_significand_limbs(std::span<LimbT> buff) const
    {
        size_t cnt = (std::min)(buff.size(), inplaced_size());
        std::copy(inplace_limbs_, inplace_limbs_ + cnt, buff.data());
        if (N == cnt) {
            buff[N - 1] &= last_significand_limb_mask;
        }
        return { buff.data(), cnt };
    }

    inline void inplaced_set_masks(size_t sz, int sign) noexcept
    {
        // limbs[N - 1] is 0 or the last limb
        LimbT mask = in_place_mask | (sign < 0 ? sign_mask : 0);
        if constexpr (significand_limb_count_bits) {
            mask |= static_cast<LimbT>(sz - 1) << (limb_bits - 2 - significand_limb_count_bits);
        }
        LimbT& ctl = integer_holder::ctl_limb(inplace_limbs_);
        ctl = (ctl & last_significand_limb_mask) | mask;
    }

    inline static void inplaced_truncate(LimbT& ctl, size_t sz) noexcept
    {
        assert(sz <= N);
        LimbT cnt_fragment = static_cast<LimbT>(sz - 1) << (limb_bits - 2 - significand_limb_count_bits);
        ctl = (ctl & ~significand_limb_count_mask) | cnt_fragment;
    }

    inline static void inplaced_set_high_limb(LimbT& ctl, LimbT l) noexcept
    {
        assert(l <= last_significand_limb_mask);
        ctl = (ctl & ~last_significand_limb_mask) | l;
    }

    void set_allocated(limbs_data * limbsdata)
    {
        static_assert(std::endian::native == std::endian::little, "unsupported endianness");

        if constexpr (!overwritten_limb_flag) {
            *std::launder(reinterpret_cast<limbs_data**>(inplace_limbs_)) = limbsdata;
            inplace_limbs_[N - 1] = static_cast<LimbT>(~in_place_mask); // reset inplace bit
        } else {
            // litle endian case
            *std::launder(reinterpret_cast<uintptr_t*>(inplace_limbs_)) = std::rotr(reinterpret_cast<uintptr_t>(limbsdata), 1);
        }
    }

    inline limbs_data* allocated_data() noexcept
    {
        if constexpr (!overwritten_limb_flag) {
            return *std::launder(reinterpret_cast<limbs_data**>(inplace_limbs_));
        } else {
            return reinterpret_cast<limbs_data*>(std::rotl(*std::launder(reinterpret_cast<uintptr_t*>(inplace_limbs_)), 1));
        }
    }

    inline std::tuple<limbs_data const*, LimbT const*> allocated_data_and_limbs() const
    {
        limbs_data const* ldata;
        if constexpr (!overwritten_limb_flag) {
            ldata = *std::launder(reinterpret_cast<limbs_data const* const*>(inplace_limbs_));
        } else {
            ldata = reinterpret_cast<limbs_data const*>(std::rotl(*std::launder(reinterpret_cast<uintptr_t const*>(inplace_limbs_)), 1));
        }

        LimbT const* limbs = reinterpret_cast<LimbT const*>(ldata) + limbs_data_sizeof_in_limbs;
        return std::tuple{ ldata, limbs };
    }

    inline std::tuple<limbs_data*, LimbT*> allocated_data_and_limbs()
    {
        limbs_data* ldata = allocated_data();
        LimbT* limbs = reinterpret_cast<LimbT*>(ldata) + limbs_data_sizeof_in_limbs;
        return std::tuple{ ldata, limbs };
    }

    inline std::span<const LimbT> allocated_limbs() const
    {
        auto [ldata, limbs] = allocated_data_and_limbs();
        return { limbs, ldata->size };
    }

    inline bool allocated_is_negative() const
    {
        auto [ldata, _] = allocated_data_and_limbs();
        return !!ldata->sign;
    }

    inline bool is_negative() const noexcept
    {
        LimbT ctl = ctl_limb();
        return is_inplaced(ctl) ? inplaced_is_negative(ctl) : allocated_is_negative();
    }

    bool is_zero() const noexcept
    {
        LimbT ctl = ctl_limb();
        if (is_inplaced(ctl)) {
            return inplaced_size(ctl) == 1 && ((N == 1 && !(inplace_limbs_[0] & last_significand_limb_mask)) || (N > 1 && !inplace_limbs_[0]));
        } else {
            auto limbs = allocated_limbs();
            return std::find_if(limbs.rbegin(), limbs.rend(), [](LimbT l) { return !!l; }) == limbs.rend();
        }
    }

    void swap(integer_holder & rhs) noexcept
    {
        LimbT& llimb = ctl_limb();
        LimbT& rlimb = rhs.ctl_limb();
        if (integer_holder::is_inplaced(llimb)) {
            if (!integer_holder::is_inplaced(rlimb)) return inplaced_swap_with_limbs_data(llimb, rhs);
        } else if (integer_holder::is_inplaced(rlimb)) {
            return rhs.inplaced_swap_with_limbs_data(rlimb, *this);
        } else {
            return swap_limbs_data(rhs);
        }
        // both inplace
        // trying valgrind friendly
        
        size_t lsz = integer_holder::inplaced_size(llimb);
        size_t rsz = integer_holder::inplaced_size(rlimb);
        size_t common_sz = (std::min)(lsz, rsz);
        
        LimbT* llimbs = inplace_limbs_;
        LimbT* rlimbs = rhs.inplace_limbs_;
        LimbT* llimbs_end = llimbs + common_sz;
        while (llimbs != llimbs_end) {
            std::swap(*llimbs++, *rlimbs++);
        }

        if (lsz > rsz) {
            std::copy(llimbs, inplace_limbs_ + (std::min)(lsz, N - 1), rlimbs);
        } else if (rsz > lsz) {
            std::copy(rlimbs, rhs.inplace_limbs_ + (std::min)(rsz, N - 1), llimbs);
        }
        if (common_sz < N) {
            std::swap(llimb, rlimb);
        }
    }

private:
    inline void swap_limbs_data(integer_holder & rhs) noexcept
    {
        limbs_data* self_ld = allocated_data();
        set_allocated(rhs.allocated_data());
        rhs.set_allocated(self_ld);
    }

    void inplaced_swap_with_limbs_data(LimbT ctl, integer_holder & rhs) noexcept
    {
        limbs_data* rhs_ld = rhs.allocated_data();
        size_t sz = inplaced_size(ctl);
        std::memcpy(rhs.inplace_limbs_, inplace_limbs_, sz * sizeof(LimbT));
        if (sz < N) {
            integer_holder::ctl_limb(rhs.inplace_limbs_) = ctl;
        }
        set_allocated(rhs_ld);
    }

public:
    // [limbs, high limb mask, sign]
    [[nodiscard]] inline std::tuple<std::span<const LimbT>, LimbT, int> decompose() const noexcept
    {
        LimbT ctl = ctl_limb();
        if (is_inplaced(ctl)) {
            int sign = inplaced_is_negative(ctl) ? -1 : 1;
            if constexpr (N == 1) {
                return { std::span{ inplace_limbs_, N }, last_significand_limb_mask, sign };
            } else {
                auto sz = inplaced_size(ctl);
                return { std::span{ inplace_limbs_, sz }, sz != N ? no_mask : last_significand_limb_mask, sign };
            }
        } else {
            auto [ldata, limbs] = allocated_data_and_limbs();
            return { std::span{ limbs, ldata->size }, no_mask, ldata->sign ? -1 : 1 };
        }
    }

    std::pair<LimbT, std::span<const LimbT>> limbs() const noexcept
    {
        LimbT ctl = ctl_limb();
        if (is_inplaced(ctl)) {
            if constexpr (N == 1) {
                return { ctl & last_significand_limb_mask, {} };
            } else {
                if (auto sz = inplaced_size(ctl); sz != N) {
                    return { 0, std::span{ inplace_limbs_, sz } };
                } else {
                    return { ctl & last_significand_limb_mask, std::span{ inplace_limbs_, N - 1 } };
                }
            }
        } else {
            auto [ldata, limbs] = allocated_data_and_limbs();
            return { 0, std::span{limbs, ldata->size} };
        }
    }

    inline std::pair<LimbT, std::span<LimbT>> limbs() noexcept
    {
        auto[l, sp] = std::as_const(*this).limbs();
        return { l, std::span{const_cast<LimbT*>(sp.data()), sp.size()} };
    }

    inline basic_integer_view<LimbT> significand() const noexcept
    {
        LimbT ctl = ctl_limb();
        if (is_inplaced(ctl)) {
            int sign = inplaced_is_negative(ctl) ? -1 : 1;
            size_t sz = inplaced_size(ctl);
            if (sz < N) { // no overlapping with ctl bits
                return basic_integer_view<LimbT>{std::span{inplace_limbs_, sz}, sign};
            }
            return basic_integer_view<LimbT>{std::span{ inplace_limbs_, sz }, sign, last_limb_mask_bits};
        } else {
            auto [ldata, limbs] = allocated_data_and_limbs();
            return basic_integer_view<LimbT>{std::span{ limbs, ldata->size }, ldata->sign ? -1 : 1 };
        }
    }

    //template <typename FunctorT>
    //inline decltype(auto) with_view(FunctorT const& ftor) const
    //{
    //    LimbT ctl = ctl_limb();
    //    if (is_inplaced(ctl)) {
    //        int sign = inplaced_is_negative(ctl) ? -1 : 1;
    //        size_t sz = inplaced_size(ctl);
    //        if (sz < N) { // no overlapping with ctl bits
    //            return ftor(basic_integer_view{ std::span{inplace_limbs_, sz}, sign });
    //        }
    //        LimbT tmp_buff[N];
    //        return ftor(basic_integer_view<LimbT>{ inplaced_copy_significand_limbs(tmp_buff), sign });
    //    } else {
    //        auto [ldata, limbs] = allocated_data_and_limbs();
    //        return ftor(basic_integer_view{ std::span{limbs, ldata->size}, ldata->sign ? -1 : 1 });
    //    }
    //}

    // no reenterable code (hacking a bit)
    //template <typename FunctorT>
    //inline decltype(auto) with_view2(FunctorT const& ftor)
    //{
    //    LimbT ctl = ctl_limb();
    //    if (is_inplaced(ctl)) {
    //        int sign = inplaced_is_negative(ctl) ? -1 : 1;
    //        size_t sz = inplaced_size(ctl);
    //        if (sz < N) { // no overlapping with ctl bits
    //            return ftor(basic_integer_view{ std::span{inplace_limbs_, sz}, sign });
    //        }
    //        inplace_limbs_[N - 1] = ctl & last_significand_limb_mask;
    //        SCOPE_EXIT([this, ctl] { inplace_limbs_[N - 1] = ctl; });
    //        return ftor(basic_integer_view<LimbT>{ std::span{ inplace_limbs_, sz }, sign });
    //    } else {
    //        auto [ldata, limbs] = allocated_data_and_limbs();
    //        return ftor(basic_integer_view{ std::span{limbs, ldata->size}, ldata->sign ? -1 : 1 });
    //    }
    //}

    void do_move(integer_holder & rhs) noexcept
    {
        LimbT* rlimbs = rhs.data();
        LimbT& rctllimb = integer_holder::ctl_limb(rlimbs);
        size_t rsz = integer_holder::raw_significant_size(rctllimb);

        std::memcpy(inplace_limbs_, rlimbs, rsz * sizeof(LimbT));
        
        if (rsz < N) {
            integer_holder::ctl_limb(inplace_limbs_) = rctllimb;
        }
        rctllimb = in_place_mask; // rhs can contain a garbage value after this
    }

    template <size_t N2, typename AllocT>
    void do_move(integer_holder<LimbT, N2, AllocT>& rhs)
    {
        using rhs_t = integer_holder<LimbT, N2, AllocT>;
        LimbT& rhs_ctl = rhs.ctl_limb();
        if (!rhs_t::is_inplaced(rhs_ctl)) {
            limbs_data* ldata = rhs.allocated_data();
            set_allocated(ldata);
            rhs_ctl = in_place_mask; // rhs can contain a garbage value after this
            return;
        } else {
            size_t rsz = rhs_t::inplaced_size(rhs_ctl);
            init_copy<false>(rhs.inplace_limbs_, rsz, rhs_t::inplaced_is_negative(rhs_ctl) ? -1 : 1, rsz < N2 ? rhs_t::no_mask : rhs_t::last_significand_limb_mask);
        }
    }

    inline void do_free() noexcept
    {
        LimbT ctl = ctl_limb();
        if (!is_inplaced(ctl)) {
            detail::limbs_data* ldata = allocated_data();
            deallocate(reinterpret_cast<LimbT*>(ldata), ldata->allocated_size + limbs_data_sizeof_in_limbs);
        }
    }
};

template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
struct integer_holder_configurator
{
    static constexpr size_t expected_sizeof = (N * sizeof(LimbT) + sizeof(void*) - 1) & ~size_t(sizeof(void*) - 1); // a multiple of the pointer size
    static constexpr size_t actualN = expected_sizeof / sizeof(LimbT);
    using allocator_type = std::allocator_traits<AllocatorT>::template rebind_alloc<LimbT>;
    using alloc_holder = detail::integer_holder<LimbT, actualN, allocator_type>;
};

template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
std::exception_ptr from_integer_string(integer_holder<LimbT, N, AllocatorT>& dh, std::string_view & str, int base = 0)
{
    //using storage_type = integer_holder<LimbT, N, AllocatorT>;
    std::string_view orig_str = str;

    auto opt_tpl = base ? 
          to_limbs<LimbT>(str, base, dh.inplace_allocator())
        : to_limbs<LimbT>(str, dh.inplace_allocator());

    if (!opt_tpl.has_value()) {
        std::string error;
        try { std::rethrow_exception(opt_tpl.error()); } catch (std::exception const& e) { error = e.what(); }
        return std::make_exception_ptr(std::invalid_argument((std::ostringstream{} << "string '"sv << orig_str << "' cannot be parsed as an integer, " << error).str()));
    }

    try {
        dh.init(std::move(*opt_tpl));
    } catch (std::bad_alloc const& e) {
        return std::make_exception_ptr(std::invalid_argument((std::ostringstream{} << "can't allocate an integer storage for '" << orig_str << "', error: " << e.what()).str()));
    } catch (...) {
        return std::current_exception();
    }

    return nullptr;
}

} // namespace numetron::detail

namespace numetron {

using namespace std::string_view_literals;

template <std::unsigned_integral LimbT, size_t N = 1, typename AllocatorT = std::allocator<LimbT>>
class basic_integer
{
    using configurator_t = detail::integer_holder_configurator<LimbT, N, AllocatorT>;
    static constexpr size_t actualN = configurator_t::actualN;
    using allocator_type = typename configurator_t::allocator_type;
    
    using alloc_traits_t = std::allocator_traits<allocator_type>;

    template <std::unsigned_integral LimbT2, size_t N2, typename AllocatorT2>
    friend class basic_integer;

    using alloc_holder = detail::integer_holder<LimbT, actualN, allocator_type>;

    alloc_holder aholder_;

public:
    basic_integer() = default;
    ~basic_integer() = default;

    using storage_type = alloc_holder; // for debug

    explicit basic_integer(basic_integer_view<LimbT> const& rhs, AllocatorT const& alloc = AllocatorT{})
        : aholder_{ rhs, alloc }
    {}

    template <std::unsigned_integral ForeignLimbT>
    explicit basic_integer(basic_integer_view<ForeignLimbT> const& /*rhs*/, AllocatorT const& alloc = AllocatorT{})
        : aholder_{ [](alloc_holder& h) noexcept { h.init_zero(); }, alloc }
    {
        throw std::runtime_error("basic_integer with foreign LimbT");
    }

    template <std::integral T>
    basic_integer(T value, AllocatorT const& alloc = AllocatorT{})
        : aholder_{ value, alloc }
    {}

    // Exact integer value of a finite, whole-number floating value, via IEEE754 binary decomposition
    // (frexp/ldexp) -- exact because it only ever scales the exact mantissa by a power of *2* (native
    // to the float's own representation), never a lossy round-trip through the source type's own
    // arithmetic. Throws for non-finite or fractional input: silently truncating here would defeat the
    // point of an "exact" constructor -- callers wanting lossy truncation should go through a numeric
    // cast instead.
    template <std::floating_point T>
    explicit basic_integer(T value, AllocatorT const& alloc = AllocatorT{})
        : aholder_{ alloc } // init_zero
    {
        if (!std::isfinite(value) || std::trunc(value) != value) {
            throw std::invalid_argument("basic_integer: value is not a finite whole number");
        }
        if (value == T{ 0 }) return;
        int bexp;
        T mantissa = std::frexp(value, &bexp); // value == mantissa * 2^bexp, |mantissa| in [0.5, 1)
        auto mantissa_int = static_cast<std::int64_t>(std::ldexp(mantissa, std::numeric_limits<T>::digits)); // exact
        *this = basic_integer{ mantissa_int, alloc };
        int shift = bexp - std::numeric_limits<T>::digits;
        if (shift >= 0) *this <<= static_cast<size_t>(shift);
        else *this >>= static_cast<unsigned int>(-shift);
    }

    explicit basic_integer(std::string_view str, int base = 0, AllocatorT const& alloc = AllocatorT{}) // base=0 means autodetection
        : aholder_{ [](alloc_holder& h) noexcept { h.init_zero(); }, alloc }
    {
        std::string_view orig_str = str;
        if (auto eptr = from_integer_string(aholder_, str, base); eptr) {
            std::rethrow_exception(eptr);
        } else if (!str.empty()) {
            throw std::invalid_argument((std::ostringstream() << "can't parse string '"sv << orig_str << "' as an integer, stopped at: '"sv << str << '\'').str());
        }
    }

    inline allocator_type& allocator() noexcept { return aholder_; }
    inline allocator_type const& allocator() const noexcept { return aholder_; }

    static std::expected<basic_integer, std::exception_ptr> from_string(std::string_view & str, int base = 0, AllocatorT const& alloc = AllocatorT{}) noexcept
    {
        basic_integer result{ 0, alloc };
        if (auto eptr = from_integer_string(result.aholder_, str, base); eptr) {
            return std::unexpected(eptr);
        }
        return std::move(result);
    }

    template <typename BuilderT>
    requires(requires{ std::declval<BuilderT const&>()(std::declval<alloc_holder&>()); })
    explicit inline basic_integer(BuilderT const& iftor, AllocatorT const& alloc = AllocatorT{})
        : aholder_{ iftor, alloc }
    {}

    basic_integer(basic_integer const& rhs)
        : aholder_{ rhs.aholder_ }
    {}

    template <size_t N2, typename AllocatorT2>
    inline basic_integer(basic_integer<LimbT, N2, AllocatorT2> const& rhs)
        : aholder_{ rhs.aholder_ }
    {}

    inline basic_integer(basic_integer && rhs) noexcept
        : aholder_{ std::move(rhs.aholder_) }
    {}

    template <size_t N2, typename AllocatorT2>
    inline basic_integer(basic_integer<LimbT, N2, AllocatorT2> && rhs)
        : aholder_{ std::move(rhs.allocator()) }
    {
        aholder_.do_move(rhs.aholder_);
    }

    template <size_t N2, typename AllocatorT2>
    inline explicit basic_integer(detail::integer_holder<LimbT, N2, AllocatorT2> && rhs)
        : aholder_{ std::move(rhs) }
    {}

    // BuilderT: (alloc_holder)->void
    template <typename BuilderT>
    requires(requires{ std::declval<BuilderT const&>()(std::declval<alloc_holder&>()); })
    inline basic_integer build_new(BuilderT const& builder) const
    {
        return basic_integer{ builder, allocator() };
    }

    inline static basic_integer inplace_max()
    {
        return basic_integer{[](alloc_holder& h) { h.init_abs_max(1); }};
    }

    inline static basic_integer inplace_min()
    {
        return basic_integer{[](alloc_holder& h) { h.init_abs_max(-1); }};
    }

    inline basic_integer& operator=(basic_integer_view<LimbT> const& rhs)
    {
        return this->operator=(basic_integer{ rhs });
    }

    template <std::integral T>
    inline basic_integer& operator=(T value)
    {
        return this->operator=(basic_integer{ value });
    }

    inline basic_integer& operator=(basic_integer const& rhs)
    {
        alloc_holder tmp{ rhs.aholder_ };
        aholder_.swap(tmp);
        return *this;
    }

    basic_integer& operator=(basic_integer && rhs) noexcept
    {
        aholder_.do_free();
        allocator() = std::move(rhs.allocator());
        aholder_.do_move(rhs.aholder_);
        return *this;
    }

    explicit operator bool() const
    {
        return !aholder_.is_zero();
    }

    inline operator basic_integer_view<LimbT>() const
    {
        return aholder_.significand();
    }

    template <std::integral T>
    inline explicit operator T() const
    {
        return (T)aholder_.significand();
    }

    template <std::floating_point T>
    inline explicit operator T() const
    {
        return (T)aholder_.significand();
    }

    template <std::integral T>
    bool is_fit() const noexcept
    {
        return aholder_.significand().template is_fit<T>();
    }

    basic_integer operator- () const
    {
        basic_integer result{ *this };
        result.negate();
        return result;
    }
    
    template <std::integral TermT>
    inline basic_integer& operator+= (TermT r) { *this = *this + r; return *this; }
    inline basic_integer& operator+= (basic_integer_view<LimbT> r) { *this = *this + r; return *this; }
    inline basic_integer& operator+= (basic_integer const& r) { *this = *this + r; return *this; }

    template <std::integral TermT>
    inline basic_integer& operator-= (TermT r) { *this = *this - r; return *this; }
    inline basic_integer& operator-= (basic_integer_view<LimbT> r) { *this = *this - r; return *this; }
    inline basic_integer& operator-= (basic_integer const& r) { *this = *this - r; return *this; }

    template <std::integral TermT>
    inline basic_integer& operator|= (TermT r) { *this = *this | r; return *this; }
    inline basic_integer& operator|= (basic_integer_view<LimbT> r) { *this = *this | r; return *this; }
    inline basic_integer& operator|= (basic_integer const& r) { *this = *this | r; return *this; }

    template <std::integral TermT>
    inline basic_integer& operator^= (TermT r) { *this = *this ^ r; return *this; }
    inline basic_integer& operator^= (basic_integer_view<LimbT> r) { *this = *this ^ r; return *this; }
    inline basic_integer& operator^= (basic_integer const& r) { *this = *this ^ r; return *this; }

    template <std::integral TermT>
    inline basic_integer& operator&= (TermT r) { *this = *this & r; return *this; }
    inline basic_integer& operator&= (basic_integer_view<LimbT> r) { *this = *this & r; return *this; }
    inline basic_integer& operator&= (basic_integer const& r) { *this = *this & r; return *this; }

    template <std::integral MultiplierT>
    inline basic_integer& operator*= (MultiplierT r) { *this = *this * r; return *this; }
    inline basic_integer& operator*= (basic_integer_view<LimbT> r) { *this = *this * r; return *this; }
    inline basic_integer& operator*= (basic_integer const& r) { *this = *this * r; return *this; }

    // Computes l*r into *this, reusing *this's own existing storage when it is already large
    // enough instead of always allocating a fresh result the way plain operator*/operator*=
    // do (both build a brand-new value on every call). Mirrors GMP's mpz_mul(rop, op1, op2),
    // whose rop keeps its buffer across repeated calls -- useful for a fixed accumulator/result
    // reused across a loop of multiplications (see bench/mul_bench.cpp).
    //
    // *this must not alias l or r: the destination can't safely be overwritten while it is
    // still being read as an input, so that case falls back to the always-correct allocating
    // path used by operator*= instead.
    template <size_t LN2, typename AllocatorLT2, size_t RN2, typename AllocatorRT2>
    basic_integer& assign_mul(basic_integer<LimbT, LN2, AllocatorLT2> const& l, basic_integer<LimbT, RN2, AllocatorRT2> const& r)
    {
        if (static_cast<void const*>(this) == static_cast<void const*>(&l) ||
            static_cast<void const*>(this) == static_cast<void const*>(&r)) {
            return assign_mul_general(l, r);
        }

        // Small operands and a heap buffer here already big enough (the reused result of a
        // loop): the basecase straight into it, then its size and sign -- without mul()'s tuple,
        // the reuse allocator, init() and its fixups (2.6 / 4.5 ns of a 4 x 4 product on GCC /
        // MSVC). Anything else takes the general path below.
        if constexpr (sizeof(LimbT) == 8) {
            if (!alloc_holder::is_inplaced(aholder_.ctl_limb())) {
                constexpr LimbT no_mask = (std::numeric_limits<LimbT>::max)();
                using lholder_t = std::remove_cvref_t<decltype(l.aholder_)>;
                using rholder_t = std::remove_cvref_t<decltype(r.aholder_)>;
                // A square of a value on the heap (the same object on both sides): one header to
                // read, no operand order, sizes or sign to settle -- ~1 ns of a 4-limb square.
                if (static_cast<void const*>(&l) == static_cast<void const*>(&r) && !lholder_t::is_inplaced(l.aholder_.ctl_limb())) {
                    auto [ldata, u] = l.aholder_.allocated_data_and_limbs();
                    const size_t n = ldata->size;
                    auto [data, limbs] = aholder_.allocated_data_and_limbs();
                    if (n < limb_arithmetic::basecase_limit() && data->allocated_size >= 2 * n) {
                        LimbT* re;
                        if (n == 1) {
                            auto [h, lo] = arithmetic::umul1(u[0], u[0]);
                            limbs[0] = lo;
                            limbs[1] = h;
                            re = limbs + 2;
                        } else if (n == 2) { // inline, as the product: cheaper than the kernel's call
                            re = limb_arithmetic::umul_basecase_2x<LimbT>(u[0], u[1], u[0], u[1], limbs);
                        } else {
                            re = limb_arithmetic::usqr_basecase(u, n, limbs);
                        }
                        while (re != limbs && !*(re - 1)) --re;
                        size_t sz = static_cast<size_t>(re - limbs);
                        if (!sz) { // the zero representation init() makes
                            *limbs = 0;
                            sz = 1;
                        }
                        data->size = static_cast<uint32_t>(sz);
                        if (data->sign) data->sign = 0u; // see below
                        return *this;
                    }
                }
                LimbT const* u;
                LimbT const* v;
                size_t un, vn;
                LimbT umask = no_mask, vmask = no_mask;
                bool negative;
                bool eligible = true;
                if (!lholder_t::is_inplaced(l.aholder_.ctl_limb()) && !rholder_t::is_inplaced(r.aholder_.ctl_limb())) {
                    // both on the heap: their headers directly (cheaper than decompose())
                    auto [ldata, ul] = l.aholder_.allocated_data_and_limbs();
                    auto [rdata, vl] = r.aholder_.allocated_data_and_limbs();
                    u = ul; un = ldata->size;
                    v = vl; vn = rdata->size;
                    negative = ldata->sign != rdata->sign;
                } else {
                    // a masked top limb (a value in place) only on a single-limb operand
                    auto [us, lm, ls] = l.decompose();
                    auto [vs, rm, rs] = r.decompose();
                    u = us.data(); un = us.size(); umask = lm;
                    v = vs.data(); vn = vs.size(); vmask = rm;
                    negative = ls != rs;
                    eligible = (umask == no_mask || un == 1) && (vmask == no_mask || vn == 1);
                }
                if (un < vn) {
                    std::swap(u, v);
                    std::swap(un, vn);
                    std::swap(umask, vmask);
                }
                if (eligible && vn < limb_arithmetic::basecase_limit()) {
                    auto [data, limbs] = aholder_.allocated_data_and_limbs();
                    if (data->allocated_size >= un + vn) {
                        LimbT* re;
                        if (un == 1) { // and vn == 1
                            auto [h, lo] = arithmetic::umul1(u[0] & umask, v[0] & vmask);
                            limbs[0] = lo;
                            limbs[1] = h;
                            re = limbs + 2;
                        } else if (un == 2) {
                            re = limb_arithmetic::umul_basecase_2x<LimbT>(u[0], u[1], v[0] & vmask, vn == 2 ? v[1] : LimbT{ 0 }, limbs);
                        } else if (vmask != no_mask) { // vn == 1
                            // a row of its own rather than the basecase on &v0: a local whose
                            // address goes to a call gave this function GCC's stack protector
                            // (-fstack-protector-strong), which every small product paid for
                            const LimbT v0 = v[0] & vmask;
                            LimbT c = 0;
                            for (size_t i = 0; i < un; ++i) {
                                auto [h, lo] = arithmetic::umul1(u[i], v0);
                                limbs[i] = arithmetic::uadd1ca(lo, c, h);
                                c = h;
                            }
                            limbs[un] = c;
                            re = limbs + un + 1;
                        } else if (u == v && un == vn) { // a square (l and r the same value)
                            re = limb_arithmetic::usqr_basecase(u, un, limbs);
                        } else {
                            re = limb_arithmetic::umul_basecase(u, un, v, vn, limbs);
                        }
                        while (re != limbs && !*(re - 1)) --re;
                        size_t sz = static_cast<size_t>(re - limbs);
                        if (!sz) { // the zero representation init() makes, never negative
                            *limbs = 0;
                            sz = 1;
                            negative = false;
                        }
                        data->size = static_cast<uint32_t>(sz);
                        // Only when it changes: the sign shares a word with allocated_size, which
                        // the next call reads first, and a byte stored into it stalls that load.
                        if (data->sign != static_cast<uint32_t>(negative)) data->sign = negative ? 1u : 0u;
                        return *this;
                    }
                }
            } else {
                // The result in place: single-limb factors whose product stays in place too (small
                // integers, the commonest case of all).
                auto [us, lm, ls] = l.decompose();
                auto [vs, rm, rs] = r.decompose();
                if (us.size() == 1 && vs.size() == 1) {
                    auto [h, lo] = arithmetic::umul1(us[0] & lm, vs[0] & rm);
                    if (!h && (actualN > 1 || !(lo & ~alloc_holder::last_significand_limb_mask))) {
                        if (lo) aholder_.template init_copy<true>(&lo, 1, ls != rs ? -1 : 1);
                        else aholder_.init_zero();
                        return *this;
                    }
                }
            }
        }
        return assign_mul_general(l, r);
    }

private:
    // assign_mul() for everything its fast paths above don't take (and for aliased operands).
    // Out of line: inlined, its stack buffers gave assign_mul() a large frame with MSVC's /GS
    // cookie check, which every small product paid for (VTune, 2026-09-27).
    template <size_t LN2, typename AllocatorLT2, size_t RN2, typename AllocatorRT2>
    NUMETRON_NOINLINE basic_integer& assign_mul_general(basic_integer<LimbT, LN2, AllocatorLT2> const& l, basic_integer<LimbT, RN2, AllocatorRT2> const& r)
    {
        if (static_cast<void const*>(this) == static_cast<void const*>(&l) ||
            static_cast<void const*>(this) == static_cast<void const*>(&r)) {
            *this = l * r;
            return *this;
        }

        auto alloc = aholder_.reuse_allocator();
        aholder_.init(limb_arithmetic::mul(l.decompose(), r.decompose(), alloc));
        alloc.fixup_allocated_size();
        alloc.free_old_if_replaced();

        return *this;
    }

public:

    template <std::integral DividerT>
    inline basic_integer& operator/= (DividerT r) { *this = *this / r; return *this; }
    inline basic_integer& operator/= (basic_integer_view<LimbT> r) { *this = *this / r; return *this; }
    inline basic_integer& operator/= (basic_integer const& r) { *this = *this / r; return *this; }

    template <std::integral DividerT>
    inline basic_integer& operator%= (DividerT r) { *this = *this % r; return *this; }
    inline basic_integer& operator%= (basic_integer_view<LimbT> r) { *this = *this % r; return *this; }
    inline basic_integer& operator%= (basic_integer const& r) { *this = *this % r; return *this; }

    template <std::unsigned_integral ShiftOperandT>
    inline basic_integer& operator<<= (ShiftOperandT r) { *this = *this << r; return *this; }

    template <std::unsigned_integral ShiftOperandT>
    inline basic_integer& operator>>= (ShiftOperandT r) { *this = *this >> r; return *this; }

    // return self / divider, r -> self
    basic_integer div_qr(basic_integer_view<LimbT> divider);
    
    inline int sgn() const noexcept { return aholder_.is_zero() ? 0 : (aholder_.is_negative() ? -1 : 1); }

    inline void negate() noexcept
    {
        aholder_.negate();
    }

    inline bool is_negative() const noexcept { return aholder_.is_negative(); }

    inline bool is_inplaced() const noexcept { return aholder_.is_inplaced(); }

    inline LimbT const* raw_data() const noexcept { return aholder_.laundered_data(); }
    inline LimbT * raw_data() noexcept { return aholder_.laundered_data(); }

    // [limbs, high limb mask, sign]
    [[nodiscard]] inline std::tuple<std::span<const LimbT>, LimbT, int> decompose() const noexcept
    {
        return aholder_.decompose();
    }

    inline std::pair<LimbT, std::span<const LimbT>> limbs() const noexcept
    {
        return aholder_.limbs();
    }

    inline size_t size() const noexcept
    {
        auto [hlimb, limbs] = aholder_.limbs();
        return limbs.size() + !!hlimb;
    }

    friend inline void swap(basic_integer & lhs, basic_integer& rhs) noexcept
    {
        lhs.aholder_.swap(rhs.aholder_);
    }

    friend inline std::string to_string(basic_integer const& val, int base = 10, bool show_base = true)
    {
        std::string result;

        LimbT buff[actualN];
        bool reversed = false;
        std::span<const LimbT> limbs = val.is_inplaced() ?
            val.aholder_.inplaced_copy_significand_limbs(std::span{buff}) : val.aholder_.allocated_limbs();
        
        if (val.is_negative()) result.push_back('-');
        if (show_base) {
            switch (base) {
                case 8: result.push_back('0'); break;
                case 16: result.push_back('0'); result.push_back('x'); break;
            }
        }
        size_t offset = result.size();
        to_string(limbs, std::back_inserter(result), reversed, base);
        
        if (reversed) {
            std::reverse(result.begin() + offset, result.end());
        }
        return result;
    }
};


template <typename Elem, typename Traits, std::unsigned_integral LimbT, size_t N, typename AllocatorT>
inline std::basic_ostream<Elem, Traits>& operator <<(std::basic_ostream<Elem, Traits>& os, basic_integer<LimbT, N, AllocatorT> const& iv)
{
    int base;
    int flags = os.flags();
    if (flags & std::ios_base::hex) {
        base = 16;
    } else if (flags & std::ios_base::oct) {
        base = 8;
    } else {
        base = 10;
    }

    return os << to_string(iv, base, flags & std::ios_base::showbase);
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
[[nodiscard]] inline std::strong_ordering operator <=>(basic_integer<LimbT, LN, AllocatorLT> const& lhs, basic_integer<LimbT, RN, AllocatorRT> const& rhs)
{
#if 1
    int res = limb_arithmetic::compare_decomposed<LimbT>(lhs.decompose(), rhs.decompose());
    return res < 0 ? std::strong_ordering::less : (res > 0 ? std::strong_ordering::greater : std::strong_ordering::equal);
#else
    bool is_lhs_neg = lhs.is_negative();
    if (is_lhs_neg && !rhs.is_negative()) return std::strong_ordering::less;
    if (!is_lhs_neg && rhs.is_negative()) return std::strong_ordering::greater;

    auto [last_llimb, llimbs] = lhs.limbs();
    auto [last_rlimb, rlimbs] = rhs.limbs();

    if (!last_llimb) {
        while (!llimbs.empty()) {
            last_llimb = llimbs.back();
            llimbs = llimbs.first(llimbs.size() - 1);
            if (last_llimb) break;
        }
    }

    if (!last_rlimb) {
        while (!rlimbs.empty()) {
            last_rlimb = rlimbs.back();
            rlimbs = rlimbs.first(rlimbs.size() - 1);
            if (last_rlimb) break;
        }
    }

    auto res = last_llimb <=> last_rlimb;
    for (;;) {
        if (res != std::strong_ordering::equal) break;
        res = llimbs.size() <=> rlimbs.size();
        if (res != std::strong_ordering::equal) break;
        if (llimbs.empty()) return std::strong_ordering::equal;
        
        for (LimbT const* le = &llimbs.back(), *re = &rlimbs.back();;) {
            if (res = *le <=> *re; res != std::strong_ordering::equal) break;
            if (le == llimbs.data()) return std::strong_ordering::equal;
            --le; --re;
        }
        break;
    }
    return is_lhs_neg ? 0 <=> res : res;
#endif
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
[[nodiscard]] inline bool operator ==(basic_integer<LimbT, LN, AllocatorLT> const& lhs, basic_integer<LimbT, RN, AllocatorRT> const& rhs)
{
#if 0
    return (lhs <=> rhs) == std::strong_ordering::equal;
#elif 1
    return limb_arithmetic::equal_decomposed<LimbT>(lhs.decompose(), rhs.decompose());
#else
    if ((lhs.is_negative() && !rhs.is_negative()) || (!lhs.is_negative() && rhs.is_negative())) return false;

    auto [last_llimb, llimbs] = lhs.limbs();
    auto [last_rlimb, rlimbs] = rhs.limbs();

    if (!last_llimb) {
        while (!llimbs.empty()) {
            last_llimb = llimbs.back();
            llimbs = llimbs.first(llimbs.size() - 1);
            if (last_llimb) break;
        }
    }

    if (!last_rlimb) {
        while (!rlimbs.empty()) {
            last_rlimb = rlimbs.back();
            rlimbs = rlimbs.first(rlimbs.size() - 1);
            if (last_rlimb) break;
        }
    }

    if (last_llimb != last_rlimb || llimbs.size() != rlimbs.size()) return false;
    return !std::memcmp(llimbs.data(), rlimbs.data(), llimbs.size() * sizeof(LimbT));
#endif
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral RT>
auto operator <=>(basic_integer<LimbT, LN, AllocatorLT> const& lhs, RT rhs)
{
    // 1 + sizeof(RT) / sizeof(LimbT) ensures no dynamic allocation for RT representation in basic_integer
    return lhs <=> basic_integer<LimbT, 1 + sizeof(RT) / sizeof(LimbT), AllocatorLT>{ rhs };
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral RT>
bool operator ==(basic_integer<LimbT, LN, AllocatorLT> const& lhs, RT rhs)
{
    // 1 + sizeof(RT) / sizeof(LimbT) ensures no dynamic allocation for RT representation in basic_integer
    return lhs == basic_integer<LimbT, 1 + sizeof(RT) / sizeof(LimbT), AllocatorLT>{ rhs };
}

template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
inline size_t hash_value(basic_integer<LimbT, N, AllocatorT> const& v) noexcept
{
    return hash_value((basic_integer_view<LimbT>)v);
}

template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
basic_integer<LimbT, N, AllocatorT> basic_integer<LimbT, N, AllocatorT>::div_qr(basic_integer_view<LimbT> divider)
{
    return build_new([this, &divider](auto& qih) {
        auto [sh, sl] = aholder_.limbs();
        size_t ssz = sl.size() + (sh ? 1 : 0);
        if (!ssz) [[unlikely]] {
            qih.init_zero();
            return;
        }
        if (!sh) {
            sh = sl.back();
            sl = sl.first(sl.size() - 1);
        }

        auto [dh, dl] = divider.limbs();
        unsigned int dh_cnt = dh ? 1 : 0;
        size_t dsz = dl.size() + dh_cnt;
        if (dsz > ssz) {
            qih.init_zero();
            return;
        }
        if (!dh) {
            dh = dl.back();
            dl = dl.first(dl.size() - 1);
        }

        auto alloc = qih.inplace_allocator();
        size_t qsz = ssz - dsz + 1;
        std::tuple<LimbT*, size_t, size_t, int> result{
            alloc.allocate(qsz),
            0, qsz, !(sgn() + divider.sgn()) ? -1 : 1
        };
        NUMETRON_SCOPE_EXCEPTIONAL_EXIT([&alloc, &result] { alloc.deallocate(get<0>(result), get<2>(result)); });

        ///
        //std::array<LimbT, 32> buff;
        //LimbT* daux = (dsz * 2) <= buff.size() ? buff.data() : aholder_.allocate(2 * dsz);
        //LimbT* daux_tmp = std::copy(dl.begin(), dl.end(), daux);
        //if (dh_cnt) *daux_tmp++ = dh;
        //SCOPE_EXIT([this, &buff, daux, dsz] { if (daux != buff.data()) aholder_.deallocate(daux, 2 * dsz); });
        ///

        std::span<LimbT> q{ get<0>(result), qsz };
        //sh = arithmetic::udiv<LimbT>(sh, sl, { daux, dsz }, { daux_tmp, dsz }, &q.back());
        size_t newsz;
        if (dl.empty()) {
            sh = limb_arithmetic::udivby1<LimbT>(sh, sl, dh, q);
            newsz = sh ? 1 : 0;
        } else {
            sh = limb_arithmetic::udiv<LimbT>(sh, sl, dh, dl, &q.back(), std::allocator<LimbT>{});
            newsz = sl.size() + (sh ? 1 : 0);
        }
        std::get<1>(result) = qsz - (q.back() ? 0 : 1);

        qih.init(result); // numetron::div_qr<LimbT>(sh, sl, sgn(), divider, qih.inplace_allocator()));

        LimbT & ctl = aholder_.ctl_limb();
        if (alloc_holder::is_inplaced(ctl)) {
            if (actualN == newsz) {
                alloc_holder::inplaced_set_high_limb(ctl, sh);
            } else if (newsz) { // newsz < actualN
                alloc_holder::inplaced_truncate(ctl, newsz);
                aholder_.inplace_limbs_[newsz - 1] = sh;
            } else {
                aholder_.init_zero();
            }
        } else { // sh is already updated (because allocated), just update size
            auto [ldata, limbs] = aholder_.allocated_data_and_limbs();
            ldata->size = static_cast<uint32_t>(newsz);
            if (newsz && sh) limbs[newsz - 1] = sh;
        }
    });
}


using integer = basic_integer<uint64_t, 1>;

namespace literals {

inline integer operator""_bi(const char* str, std::size_t sz)
{
    return integer{std::string_view{ str, sz }};
}

template <char... Chars> struct has_hex_prefix : std::false_type {};
template <char c0, char c1, char... Chars> struct has_hex_prefix<c0, c1, Chars...> : std::bool_constant<c0 == '0' && c1 == 'x' && sizeof...(Chars)> {};

template <char... Chars> struct has_oct_prefix : std::false_type {};
template <char c0, char... Chars> struct has_oct_prefix<c0, Chars...> : std::bool_constant<c0 == '0' && sizeof...(Chars)> {};


template <std::unsigned_integral LimbT, char c0, char c1, char... Chars>
inline basic_integer<LimbT, 1> from_hex_chars()
{
    using limbs_t = typename numetron::ct::literals::mul_base_plus_method<LimbT{ 16 }, numetron::ct::limbs<LimbT>, numetron::ct::literals::hex_char_to_digit(Chars) ... >::type;
    return basic_integer<LimbT, 1>{ basic_integer_view<LimbT>{ limbs_t{} } };
}

template <std::unsigned_integral LimbT, char c0, char... Chars>
inline basic_integer<LimbT, 1> from_oct_chars()
{
    using limbs_t = typename numetron::ct::literals::mul_base_plus_method<LimbT{ 8 }, numetron::ct::limbs<LimbT>, numetron::ct::literals::oct_char_to_digit(Chars) ... >::type;
    return basic_integer<LimbT, 1>{ basic_integer_view<LimbT>{ limbs_t{} } };
}

template <std::unsigned_integral LimbT, char... Chars>
inline basic_integer<LimbT, 1> from_dec_chars()
{
    using limbs_t = typename numetron::ct::literals::mul_base_plus_method<LimbT{ 10 }, numetron::ct::limbs<LimbT>, numetron::ct::literals::dec_char_to_digit(Chars) ... >::type;
    return basic_integer<LimbT, 1>{ basic_integer_view<LimbT>{ limbs_t{} } };
}

template <char... Chars>
inline integer operator""_bi()
{
    using limb_t = uint64_t;
    if constexpr (has_hex_prefix<Chars ...>::value) {
        return from_hex_chars<limb_t, Chars ...>();
    } else if constexpr (has_oct_prefix<Chars ...>::value) {
        return from_oct_chars<limb_t, Chars ...>();
    } else {
        return from_dec_chars<limb_t, Chars ...>();
    }
}

}

// #################### operator +
template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator+ (basic_integer<LimbT, LN, AllocatorLT> const& l, limb_arithmetic::composition<LimbT> const& rv)
{
    typename detail::integer_holder_configurator<LimbT, LN + 1, AllocatorLT>::alloc_holder aux_holder{ l.allocator() };
    aux_holder.init(limb_arithmetic::add(l.decompose(), rv, aux_holder.inplace_allocator()));
    return basic_integer<LimbT, LN, AllocatorLT>{ std::move(aux_holder) };
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator+ (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l + rv.decompose();
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline auto operator+ (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    if constexpr (LN >= RN) {
        return l + r.decompose();
    } else {
        return r + l.decompose();
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator+ (basic_integer<LimbT, LN, AllocatorLT> const& l, TermT r)
{
    if constexpr (sizeof(TermT) <= sizeof(LimbT)) {
        return l + basic_integer_view<LimbT>{ r };
    } else {
        return l + basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ r };
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator+ (TermT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return r + basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ l };
}

// #################### operator -
template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator- (basic_integer<LimbT, LN, AllocatorLT> const& l, limb_arithmetic::composition<LimbT> const& rv)
{
    return l + limb_arithmetic::composition<LimbT>{ get<0>(rv), get<1>(rv), -get<2>(rv) };
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator- (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l - rv.decompose();
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator- (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l - r.decompose();
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator- (basic_integer<LimbT, LN, AllocatorLT> const& l, TermT r)
{
    if constexpr (sizeof(TermT) <= sizeof(LimbT)) {
        return l - basic_integer_view<LimbT>{ r }.decompose();
    } else {
        return l - basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ r }.decompose();
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator- (TermT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ l } - r;
}

// #################### operator |
template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator| (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, rv](auto& ih) { ih.init(binor(lv, rv, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator| (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l | (basic_integer_view<LimbT>)r;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::unsigned_integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator| (basic_integer<LimbT, LN, AllocatorLT> const& l, TermT r)
{
    if constexpr (sizeof(TermT) <= sizeof(LimbT)) {
        return l | basic_integer_view<LimbT>{ r };
    } else {
        return l | basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ r };
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator| (TermT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ l } | r;
}

// #################### operator ^
template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator^ (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, rv](auto& ih) { ih.init(binxor(lv, rv, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator^ (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l ^ (basic_integer_view<LimbT>)r;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::unsigned_integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator^ (basic_integer<LimbT, LN, AllocatorLT> const& l, TermT r)
{
    if constexpr (sizeof(TermT) <= sizeof(LimbT)) {
        return l ^ basic_integer_view<LimbT>{ r };
    } else {
        return l ^ basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ r };
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator^ (TermT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return basic_integer<LimbT, 1 + sizeof(TermT) / sizeof(LimbT), AllocatorLT>{ l } ^ r;
}

// #################### operator &
template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator& (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, rv](auto& ih) { ih.init(binand(lv, rv, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator& (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l & (basic_integer_view<LimbT>)r;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::unsigned_integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator& (basic_integer<LimbT, LN, AllocatorLT> const& l, TermT r)
{
    return r & (TermT)l;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::unsigned_integral TermT>
inline basic_integer<LimbT, LN, AllocatorLT> operator& (TermT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return l & (TermT)r;
}

// #################### operator *
template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator* (basic_integer<LimbT, LN, AllocatorLT> const& l, limb_arithmetic::composition<LimbT> const& rv)
{
    typename detail::integer_holder_configurator<LimbT, LN, AllocatorLT>::alloc_holder aux_holder{ l.allocator() };
    aux_holder.init(limb_arithmetic::mul(l.decompose(), rv, aux_holder.inplace_allocator()));
    return basic_integer<LimbT, LN, AllocatorLT>{ std::move(aux_holder) };
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator* (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> r)
{
    return l * r.decompose();
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator* (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l * r.decompose();
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral MultiplierT>
inline basic_integer<LimbT, LN, AllocatorLT> operator* (basic_integer<LimbT, LN, AllocatorLT> const& l, MultiplierT r)
{
    if constexpr (sizeof(MultiplierT) <= sizeof(LimbT)) {
        return l * basic_integer_view<LimbT>{ r }.decompose();
    } else {
        return l * basic_integer<LimbT, 1 + sizeof(MultiplierT) / sizeof(LimbT), AllocatorLT>{ r }.decompose();
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral MultiplierT>
inline basic_integer<LimbT, LN, AllocatorLT> operator* (MultiplierT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    if constexpr (sizeof(MultiplierT) <= sizeof(LimbT)) {
        return r * basic_integer_view<LimbT>{ l }.decompose();
    } else {
        return r * basic_integer<LimbT, 1 + sizeof(MultiplierT) / sizeof(LimbT), AllocatorLT>{ l }.decompose();
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator/ (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, rv](auto& ih) { ih.init(div(lv, rv, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator/ (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l / (basic_integer_view<LimbT>)r;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral DividerT>
inline basic_integer<LimbT, LN, AllocatorLT> operator/ (basic_integer<LimbT, LN, AllocatorLT> const& l, DividerT r)
{
    if constexpr (sizeof(DividerT) <= sizeof(LimbT)) {
        return l / basic_integer_view<LimbT>{ r };
    } else {
        return l / basic_integer<LimbT, 1 + sizeof(DividerT) / sizeof(LimbT), AllocatorLT>{ r };
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral DividendT>
inline basic_integer<LimbT, LN, AllocatorLT> operator/ (DividendT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return basic_integer<LimbT, 1 + sizeof(DividendT) / sizeof(LimbT), AllocatorLT>{ l } / r;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator% (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer_view<LimbT> rv)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, rv](auto& ih) { ih.init(mod(lv, rv, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, size_t RN, typename AllocatorLT, typename AllocatorRT>
inline basic_integer<LimbT, LN, AllocatorLT> operator% (basic_integer<LimbT, LN, AllocatorLT> const& l, basic_integer<LimbT, RN, AllocatorRT> const& r)
{
    return l % (basic_integer_view<LimbT>)r;
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral DividerT>
inline basic_integer<LimbT, LN, AllocatorLT> operator% (basic_integer<LimbT, LN, AllocatorLT> const& l, DividerT r)
{
    if constexpr (sizeof(DividerT) <= sizeof(LimbT)) {
        return l % basic_integer_view<LimbT>{ r };
    } else {
        return l % basic_integer<LimbT, 1 + sizeof(DividerT) / sizeof(LimbT), AllocatorLT>{ r };
    }
}

template <std::unsigned_integral LimbT, size_t LN, typename AllocatorLT, std::integral DividendT>
inline basic_integer<LimbT, LN, AllocatorLT> operator% (DividendT l, basic_integer<LimbT, LN, AllocatorLT> const& r)
{
    return basic_integer<LimbT, 1 + sizeof(DividendT) / sizeof(LimbT), AllocatorLT>{ l } % r;
}

template <std::unsigned_integral LimbT, size_t LN, std::unsigned_integral NT, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator<< (basic_integer<LimbT, LN, AllocatorLT> const& l, NT n)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, n](auto& ih) { ih.init(shift_left(lv, n, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, std::unsigned_integral NT, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> operator>> (basic_integer<LimbT, LN, AllocatorLT> const& l, NT n)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, n](auto& ih) { ih.init(shift_right(lv, n, ih.inplace_allocator())); });
}

template <std::unsigned_integral LimbT, size_t LN, std::unsigned_integral NT, typename AllocatorLT>
inline basic_integer<LimbT, LN, AllocatorLT> pow(basic_integer<LimbT, LN, AllocatorLT> const& l, NT n)
{
    return l.build_new([lv = (basic_integer_view<LimbT>)l, n](auto& ih) { ih.init(pow(lv, static_cast<unsigned int>(n), ih.inplace_allocator())); });
}

// Euclidean GCD. |a| and |b| may be any sign -- the loop only ever inspects `b`'s truthiness (zero
// or not) and takes a modulus, both sign-agnostic in their effect on termination -- but the result
// itself follows whatever sign basic_integer's own `%` produces (dividend's sign, see BUGFIXES.md's
// "bigint `%` gave the wrong sign" entry), so callers after an *unsigned* GCD should pass already-
// non-negative operands (every current caller does, via `.abs()`).
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
inline basic_integer<LimbT, N, AllocatorT> gcd(basic_integer<LimbT, N, AllocatorT> a, basic_integer<LimbT, N, AllocatorT> b)
{
    while (b) {
        basic_integer<LimbT, N, AllocatorT> r = a % b;
        a = std::move(b);
        b = std::move(r);
    }
    return a;
}

// Exact comparison between an arbitrary-width integer (native fixed-width int or bigint, viewed
// through basic_integer_view) and a native floating value. A non-finite or fractional rhs can never
// equal an integer; a whole-number rhs is converted to its exact bigint value (see the basic_integer(T)
// floating-point constructor above) and compared exactly, rather than converting lhs to a lossy
// double/float -- which would collide distinct values once they exceed the target float type's exact
// mantissa range (e.g. two distinct u64/bigint values near 2^63).
template <std::unsigned_integral LimbT, std::floating_point T>
[[nodiscard]] inline bool operator== (basic_integer_view<LimbT> lhs, T rhs)
{
    if (!std::isfinite(rhs) || std::trunc(rhs) != rhs) return false;
    basic_integer<LimbT> exact_rhs{ rhs };
    return lhs == exact_rhs;
}

}
