// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) 2025 Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#pragma once

#include <algorithm>
#include <tuple>
#include <vector>
//#include <iterator>

#include "integer_view.hpp"
#include "limb_arithmetic.hpp"

// to do: look at https://github.com/google/double-conversion

namespace numetron {



//template <std::unsigned_integral LimbT, typename AllocatorT>
//requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
//[[nodiscard]] std::tuple<std::remove_cv_t<LimbT>*, size_t, size_t, int> mul(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, AllocatorT&& alloc)
//{
//    using limb_t = std::remove_cv_t<LimbT>;
//    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
//
//    return l.with_limbs([r, &alloc](std::span<const LimbT> llimbs, int lsign) {
//        return r.with_limbs([llimbs, lsign, &alloc](std::span<const LimbT> rlimbs, int rsign) {
//            std::tuple<limb_t*, size_t, size_t, int> result;
//    
//            size_t margsz = llimbs.size() + rlimbs.size();
//            get<1>(result) = get<2>(result) = margsz;
//            get<0>(result) = alloc_traits_t::allocate(alloc, get<2>(result));
//            get<3>(result) = !(lsign + rsign) ? -1 : 1;
//            if (basic_integer_view{ llimbs } >= basic_integer_view{ rlimbs }) {
//                arithmetic::umul<limb_t>(llimbs, rlimbs, std::span{ get<0>(result), get<2>(result) });
//            } else {
//                arithmetic::umul<limb_t>(rlimbs, llimbs, std::span{ get<0>(result), get<2>(result) });
//            }
//            while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
//                --get<1>(result);
//            }
//            return result;
//        });
//    });
//}

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] std::tuple<LimbT*, size_t, size_t, int> div(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, AllocatorT&& alloc)
{
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;

    return l.with_limbs([r, &alloc](std::span<const LimbT> llimbs, int lsign) {
        return r.with_limbs([llimbs, lsign, &alloc](std::span<const LimbT> rlimbs, int rsign) {
            std::tuple<LimbT*, size_t, size_t, int> result;

            size_t margsz = llimbs.size() + rlimbs.size();
            get<2>(result) = margsz;
            LimbT* pls = alloc_traits_t::allocate(alloc, get<2>(result));
            get<3>(result) = !(lsign + rsign) ? -1 : 1;
            std::span q{ pls, llimbs.size() };
            std::span res{ pls + llimbs.size(), rlimbs.size() };
            limb_arithmetic::udiv<LimbT>(llimbs, rlimbs, q, res);
            get<0>(result) = q.data();
            get<1>(result) = q.size();
            assert(q.size() <= margsz);
            while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
                --get<1>(result);
            }
            return result;
        });
    });
}

//// s and d must be normilized (no heading zeros in sl and dl)
//template <std::unsigned_integral LimbT, typename AllocatorT>
//requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
//[[nodiscard]] std::tuple<LimbT*, size_t, size_t, int> div_qr(LimbT& sh, std::span<LimbT>& sl, int ssign, basic_integer_view<LimbT> d, AllocatorT&& alloc)
//{
//    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
//
//    std::tuple<LimbT*, size_t, size_t, int> result;
//    size_t ssz = sl.size() + (sh ? 1 : 0);
//    if (!ssz) [[unlikely]] { result = { nullptr, 0, 0, 1 }; return result; }
//    auto [dh, dl] = d.limbs();
//    unsigned int dh_cnt = dh ? 1 : 0;
//    size_t dsz = dl.size() + dh_cnt;
//    if (dsz > ssz) { result = { nullptr, 0, 0, 1 }; return result; }
//    size_t qsz = ssz - dsz + 1;
//    get<2>(result) = qsz;
//    LimbT* qlimbs = alloc_traits_t::allocate(alloc, get<2>(result));
//    get<3>(result) = !(ssign + d.sgn()) ? -1 : 1;
//    SCOPE_EXCEPTIONAL_EXIT([&alloc, &result] { alloc_traits_t::deallocate(alloc, get<0>(result), get<2>(result)); });
//
//    size_t dauxspace = (dl.size() + dh_cnt);
//    LimbT* daux = alloc_traits_t::allocate(alloc, 2 * dauxspace);
//    LimbT* daux_tmp = std::copy(dl.begin(), dl.end(), daux);
//    if (dh_cnt) *daux_tmp++ = dh;
//    SCOPE_EXIT([&alloc, daux, dauxspace] { alloc_traits_t::deallocate(alloc, daux, 2 * dauxspace); });
//
//    std::span<LimbT> q{ qlimbs, qsz };
//    sh = arithmetic::udiv<LimbT>(sl, &sh, { daux, dauxspace }, { daux_tmp, dauxspace }, q);
//    assert(q.data() == qlimbs);
//    get<0>(result) = qlimbs;
//    get<1>(result) = q.size();
//    return result;
//}

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] std::tuple<std::remove_cv_t<LimbT>*, size_t, size_t, int> mod(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, AllocatorT&& alloc)
{
    using limb_t = std::remove_cv_t<LimbT>;
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    return l.with_limbs([r, &alloc](std::span<const LimbT> llimbs, int lsign) {
        return r.with_limbs([llimbs, lsign, &alloc](std::span<const LimbT> rlimbs, int /* rsign */) {
            std::tuple<limb_t*, size_t, size_t, int> result;

            size_t margsz = llimbs.size() + rlimbs.size();
            get<2>(result) = margsz;
            limb_t * pls = alloc_traits_t::allocate(alloc, get<2>(result));
            // Truncating (toward-zero) division: the remainder always carries the dividend's own
            // sign (or 0 when the dividend is 0), never a function of the divisor's sign too --
            // unlike the quotient, whose sign genuinely does flip whenever the operands' signs
            // differ. Reusing div()'s "!(lsign + rsign) ? -1 : 1" quotient-sign formula here would
            // be wrong for two of the four sign combinations (e.g. l=+7, r=-2: quotient is legally
            // -3, but the remainder must stay +1 to satisfy l == q*r + rem, not -1).
            get<3>(result) = lsign;
            std::span q{ pls + rlimbs.size(), llimbs.size() };
            std::span res{ pls, rlimbs.size() };
            limb_arithmetic::udiv<limb_t>(llimbs, rlimbs, q, res);
            get<0>(result) = res.data();
            get<1>(result) = res.size();
            while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
                --get<1>(result);
            }
            return result;
        });
    });
}

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto pow(basic_integer_view<LimbT> l, unsigned int n, AllocatorT&& alloc)
{
    using limb_t = std::remove_cv_t<LimbT>;
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    std::tuple<limb_t*, size_t, size_t, int> result;

    if (!n) [[unlikely]] {
        result = { alloc_traits_t::allocate(alloc, 1), 1, 1, 1 };
        *get<0>(result) = 1;
        return result;
    }

    LimbT ibuf[1] = { 1 };
    /*get<0>(result) = ibuf;
    get<1>(result) = 1;
    get<2>(result) = 0;
    get<3>(result) = l.sign();
    basic_integer_view<LimbT> rview { std::span{ get<0>(result), get<1>(result) }, get<3>(result) };*/
    basic_integer_view<LimbT> rview{ std::span{ibuf} };
    basic_integer_view<LimbT> base{ l };
    size_t ralloc = 0, balloc = 0;
    for (;;) {
        if (n & 1) {
            result = limb_arithmetic::mul(base.decompose(), rview.decompose(), alloc);
            if (ralloc) { alloc_traits_t::deallocate(alloc, const_cast<LimbT*>(rview.data()), ralloc); }
            rview = basic_integer_view<LimbT>{ std::span{get<0>(result), get<1>(result)}, get<3>(result) }; ralloc = get<2>(result);
        }
        n >>= 1;
        if (!n) break;
        auto [limbs, sz, rsz, sign] = limb_arithmetic::mul(base.decompose(), base.decompose(), alloc);
        if (balloc) { alloc_traits_t::deallocate(alloc, const_cast<LimbT*>(base.data()), balloc); }
        base = basic_integer_view<LimbT>{ std::span{limbs, sz}, sign }; balloc = rsz;
    }
    if (balloc) { alloc_traits_t::deallocate(alloc, const_cast<LimbT*>(base.data()), balloc); }
    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    //get<0>(result)
    //get<3>(result) = l.sign() > 0 ? 1 : ((n & 1) ? -1 : 1);
    //get<1>(result) = get<2>(result) = margsz;
    return result;
}

// The bitwise operations treat a negative integer as its two's complement, sign-extended without end (as the operators
// of the signed machine types do): -1 & 255 == 255, -1 ^ 0 == -1, ~x == -x - 1.
namespace detail {

// The limbs of the two's complement of a sign-magnitude integer, the least significant first.
template <std::unsigned_integral LimbT>
class twos_complement_reader
{
    LimbT h_;
    std::span<const LimbT> ls_;
    size_t index_ = 0;
    bool negative_;
    bool carry_;

public:
    // v must outlive the reader: the limbs of a small value are inside of the view
    explicit twos_complement_reader(basic_integer_view<LimbT> const& v) noexcept
        : negative_{ v.sgn() < 0 }, carry_{ negative_ }
    {
        std::tie(h_, ls_) = v.limbs();
    }

    LimbT next() noexcept
    {
        LimbT limb = index_ < ls_.size() ? ls_[index_] : (index_ == ls_.size() ? h_ : LimbT{ 0 });
        ++index_;
        if (!negative_) return limb;
        limb = static_cast<LimbT>(~limb + LimbT{ carry_ });
        carry_ = carry_ && !limb;
        return limb;
    }
};

// l op r, for operands of any signs
template <std::unsigned_integral LimbT, typename OpT, typename AllocatorT>
[[nodiscard]] auto bitwise_twos_complement(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, OpT const& op, AllocatorT& alloc)
{
    using limb_t = std::remove_cv_t<LimbT>;
    constexpr limb_t ones = (std::numeric_limits<limb_t>::max)();

    // one limb above the full ones: it holds the extended signs, or the most significant bit of a result like -2^64
    size_t const sz = (std::max)(l.limbs().second.size(), r.limbs().second.size()) + 1;
    std::tuple<limb_t*, size_t, size_t, int> result{ std::allocator_traits<AllocatorT>::allocate(alloc, sz), sz, sz, 1 };

    bool const negative = !!op(l.sgn() < 0 ? ones : limb_t{ 0 }, r.sgn() < 0 ? ones : limb_t{ 0 });
    if (negative) get<3>(result) = -1;

    twos_complement_reader<LimbT> lr{ l }, rr{ r };
    bool carry = negative;
    for (limb_t* rb = get<0>(result), * re = rb + sz; rb != re; ++rb) {
        limb_t limb = op(lr.next(), rr.next());
        if (negative) { // back to the magnitude
            limb = static_cast<limb_t>(~limb + limb_t{ carry });
            carry = carry && !limb;
        }
        *rb = limb;
    }
    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    return result;
}

} // namespace detail

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto binand(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, AllocatorT&& alloc)
{
    if (l.sgn() < 0 || r.sgn() < 0) {
        return detail::bitwise_twos_complement(l, r, [](LimbT a, LimbT b) -> LimbT { return a & b; }, alloc);
    }

    using limb_t = std::remove_cv_t<LimbT>;
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    std::tuple<limb_t*, size_t, size_t, int> result;
    
    auto [hl, lls] = l.limbs();
    auto [hr, lrs] = r.limbs();

    size_t minlsz = (std::min)(lls.size(), lrs.size());
    size_t margsz = (std::min)(lls.size() + !!hl, lrs.size() + !!hr);
    get<3>(result) = l.sgn() * r.sgn();
    get<1>(result) = get<2>(result) = margsz;
    if (!margsz) [[unlikely]] {
        get<0>(result) = nullptr;
        return result;
    }
    get<0>(result) = alloc_traits_t::allocate(alloc, margsz);
    
    LimbT const* ub = lls.data(), * ue = ub + minlsz;
    LimbT const* vb = lrs.data();
    LimbT* rb = get<0>(result);
    for (; ub != ue; ++ub, ++vb, ++rb) {
        *rb = *ub & *vb;
    }
    if (minlsz < margsz) {
        *rb = (lls.size() <= minlsz ? hl : lls[minlsz]) & (lrs.size() <= minlsz ? hr : lrs[minlsz]);
    }
    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    return result;
}

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto binor(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, AllocatorT&& alloc)
{
    if (l.sgn() < 0 || r.sgn() < 0) {
        return detail::bitwise_twos_complement(l, r, [](LimbT a, LimbT b) -> LimbT { return a | b; }, alloc);
    }

    using limb_t = std::remove_cv_t<LimbT>;
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    std::tuple<limb_t*, size_t, size_t, int> result;

    auto [hl, lls] = l.limbs();
    auto [hr, lrs] = r.limbs();

    size_t margsz = (std::max)(lls.size() + 1, lrs.size() + 1);

    get<3>(result) = l.sgn() * r.sgn();
    get<1>(result) = get<2>(result) = margsz;
    if (!margsz) [[unlikely]] {
        get<0>(result) = nullptr;
        return result;
    }
    get<0>(result) = alloc_traits_t::allocate(alloc, margsz);
    limb_arithmetic::uor<limb_t>(hl, lls, hr, lrs, get<0>(result));
    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    return result;
}

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto binxor(basic_integer_view<LimbT> l, basic_integer_view<LimbT> r, AllocatorT&& alloc)
{
    if (l.sgn() < 0 || r.sgn() < 0) {
        return detail::bitwise_twos_complement(l, r, [](LimbT a, LimbT b) -> LimbT { return a ^ b; }, alloc);
    }

    using limb_t = std::remove_cv_t<LimbT>;
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    std::tuple<limb_t*, size_t, size_t, int> result;

    auto [hl, lls] = l.limbs();
    auto [hr, lrs] = r.limbs();

    size_t margsz = (std::max)(lls.size() + 1, lrs.size() + 1);

    get<3>(result) = l.sgn() * r.sgn();
    get<1>(result) = get<2>(result) = margsz;
    if (!margsz) [[unlikely]] {
        get<0>(result) = nullptr;
        return result;
    }
    get<0>(result) = alloc_traits_t::allocate(alloc, margsz);
    limb_arithmetic::uxor<limb_t>(hl, lls, hr, lrs, get<0>(result));
    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    return result;
}

template <std::unsigned_integral LimbT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto binnot(basic_integer_view<LimbT> l, AllocatorT&& alloc)
{
    // ~l == l ^ -1
    return detail::bitwise_twos_complement(l, basic_integer_view<LimbT>{ -1 }, [](LimbT a, LimbT b) -> LimbT { return a ^ b; }, alloc);
}

template <std::unsigned_integral LimbT, std::unsigned_integral NT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto shift_left(basic_integer_view<LimbT> l, NT n, AllocatorT&& alloc)
{
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    std::tuple<LimbT*, size_t, size_t, int> result;
    get<3>(result) = l.sgn();

    if (!l) [[unlikely]] {
        get<0>(result) = nullptr;
        get<1>(result) = get<2>(result) = 0;
        return result;
    }

    auto [h, ls] = l.limbs();

    unsigned int shift = n & (std::numeric_limits<LimbT>::digits - 1);
    size_t rsz = (n >> numetron::arithmetic::consteval_log2(size_t(std::numeric_limits<LimbT>::digits)));
    get<1>(result) = get<2>(result) = rsz + !!shift + ls.size() + 1;
    get<0>(result) = alloc_traits_t::allocate(alloc, get<2>(result));
    std::fill(get<0>(result), get<0>(result) + rsz, 0);
    if (shift) {
        LimbT c = limb_arithmetic::ushift_left<LimbT>(h, ls, shift, get<0>(result) + rsz);
        *(get<0>(result) + rsz + ls.size()) = h;
        *(get<0>(result) + get<1>(result) - 1) = c;
    } else {
        *std::copy(ls.begin(), ls.end(), get<0>(result) + rsz) = h;
    }
    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    return result;
}

// floor(l / 2^n): an arithmetic shift, it rounds towards the negative infinity (-1 >> 1 == -1, -5 >> 1 == -3)
template <std::unsigned_integral LimbT, std::unsigned_integral NT, typename AllocatorT>
requires(std::is_same_v<LimbT, typename std::allocator_traits<std::remove_cvref_t<AllocatorT>>::value_type>)
[[nodiscard]] auto shift_right(basic_integer_view<LimbT> l, NT n, AllocatorT&& alloc)
{
    using alloc_traits_t = std::allocator_traits<std::remove_cvref_t<AllocatorT>>;
    std::tuple<LimbT*, size_t, size_t, int> result;
    get<3>(result) = l.sgn();

    size_t rsz = (n >> numetron::arithmetic::consteval_log2(size_t(std::numeric_limits<LimbT>::digits)));

    auto [h, ls] = l.limbs();
    size_t limb_cnt = 1 + ls.size();

    if (rsz >= limb_cnt) {
        if (l.sgn() < 0) { // -1
            get<0>(result) = alloc_traits_t::allocate(alloc, 1);
            get<1>(result) = get<2>(result) = 1;
            *get<0>(result) = 1;
            return result;
        }
        get<0>(result) = nullptr;
        get<1>(result) = get<2>(result) = 0;
        return result;
    }

    get<1>(result) = get<2>(result) = limb_cnt - rsz;
    get<0>(result) = alloc_traits_t::allocate(alloc, get<2>(result));

    unsigned int shift = n & (std::numeric_limits<LimbT>::digits - 1);

    // the magnitude of a negative value is rounded up if nonzero bits are shifted out
    bool round_up = false;
    if (l.sgn() < 0) {
        LimbT const partial = rsz < ls.size() ? ls[rsz] : h;
        round_up = std::ranges::any_of(ls.first(rsz), [](LimbT limb) { return !!limb; })
            || !!(partial & static_cast<LimbT>((LimbT{ 1 } << shift) - 1));
    }

    if (ls.size() >= rsz) {
        auto ls_sp = ls.subspan(rsz);
        LimbT* rlast = get<0>(result) + get<2>(result) - 1;
        if (shift) {
            limb_arithmetic::ushift_right<LimbT>(h, ls_sp, shift, get<0>(result));
        } else {
            std::copy_backward(ls_sp.begin(), ls_sp.end(), rlast);
        }
        *rlast = h;
    } else {
        assert(get<2>(result) == 1);
        *get<0>(result) = h >> shift;
    }
    if (round_up) { // the most significant limb is never all ones, so the carry stays inside
        for (LimbT* rb = get<0>(result); !++*rb; ++rb);
    }

    while (get<1>(result) && !*(get<0>(result) + get<1>(result) - 1)) {
        --get<1>(result);
    }
    return result;
}

#if 0
template <std::integral LimbT>
requires(std::is_unsigned_v<LimbT>)
LimbT size_in_base(std::span<const LimbT> limbs, int base)
{
    int __lb_base;
									
    assert (base >= 2);
    
    if (limbs.empty()) return 1;
    
	/* Calculate the total number of significant bits of X.  */
    LimbT lzcnt = count_leading_zeros(limbs.back());
    size_t totalbits = limbs.size() * std::numeric_limits<LimbT>::digits - lzcnt;
									
	if (0 == (base & (base - 1))) { // if base is a power of 2
        LimbT lb_base = mp_bases[base].big_base;
	    return (totalbits + lb_base - 1) / lb_base;
    } else {
        auto [ph, _dummy] = umulpp(mp_bases[base].logb2 + 1, totalbits);
        return ph + 1;
    }
}
#endif

/*
template <typename LimbT, typename AllocatorT>
basic_integer<LimbT, AllocatorT> mul(basic_integer_view<LimbT> const& u, basic_integer_view<LimbT> const& v, AllocatorT const& alloc = std::allocator<LimbT>{})
{
    std::span<LimbT> uls = u;
    std::span<LimbT> vls = v;
    if (uls.size() < vls.size()) {
        std::swap(uls, vls);
    }
    if (!vls.empty()) {
        return {};
    }
    size_t rsize = uls.size() + vls.size();
    auto rsign = u.sign() ^ v.sign();

    using allocator_type = typename std::allocator_traits<AllocatorT>::template rebind_alloc<LimbT>;
    LimbT* rlimbs = allocator_type{ alloc }.allocate(rsize);
    auto cy_limb = mpn_mul(rlimbs, uls.data(), uls.size(), vls.data(), vls.size());
    rsize -= cy_limb;
    return { alloc, std::span{rlimbs, rsize}, rsign };
}
*/

}
