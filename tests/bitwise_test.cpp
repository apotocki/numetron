// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) 2025 Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#include "test_common.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#   pragma warning(disable : 4244 4146)
#endif
#include "gmp.h"

#include "numetron/basic_integer.hpp"

namespace numetron {

namespace {

struct mpz
{
    mpz_t v;
    mpz() { mpz_init(v); }
    ~mpz() { mpz_clear(v); }
    mpz(mpz const&) = delete;
    mpz& operator=(mpz const&) = delete;
};

template <typename IntegerT>
void to_mpz(mpz_t r, IntegerT const& x)
{
    ASSERT_EQ(mpz_set_str(r, to_string(x).c_str(), 10), 0);
}

std::string to_str(mpz_t const x)
{
    std::vector<char> buf(mpz_sizeinbase(x, 10) + 2);
    return mpz_get_str(buf.data(), 10, x);
}

// limbs that are mostly 0, all ones or a single bit: the carries of the two's complement run through them
integer random_value(std::mt19937_64& g)
{
    integer r{ 0 };
    for (size_t limbs = g() % 5; limbs; --limbs) {
        uint64_t limb = 0;
        switch (g() % 5) {
        case 0: break;
        case 1: limb = ~uint64_t{ 0 }; break;
        case 2: limb = uint64_t{ 1 } << (g() % 64); break;
        case 3: limb = g() >> (g() % 64); break;
        default: limb = g();
        }
        r = (r << 64u) + integer{ limb };
    }
    return r && (g() & 1) ? -r : r;
}

template <typename IntegerT>
void check_random(std::mt19937_64& g, int count)
{
    mpz ma, mb, mr;
    for (int i = 0; i < count; ++i) {
        integer const a0 = random_value(g), b0 = random_value(g);
        IntegerT const a{ to_string(a0) }, b{ to_string(b0) };
        to_mpz(ma.v, a); to_mpz(mb.v, b);
        SCOPED_TRACE(to_string(a) + ", " + to_string(b));

        mpz_and(mr.v, ma.v, mb.v);
        CHECK_EQUAL(to_string(a & b), to_str(mr.v));
        mpz_ior(mr.v, ma.v, mb.v);
        CHECK_EQUAL(to_string(a | b), to_str(mr.v));
        mpz_xor(mr.v, ma.v, mb.v);
        CHECK_EQUAL(to_string(a ^ b), to_str(mr.v));
        IntegerT c{ a };
        c ^= b;
        CHECK_EQUAL(to_string(c), to_str(mr.v));

        uint64_t const n = g() % 3 ? g() % 330 : (g() % 6) * 64;
        mpz_fdiv_q_2exp(mr.v, ma.v, n);
        CHECK_EQUAL(to_string(a >> n), to_str(mr.v));
        mpz_mul_2exp(mr.v, ma.v, n);
        CHECK_EQUAL(to_string(a << n), to_str(mr.v));
        CHECK((a << n) >> n == a);
    }
}

} // namespace

void bitwise_test()
{
    integer const m1{ -1 }, m5{ -5 }, zero{ 0 }, two64 = integer{ 1 } << 64u;

    CHECK_EQUAL(m1 & integer{ 255 }, integer{ 255 });
    CHECK_EQUAL(m1 & 255u, integer{ 255 });
    CHECK_EQUAL(m1 | integer{ 1 }, m1);
    CHECK_EQUAL(m1 ^ zero, m1);
    CHECK_EQUAL(m1 ^ m1, zero);
    CHECK_EQUAL(integer{ 6 } ^ integer{ 3 }, integer{ 5 });
    CHECK_EQUAL(integer{ 6 } ^ 3u, integer{ 5 });
    CHECK_EQUAL(m1 & zero, zero);
    CHECK_EQUAL(-(two64 - 1) & integer{ -2 }, -two64); // the result has more limbs than the operands

    CHECK_EQUAL(m1 >> 1u, m1);
    CHECK_EQUAL(m5 >> 1u, integer{ -3 });
    CHECK_EQUAL(m1 >> 1000u, m1);
    CHECK_EQUAL(-two64 >> 64u, m1);
    CHECK_EQUAL(-(two64 + 1) >> 64u, integer{ -2 });
    CHECK_EQUAL(integer{ 5 } >> 1u, integer{ 2 });
    CHECK_EQUAL(integer{ 1 } >> (uint64_t{ 1 } << 32), zero); // the count isn't truncated
    CHECK_EQUAL(zero >> 5u, zero);

    std::allocator<uint64_t> alloc;
    for (int64_t v : { int64_t{ 0 }, int64_t{ -1 }, int64_t{ 1 }, int64_t{ 41 }, int64_t{ -42 }, INT64_MAX, INT64_MIN }) {
        auto [limbs, sz, rsz, sign] = binnot(basic_integer_view<uint64_t>{ v }, alloc);
        CHECK_EQUAL(static_cast<int64_t>(basic_integer_view<uint64_t>{ std::span<const uint64_t>{ limbs, sz }, sign }), ~v);
        alloc.deallocate(limbs, rsz);
    }

    std::mt19937_64 g{ 20261225 };
    check_random<integer>(g, 20000);
    check_random<basic_integer<uint64_t, 3>>(g, 5000);
    check_random<basic_integer<uint32_t, 2>>(g, 5000);
}

} // namespace numetron
