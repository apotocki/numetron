// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) 2025 Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#include "test_common.hpp"

#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#   pragma warning(disable : 4244 4146)
#endif
#include "gmp.h"

#include "numetron/modular.hpp"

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

void to_mpz(mpz_t r, integer const& x)
{
    auto bytes = to_bytes_be(x < 0 ? -x : x);
    mpz_import(r, bytes.size(), 1, 1, 1, 0, bytes.data());
    if (x < 0) mpz_neg(r, r);
}

integer from_mpz(mpz_t const x)
{
    std::vector<unsigned char> bytes((mpz_sizeinbase(x, 2) + 7) / 8);
    size_t count = 0;
    mpz_export(bytes.data(), &count, 1, 1, 1, 0, x);
    bytes.resize(count);
    integer r = from_bytes_be(bytes);
    return mpz_sgn(x) < 0 ? -r : r;
}

// a random integer of exactly `bits` bits (top bit set), or 0 for bits == 0
integer random_bits(std::mt19937_64& g, size_t bits)
{
    if (!bits) return integer{ 0 };
    std::vector<unsigned char> bytes((bits + 7) / 8);
    for (auto& b : bytes) b = static_cast<unsigned char>(g());
    unsigned const top = (bits - 1) % 8;
    bytes[0] &= static_cast<unsigned char>((2u << top) - 1);
    bytes[0] |= static_cast<unsigned char>(1u << top);
    return from_bytes_be(bytes);
}

void check_powm(integer const& b, integer const& e, integer const& m)
{
    mpz mb, me, mm, mr;
    to_mpz(mb.v, b); to_mpz(me.v, e); to_mpz(mm.v, m);
    mpz_powm(mr.v, mb.v, me.v, mm.v);
    integer const r = powm(b, e, m);
    CHECK_EQUAL(r, from_mpz(mr.v));
}

void check_invert(integer const& a, integer const& m)
{
    mpz ma, mm, mr;
    to_mpz(ma.v, a); to_mpz(mm.v, m);
    int const has = mpz_invert(mr.v, ma.v, mm.v);
    auto const r = invert(a, m);
    CHECK_EQUAL(r.has_value(), has != 0);
    if (r && has) {
        CHECK_EQUAL(*r, from_mpz(mr.v));
    }
}

}

void modular_test()
{
    std::mt19937_64 g{ 20261214 };

    // bytes
    {
        std::vector<unsigned char> const bytes{ 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc };
        integer const x = from_bytes_be(bytes);
        CHECK_EQUAL(x, integer{ "0x123456789abcdeffedc" });
        CHECK(to_bytes_be(x) == bytes);
        std::vector<unsigned char> padded(12);
        to_bytes_be(x, std::span<unsigned char>{ padded });
        CHECK_EQUAL(padded[0], 0); CHECK_EQUAL(padded[1], 0); CHECK_EQUAL(padded[2], 0x01); CHECK_EQUAL(padded[11], 0xdc);
        std::vector<unsigned char> small(9);
        EXPECT_THROW(to_bytes_be(x, std::span<unsigned char>{ small }), std::length_error);
        EXPECT_THROW(to_bytes_be(-x), std::invalid_argument);
        CHECK(to_bytes_be(integer{ 0 }).empty());
        std::vector<unsigned char> const zeros{ 0, 0, 0, 5 };
        CHECK_EQUAL(from_bytes_be(zeros), 5);
        CHECK_EQUAL(from_bytes_be(std::span<const unsigned char>{}), 0);
        CHECK_EQUAL(bit_width(integer{ 0 }), 0u);
        CHECK_EQUAL(bit_width(x), 73u);
        CHECK(test_bit(x, 72));
        CHECK(!test_bit(x, 73));
        CHECK(!test_bit(x, 1000));
        for (size_t bits : { 1u, 7u, 8u, 63u, 64u, 65u, 127u, 128u, 1000u }) {
            integer const r = random_bits(g, bits);
            CHECK_EQUAL(bit_width(r), bits);
            CHECK_EQUAL(from_bytes_be(to_bytes_be(r)), r);
        }
    }

    // mod, powm, invert: edge cases
    CHECK_EQUAL(mod(integer{ -7 }, integer{ 5 }), 3);
    CHECK_EQUAL(mod(integer{ 7 }, integer{ 5 }), 2);
    CHECK_EQUAL(powm(integer{ 5 }, integer{ 0 }, integer{ 7 }), 1);
    CHECK_EQUAL(powm(integer{ 5 }, integer{ 3 }, integer{ 1 }), 0);
    CHECK_EQUAL(powm(integer{ 0 }, integer{ 3 }, integer{ 7 }), 0);
    CHECK_EQUAL(powm(integer{ -2 }, integer{ 3 }, integer{ 7 }), 6);
    check_powm(integer{ 3 }, integer{ 200 }, integer{ 1000 });
    EXPECT_THROW(powm(integer{ 2 }, integer{ -1 }, integer{ 7 }), std::invalid_argument);
    EXPECT_THROW(powm(integer{ 2 }, integer{ 1 }, integer{ 0 }), std::invalid_argument);
    CHECK(!invert(integer{ 6 }, integer{ 9 }).has_value());
    CHECK_EQUAL(*invert(integer{ 3 }, integer{ 7 }), 5);
    CHECK_EQUAL(*invert(integer{ -3 }, integer{ 7 }), 2);
    CHECK_EQUAL(*invert(integer{ 5 }, integer{ 1 }), 0);

    // powm against GMP: odd moduli (Montgomery) of many sizes, even moduli, all window widths
    for (size_t mbits : { 2u, 17u, 63u, 64u, 65u, 127u, 128u, 129u, 255u, 512u, 1023u, 1024u, 2048u, 3072u }) {
        for (size_t ebits : { 1u, 2u, 20u, 64u, 100u, 300u, 700u, 1024u, 2048u }) {
            if (ebits > 2 * mbits + 64) continue;
            for (int k = 0; k < 2; ++k) {
                integer m = random_bits(g, mbits);
                if (!test_bit(m, 0)) m += 1;
                if (k) m = m * 2 + 2; // even
                check_powm(random_bits(g, mbits + 30), random_bits(g, ebits), m);
            }
        }
    }
    // a modulus with a full top limb and a base of m - 1
    {
        integer const m = (integer{ 1 } << 1024u) - 1;
        check_powm(m - 1, random_bits(g, 1024), m);
        check_powm(m - 1, integer{ 2 }, m);
    }

    // invert against GMP
    for (size_t bits : { 8u, 64u, 65u, 512u, 2048u }) {
        for (int k = 0; k < 10; ++k) {
            check_invert(random_bits(g, bits + 13), random_bits(g, bits));
        }
    }

    // random_below: in range, every value reached for a small bound
    {
        integer const bound{ 10 };
        std::vector<int> seen(10);
        for (int k = 0; k < 500; ++k) {
            integer const r = random_below(bound, g);
            CHECK(r >= 0 && r < bound);
            ++seen[static_cast<int>(static_cast<int64_t>(r))];
        }
        for (int s : seen) CHECK_GT(s, 0);
        integer const big = random_bits(g, 1000);
        for (int k = 0; k < 20; ++k) {
            integer const r = random_below(big, g);
            CHECK(r >= 0 && r < big);
        }
    }

    // primality against GMP
    {
        CHECK(!is_probable_prime(integer{ 0 }, 20, g));
        CHECK(!is_probable_prime(integer{ 1 }, 20, g));
        CHECK(is_probable_prime(integer{ 2 }, 20, g));
        CHECK(is_probable_prime(integer{ 997 }, 20, g));
        CHECK(!is_probable_prime(integer{ 997 * 991 }, 20, g));
        CHECK(is_probable_prime(integer{ 1009 }, 20, g));
        CHECK(!is_probable_prime(integer{ 561 }, 20, g));               // Carmichael
        CHECK(!is_probable_prime(integer{ 3215031751ll }, 20, g));      // strong pseudoprime to 2, 3, 5, 7
        CHECK(is_probable_prime((integer{ 1 } << 521u) - 1, 20, g));    // Mersenne prime
        CHECK(!is_probable_prime((integer{ 1 } << 523u) - 1, 20, g));
        // 2^255 - 19 and a product of two 512-bit primes
        CHECK(is_probable_prime((integer{ 1 } << 255u) - 19, 20, g));
        for (size_t bits : { 20u, 64u, 200u, 512u }) {
            for (int k = 0; k < 40; ++k) {
                integer const n = random_bits(g, bits) | integer{ 1 };
                mpz mn;
                to_mpz(mn.v, n);
                bool const expected = mpz_probab_prime_p(mn.v, 30) != 0;
                CHECK_EQUAL(is_probable_prime(n, 20, g), expected);
            }
        }
        for (int k = 0; k < 3; ++k) {
            mpz p, q;
            to_mpz(p.v, random_bits(g, 512)); mpz_nextprime(p.v, p.v);
            to_mpz(q.v, random_bits(g, 512)); mpz_nextprime(q.v, q.v);
            integer const ip = from_mpz(p.v), iq = from_mpz(q.v);
            CHECK(is_probable_prime(ip, 20, g));
            CHECK(!is_probable_prime(ip * iq, 20, g));
        }
    }
}

}
