// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#pragma once

// Number theory on basic_integer: bit access, unsigned big-endian bytes, modular reduction,
// modular exponentiation (Montgomery multiplication with a fixed window for an odd modulus),
// the modular inverse, uniform random numbers below a bound and the Miller-Rabin test.
//
// Not constant-time: the running time and the memory accesses depend on the values (the
// exponent's bits pick the window table entries, the final subtraction of Montgomery
// multiplication is conditional, the inverse is the Euclidean algorithm). Code that must hide
// its secrets from timing needs another implementation.

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <optional>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <concepts>
#include <limits>

#include "basic_integer.hpp"

namespace numetron {

namespace modular_detail {

template <std::unsigned_integral LimbT>
using limb_vector = std::vector<LimbT>;

template <typename IntegerT> struct integer_traits;

template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
struct integer_traits<basic_integer<LimbT, N, AllocatorT>> { using limb_type = LimbT; };

// The limbs of |x|, least significant first, without leading zero limbs.
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
limb_vector<LimbT> limbs_of(basic_integer<LimbT, N, AllocatorT> const& x)
{
    basic_integer_view<LimbT> v = x;
    limb_vector<LimbT> r(v.size());
    for (size_t i = 0; i < r.size(); ++i) r[i] = v.at(i);
    while (!r.empty() && !r.back()) r.pop_back();
    return r;
}

// The limbs of |x| in exactly n limbs (x must fit).
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
limb_vector<LimbT> limbs_of(basic_integer<LimbT, N, AllocatorT> const& x, size_t n)
{
    limb_vector<LimbT> r = limbs_of(x);
    r.resize(n, LimbT{ 0 });
    return r;
}

template <typename IntegerT, std::unsigned_integral LimbT>
IntegerT from_limbs(std::span<const LimbT> limbs)
{
    while (!limbs.empty() && !limbs.back()) limbs = limbs.first(limbs.size() - 1);
    if (limbs.empty()) return IntegerT{ 0 };
    return IntegerT{ basic_integer_view<LimbT>{ limbs } };
}

// t + a * b + c as { high, low }; never overflows two limbs.
template <std::unsigned_integral LimbT>
inline std::pair<LimbT, LimbT> mul_add2(LimbT t, LimbT a, LimbT b, LimbT c) noexcept
{
    auto [h, l] = arithmetic::umul1(a, b);
    l += t; h += (l < t);
    l += c; h += (l < c);
    return { h, l };
}

// Montgomery arithmetic modulo an odd m of n limbs, R = 2^(n * digits).
template <std::unsigned_integral LimbT>
class montgomery
{
public:
    static constexpr size_t digits = std::numeric_limits<LimbT>::digits;

    explicit montgomery(limb_vector<LimbT> m)
        : m_{ std::move(m) }, t_(m_.size() + 2)
    {
        // -m^-1 mod 2^digits by Newton's iteration: x = m0 is right in 3 bits for an odd m0
        LimbT const m0 = m_[0];
        LimbT x = m0;
        for (size_t bits = 3; bits < digits; bits *= 2) x *= LimbT(2) - m0 * x;
        minv_ = LimbT(0) - x;
    }

    size_t size() const noexcept { return m_.size(); }
    limb_vector<LimbT> const& modulus() const noexcept { return m_; }

    // r = a * b / R mod m; a, b < m; r may alias a or b.
    void mul(LimbT* r, LimbT const* a, LimbT const* b)
    {
        size_t const n = m_.size();
        LimbT* t = t_.data();
        std::fill(t, t + n + 2, LimbT{ 0 });
        for (size_t i = 0; i < n; ++i) {
            LimbT c = 0;
            LimbT const bi = b[i];
            for (size_t j = 0; j < n; ++j) {
                auto [h, l] = mul_add2(t[j], a[j], bi, c);
                t[j] = l; c = h;
            }
            LimbT s = t[n] + c;
            t[n + 1] = (s < c);
            t[n] = s;

            LimbT const q = t[0] * minv_;
            auto [h0, l0] = mul_add2(t[0], q, m_[0], LimbT{ 0 });
            (void)l0;
            c = h0;
            for (size_t j = 1; j < n; ++j) {
                auto [h, l] = mul_add2(t[j], q, m_[j], c);
                t[j - 1] = l; c = h;
            }
            s = t[n] + c;
            t[n - 1] = s;
            t[n] = t[n + 1] + (s < c);
        }
        // t < 2m: subtract m once if t >= m
        bool ge = t[n] != 0;
        if (!ge) {
            ge = true;
            for (size_t j = n; j-- > 0;) {
                if (t[j] != m_[j]) { ge = t[j] > m_[j]; break; }
            }
        }
        if (ge) {
            LimbT borrow = 0;
            for (size_t j = 0; j < n; ++j) {
                LimbT const d = t[j] - m_[j];
                LimbT const b1 = (t[j] < m_[j]);
                LimbT const d2 = d - borrow;
                LimbT const b2 = (d < borrow);
                t[j] = d2;
                borrow = b1 | b2;
            }
        }
        std::copy(t, t + n, r);
    }

private:
    limb_vector<LimbT> m_;
    limb_vector<LimbT> t_;
    LimbT minv_;
};

template <typename IntegerT>
void check_modulus(IntegerT const& m, char const* name)
{
    if (m <= 0) throw std::invalid_argument(std::string{ "numetron::" } + name + ": the modulus must be positive");
}

} // namespace modular_detail

// The number of bits of |x|: 0 for 0.
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
size_t bit_width(basic_integer<LimbT, N, AllocatorT> const& x)
{
    auto limbs = modular_detail::limbs_of(x);
    if (limbs.empty()) return 0;
    return (limbs.size() - 1) * std::numeric_limits<LimbT>::digits + static_cast<size_t>(std::bit_width(limbs.back()));
}

// Bit i of |x| (bit 0 is the least significant).
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
bool test_bit(basic_integer<LimbT, N, AllocatorT> const& x, size_t i)
{
    constexpr size_t digits = std::numeric_limits<LimbT>::digits;
    basic_integer_view<LimbT> v = x;
    return (v.at(i / digits) >> (i % digits)) & 1;
}

// The non-negative integer of the unsigned big-endian bytes.
template <typename IntegerT = integer>
IntegerT from_bytes_be(std::span<const unsigned char> bytes)
{
    using limb_type = typename modular_detail::integer_traits<IntegerT>::limb_type;
    constexpr size_t limb_bytes = sizeof(limb_type);
    modular_detail::limb_vector<limb_type> limbs((bytes.size() + limb_bytes - 1) / limb_bytes);
    for (size_t i = 0; i < bytes.size(); ++i) {
        size_t const k = bytes.size() - 1 - i; // byte significance
        limbs[k / limb_bytes] |= static_cast<limb_type>(bytes[i]) << (8 * (k % limb_bytes));
    }
    return modular_detail::from_limbs<IntegerT, limb_type>(limbs);
}

// x >= 0 as unsigned big-endian bytes filling `out` (left-padded with zeros). Throws
// std::invalid_argument for a negative x, std::length_error when x does not fit.
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
void to_bytes_be(basic_integer<LimbT, N, AllocatorT> const& x, std::span<unsigned char> out)
{
    if (x < 0) throw std::invalid_argument("numetron::to_bytes_be: negative value");
    if ((bit_width(x) + 7) / 8 > out.size()) throw std::length_error("numetron::to_bytes_be: the value does not fit");
    auto limbs = modular_detail::limbs_of(x);
    constexpr size_t limb_bytes = sizeof(LimbT);
    for (size_t k = 0; k < out.size(); ++k) { // k: byte significance
        size_t const li = k / limb_bytes;
        out[out.size() - 1 - k] = li < limbs.size() ? static_cast<unsigned char>(limbs[li] >> (8 * (k % limb_bytes))) : 0;
    }
}

// x >= 0 as unsigned big-endian bytes, the fewest that hold it (none for 0).
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
std::vector<unsigned char> to_bytes_be(basic_integer<LimbT, N, AllocatorT> const& x)
{
    std::vector<unsigned char> r((bit_width(x) + 7) / 8);
    to_bytes_be(x, std::span<unsigned char>{ r });
    return r;
}

// a mod m in [0, m); m > 0.
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
basic_integer<LimbT, N, AllocatorT> mod(basic_integer<LimbT, N, AllocatorT> const& a, basic_integer<LimbT, N, AllocatorT> const& m)
{
    modular_detail::check_modulus(m, "mod");
    basic_integer<LimbT, N, AllocatorT> r = a % m;
    if (r < 0) r += m;
    return r;
}

// base^exp mod m; exp >= 0, m > 0 (an odd m uses Montgomery multiplication).
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
basic_integer<LimbT, N, AllocatorT> powm(basic_integer<LimbT, N, AllocatorT> const& base,
    basic_integer<LimbT, N, AllocatorT> const& exp, basic_integer<LimbT, N, AllocatorT> const& m)
{
    using integer_t = basic_integer<LimbT, N, AllocatorT>;
    constexpr size_t digits = std::numeric_limits<LimbT>::digits;
    modular_detail::check_modulus(m, "powm");
    if (exp < 0) throw std::invalid_argument("numetron::powm: negative exponent");
    if (m == 1) return integer_t{ 0 };
    integer_t const b = mod(base, m);
    size_t const ebits = bit_width(exp);
    if (!ebits) return integer_t{ 1 };

    if (!test_bit(m, 0)) { // even modulus: square and multiply with division
        integer_t r{ 1 };
        for (size_t i = ebits; i-- > 0;) {
            r = (r * r) % m;
            if (test_bit(exp, i)) r = (r * b) % m;
        }
        return r;
    }

    modular_detail::montgomery<LimbT> mont{ modular_detail::limbs_of(m) };
    size_t const n = mont.size();
    size_t const w = ebits > 671 ? 6 : ebits > 239 ? 5 : ebits > 79 ? 4 : ebits > 23 ? 3 : 1;

    // table[i] = b^i * R mod m
    std::vector<modular_detail::limb_vector<LimbT>> table(size_t{ 1 } << w);
    table[0] = modular_detail::limbs_of((integer_t{ 1 } << static_cast<unsigned>(n * digits)) % m, n);
    table[1] = modular_detail::limbs_of((b << static_cast<unsigned>(n * digits)) % m, n);
    for (size_t i = 2; i < table.size(); ++i) {
        table[i].resize(n);
        mont.mul(table[i].data(), table[i - 1].data(), table[1].data());
    }

    // fixed windows aligned to bit 0, the most significant one possibly shorter
    auto window = [&exp, w](size_t i) {
        size_t idx = 0;
        for (size_t k = w; k-- > 0;) idx = (idx << 1) | (test_bit(exp, i * w + k) ? 1 : 0);
        return idx;
    };
    size_t const windows = (ebits + w - 1) / w;
    modular_detail::limb_vector<LimbT> r = table[window(windows - 1)];
    for (size_t i = windows - 1; i-- > 0;) {
        for (size_t k = 0; k < w; ++k) mont.mul(r.data(), r.data(), r.data());
        if (size_t idx = window(i)) mont.mul(r.data(), r.data(), table[idx].data());
    }
    // out of Montgomery form: r * 1 / R
    modular_detail::limb_vector<LimbT> one(n, LimbT{ 0 });
    one[0] = 1;
    mont.mul(r.data(), r.data(), one.data());
    return modular_detail::from_limbs<integer_t, LimbT>(r);
}

// The inverse of a modulo m (m > 0), in [0, m): none when gcd(a, m) != 1.
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT>
std::optional<basic_integer<LimbT, N, AllocatorT>> invert(basic_integer<LimbT, N, AllocatorT> const& a, basic_integer<LimbT, N, AllocatorT> const& m)
{
    using integer_t = basic_integer<LimbT, N, AllocatorT>;
    modular_detail::check_modulus(m, "invert");
    if (m == 1) return integer_t{ 0 };
    // extended Euclid on (m, a mod m): old_s * a = old_r (mod m)
    integer_t old_r = mod(a, m), r = m;
    integer_t old_s{ 1 }, s{ 0 };
    while (r != 0) {
        integer_t q = old_r / r;
        integer_t t = old_r - q * r; old_r = std::move(r); r = std::move(t);
        t = old_s - q * s; old_s = std::move(s); s = std::move(t);
    }
    if (old_r != 1) return std::nullopt;
    return mod(old_s, m);
}

// A uniform random integer in [0, bound); bound > 0. Rejection sampling over bit_width(bound) bits.
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT, std::uniform_random_bit_generator GeneratorT>
basic_integer<LimbT, N, AllocatorT> random_below(basic_integer<LimbT, N, AllocatorT> const& bound, GeneratorT& g)
{
    using integer_t = basic_integer<LimbT, N, AllocatorT>;
    constexpr size_t digits = std::numeric_limits<LimbT>::digits;
    if (bound <= 0) throw std::invalid_argument("numetron::random_below: the bound must be positive");
    size_t const bits = bit_width(bound);
    size_t const n = (bits + digits - 1) / digits;
    std::uniform_int_distribution<LimbT> limb_dist{ 0, (std::numeric_limits<LimbT>::max)() };
    modular_detail::limb_vector<LimbT> limbs(n);
    for (;;) {
        for (auto& l : limbs) l = limb_dist(g);
        if (bits % digits) limbs.back() &= (LimbT(1) << (bits % digits)) - 1;
        integer_t r = modular_detail::from_limbs<integer_t, LimbT>(limbs);
        if (r < bound) return r;
    }
}

// Whether n is probably prime: trial division by the small primes, then `rounds` Miller-Rabin
// rounds with random bases from g (the probability a composite passes is at most 4^-rounds).
template <std::unsigned_integral LimbT, size_t N, typename AllocatorT, std::uniform_random_bit_generator GeneratorT>
bool is_probable_prime(basic_integer<LimbT, N, AllocatorT> const& n, int rounds, GeneratorT& g)
{
    using integer_t = basic_integer<LimbT, N, AllocatorT>;
    if (n < 2) return false;
    static constexpr unsigned small_primes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
        101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
        211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317,
        331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443,
        449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577,
        587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701,
        709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827, 829, 839,
        853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983,
        991, 997 };
    for (unsigned p : small_primes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    if (n < 997 * 997) return true;

    integer_t const n1 = n - 1;
    size_t s = 0;
    while (!test_bit(n1, s)) ++s;
    integer_t const d = n1 >> static_cast<unsigned>(s);
    integer_t const n3 = n - 3;
    for (int i = 0; i < rounds; ++i) {
        integer_t const a = random_below(n3, g) + 2; // [2, n - 2]
        integer_t x = powm(a, d, n);
        if (x == 1 || x == n1) continue;
        bool composite = true;
        for (size_t k = 1; k < s; ++k) {
            x = (x * x) % n;
            if (x == n1) { composite = false; break; }
            if (x == 1) break;
        }
        if (composite) return false;
    }
    return true;
}

}
