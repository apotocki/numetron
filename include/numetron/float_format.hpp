// Numetron — Compile-time and runtime arbitrary-precision arithmetic
// (c) 2025 Alexander Pototskiy
// Licensed under the MIT License. See LICENSE file for details.

#pragma once
#include <cstdint>
#include <cmath>
#include <string>
#include <algorithm>
#include <bit>
#include <limits>
#include <concepts>
#include <optional>
#include <string_view>

#include "float16.hpp"
#include "decimal_view.hpp"
#include "basic_integer.hpp"

// Text forms of IEEE 754 binary16 / binary32 / binary64 values that are the same on every platform (unlike printf's
// "%a" / "%g", whose output differs between C runtimes, and which have no float16 at all):
// - to_hex_float_string: the C99 "%a" form built from the bits;
// - to_general_string: "%g"-like - the shortest round-trip decimal (Dragonbox, basic_decimal_view) laid out plain for
//   a decimal exponent in [min_exp, max_exp], otherwise in scientific notation.
// Non-finite values are "inf", "-inf" and "NaN" in both (Rust's spelling).
// And back: float_bits_from_string / from_general_string - a decimal text to the value, correctly rounded (no C runtime's
// strtod / from_chars: their availability and results differ between the platforms, and they have no float16).
// float_bits_from_hex_string - the "%a" text to the value, rounded the same way.

namespace numetron {

namespace detail {

inline std::string non_finite_float_string(bool negative, bool nan)
{
    if (nan) return "NaN";
    return negative ? "-inf" : "inf";
}

// "%a" of a binary floating value given by its bits and its exponent / mantissa field widths: "0x1.<mantissa>p<exp>",
// the mantissa's hex digits without the trailing zeros (none - no point: "0x1p+3"); a subnormal "0x0.<mantissa>p<min exp>";
// a zero "0x0p+0". The digits are upper case if `uppercase`, "0x" and "p" are always lower case.
inline std::string hex_float_string_from_bits(uint64_t bits, int exp_bits, int mant_bits, bool uppercase)
{
    int const total = 1 + exp_bits + mant_bits;
    bool const negative = ((bits >> (total - 1)) & 1) != 0;
    uint64_t const exp_max = (uint64_t{ 1 } << exp_bits) - 1;
    uint64_t const exp = (bits >> mant_bits) & exp_max;
    uint64_t const mant = bits & ((uint64_t{ 1 } << mant_bits) - 1);
    if (exp == exp_max) return non_finite_float_string(negative, mant != 0);

    std::string result = negative ? "-" : "";
    if (!exp && !mant) return result + "0x0p+0";

    int const bias = (1 << (exp_bits - 1)) - 1;
    int const hex_digits = (mant_bits + 3) / 4;
    uint64_t m = mant << (4 * hex_digits - mant_bits);
    char const* const digits = uppercase ? "0123456789ABCDEF" : "0123456789abcdef";
    std::string frac(static_cast<size_t>(hex_digits), '0');
    for (int i = hex_digits - 1; i >= 0; --i, m >>= 4) {
        frac[static_cast<size_t>(i)] = digits[m & 0xF];
    }
    while (!frac.empty() && frac.back() == '0') frac.pop_back();

    int64_t const e = exp ? static_cast<int64_t>(exp) - bias : 1 - bias;
    result += exp ? "0x1" : "0x0";
    if (!frac.empty()) {
        result.push_back('.');
        result += frac;
    }
    result.push_back('p');
    result.push_back(e < 0 ? '-' : '+');
    result += std::to_string(e < 0 ? -e : e);
    return result;
}

}

inline std::string to_hex_float_string(float16 value, bool uppercase = true)
{
    return detail::hex_float_string_from_bits(value.to_bits(), 5, 10, uppercase);
}

inline std::string to_hex_float_string(float value, bool uppercase = true)
{
    return detail::hex_float_string_from_bits(std::bit_cast<uint32_t>(value), 8, 23, uppercase);
}

inline std::string to_hex_float_string(double value, bool uppercase = true)
{
    return detail::hex_float_string_from_bits(std::bit_cast<uint64_t>(value), 11, 52, uppercase);
}

// A decimal laid out as "%g" does, but with all its digits (no precision cut): plain ("1500.0", "0.00015", an integral
// value keeps ".0") when the decimal exponent of its first significant digit is in [min_exp, max_exp], otherwise
// scientific ("1.5e+20", "1e-7"). Zero is "0.0".
template <std::unsigned_integral LimbT>
std::string to_general_string(basic_decimal_view<LimbT> const& value, int64_t min_exp = -5, int64_t max_exp = 15)
{
    std::string digits;
    bool reversed = false;
    value.significand().with_limbs([&digits, &reversed](std::span<const LimbT> sp, int) { to_string(sp, std::back_inserter(digits), reversed); });
    if (reversed) std::reverse(digits.begin(), digits.end());

    // value = digits * 10^e; the trailing zeros moved into the exponent
    int64_t e = static_cast<int64_t>(value.exponent());
    size_t begin = digits.find_first_not_of('0');
    if (begin == std::string::npos) return "0.0";
    digits.erase(0, begin);
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
        ++e;
    }

    std::string result = value.sgn() < 0 ? "-" : "";
    int64_t const n = static_cast<int64_t>(digits.size());
    int64_t const x = n - 1 + e; // digits[0].digits[1..] * 10^x
    if (x >= min_exp && x <= max_exp) {
        if (x < 0) {
            result += "0.";
            result.append(static_cast<size_t>(-x - 1), '0');
            result += digits;
        } else if (n <= x + 1) {
            result += digits;
            result.append(static_cast<size_t>(x + 1 - n), '0');
            result += ".0";
        } else {
            result.append(digits, 0, static_cast<size_t>(x + 1));
            result.push_back('.');
            result.append(digits, static_cast<size_t>(x + 1));
        }
        return result;
    }
    result.push_back(digits[0]);
    if (n > 1) {
        result.push_back('.');
        result.append(digits, 1);
    }
    result.push_back('e');
    result.push_back(x < 0 ? '-' : '+');
    result += std::to_string(x < 0 ? -x : x);
    return result;
}

// The shortest round-trip decimal of a float value as to_general_string lays it out; a negative zero is "-0.0".
// float16: `mode` as basic_decimal_view's (decimal_view.hpp): widened - the shortest of the value widened to double, i.e.
// its exact value ("65504", but 0.1 is "0.0999755859375"); native - the fewest digits reading back to the same float16
// ("0.1", but 65504 is "65500"). float: native resolution.
inline std::string to_general_string(float16 value, decimal_shortest_mode mode = decimal_shortest_mode::widened, int64_t min_exp = -5, int64_t max_exp = 15)
{
    uint16_t const bits = value.to_bits();
    bool const negative = (bits & 0x8000) != 0;
    if (!value.is_finit()) return detail::non_finite_float_string(negative, (bits & 0x3FF) != 0);
    if ((bits & 0x7FFF) == 0) return negative ? "-0.0" : "0.0";
    return to_general_string(decimal_view{ value, mode }, min_exp, max_exp);
}

template <std::floating_point T>
requires(std::is_same_v<T, float> || std::is_same_v<T, double>)
inline std::string to_general_string(T value, int64_t min_exp = -5, int64_t max_exp = 15)
{
    if (!std::isfinite(value)) return detail::non_finite_float_string(std::signbit(value), std::isnan(value));
    if (value == T{ 0 }) return std::signbit(value) ? "-0.0" : "0.0";
    return to_general_string(decimal_view{ value }, min_exp, max_exp);
}

namespace detail {

// the count of significant bits of a non-negative integer (0 for 0)
template <std::unsigned_integral LimbT>
inline size_t bit_width(basic_integer_view<LimbT> v) noexcept
{
    size_t const sz = v.size();
    if (!sz) return 0;
    return (sz - 1) * std::numeric_limits<LimbT>::digits + static_cast<size_t>(std::bit_width(v.at(sz - 1)));
}

inline bool equals_ignoring_case(std::string_view a, std::string_view lower) noexcept
{
    if (a.size() != lower.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char c = a[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != lower[i]) return false;
    }
    return true;
}

}

// The bits of the IEEE 754 binary value (exp_bits / mant_bits: its field widths, 5 / 10 for binary16, 8 / 23, 11 / 52) of
// a decimal text, rounded to nearest, ties to even. The text (surrounding spaces ignored): [+|-] digits [. [digits]] |
// [+|-] . digits, then [e|E [+|-] digits]; or [+|-] inf | infinity | nan in any case (to_general_string's "inf", "-inf",
// "NaN" read back; a NaN is the quiet one, its sign kept). nullopt - not such a text, or a finite value rounding beyond
// the type's largest one: an input error, not an infinity. A value below the least subnormal rounds to a signed zero.
inline std::optional<uint64_t> float_bits_from_string(std::string_view text, int exp_bits, int mant_bits)
{
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);

    bool negative = false;
    if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
        negative = text.front() == '-';
        text.remove_prefix(1);
    }
    uint64_t const sign_bit = uint64_t{ negative ? 1u : 0u } << (exp_bits + mant_bits);
    uint64_t const exp_all_ones = (uint64_t{ 1 } << exp_bits) - 1;
    if (detail::equals_ignoring_case(text, "inf") || detail::equals_ignoring_case(text, "infinity")) {
        return sign_bit | (exp_all_ones << mant_bits);
    }
    if (detail::equals_ignoring_case(text, "nan")) {
        return sign_bit | (exp_all_ones << mant_bits) | (uint64_t{ 1 } << (mant_bits - 1));
    }

    // the digits (the integer and the fraction parts), the decimal exponent of the last one
    std::string digits;
    int64_t dec_exp = 0;
    size_t pos = 0, int_digits = 0, frac_digits = 0;
    for (; pos < text.size() && text[pos] >= '0' && text[pos] <= '9'; ++pos, ++int_digits) digits.push_back(text[pos]);
    if (pos < text.size() && text[pos] == '.') {
        for (++pos; pos < text.size() && text[pos] >= '0' && text[pos] <= '9'; ++pos, ++frac_digits) digits.push_back(text[pos]);
    }
    if (!int_digits && !frac_digits) return std::nullopt;
    if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
        ++pos;
        bool exp_negative = false;
        if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) exp_negative = text[pos++] == '-';
        size_t const exp_begin = pos;
        int64_t e = 0;
        for (; pos < text.size() && text[pos] >= '0' && text[pos] <= '9'; ++pos) {
            if (e < 1000000) e = e * 10 + (text[pos] - '0'); // further on the value is a zero or too large anyway
        }
        if (pos == exp_begin) return std::nullopt;
        dec_exp = exp_negative ? -e : e;
    }
    if (pos != text.size()) return std::nullopt;
    dec_exp -= static_cast<int64_t>(frac_digits);

    // the significant digits only
    size_t first = digits.find_first_not_of('0');
    if (first == std::string::npos) return sign_bit; // a zero
    size_t last = digits.find_last_not_of('0');
    dec_exp += static_cast<int64_t>(digits.size() - 1 - last);
    digits = digits.substr(first, last - first + 1);
    // 800 digits decide the rounding of every binary64 (a tie needs at most 767); the rest only tells it isn't a tie
    if (digits.size() > 800) {
        bool const more = digits.find_first_not_of('0', 800) != std::string::npos;
        dec_exp += static_cast<int64_t>(digits.size() - 800);
        digits.resize(800);
        if (more) { digits.push_back('1'); --dec_exp; }
    }

    // the decimal order: binary64's largest is below 1e309, its least subnormal above 1e-324 (the narrower types are
    // within that), so beyond these the result is known without the big numbers
    int64_t const order = static_cast<int64_t>(digits.size()) + dec_exp; // 10^(order - 1) <= value < 10^order
    if (order > 310) return std::nullopt;
    if (order < -330) return sign_bit;

    using bigint_t = basic_integer<uint64_t, 1>;
    bigint_t num{ std::string_view{ digits }, 10 };
    bigint_t den{ 1 };
    if (dec_exp >= 0) num = num * pow(bigint_t{ 10 }, static_cast<unsigned int>(dec_exp));
    else den = pow(bigint_t{ 10 }, static_cast<unsigned int>(-dec_exp));

    // e2 = floor(log2(num / den))
    int64_t e2 = static_cast<int64_t>(detail::bit_width<uint64_t>(num)) - static_cast<int64_t>(detail::bit_width<uint64_t>(den));
    bool const ge = e2 >= 0 ? num >= (den << static_cast<size_t>(e2)) : (num << static_cast<size_t>(-e2)) >= den;
    if (!ge) --e2;

    int const p = mant_bits + 1; // the precision with the hidden bit
    int64_t const bias = (int64_t{ 1 } << (exp_bits - 1)) - 1;
    int64_t const emin = 1 - bias;
    int64_t lsb = (std::max)(e2, emin) - (p - 1); // the weight of the result's last bit: a subnormal keeps emin's

    bigint_t a = num, b = den;
    if (lsb >= 0) b = b << static_cast<size_t>(lsb);
    else a = a << static_cast<size_t>(-lsb);
    bigint_t q = a / b;
    bigint_t const r2 = (a - q * b) << 1u;
    uint64_t qv = static_cast<uint64_t>(q); // at most p bits
    if (r2 > b || (r2 == b && (qv & 1))) ++qv; // to nearest, ties to even
    if (qv == (uint64_t{ 1 } << p)) { qv >>= 1; ++lsb; }

    uint64_t const hidden = uint64_t{ 1 } << (p - 1);
    uint64_t exp_field = 0, mant = qv;
    if (qv >= hidden) { // a normal one (a subnormal rounded up to the least normal too)
        exp_field = static_cast<uint64_t>(lsb + (p - 1) + bias);
        mant = qv - hidden;
    }
    if (exp_field >= exp_all_ones) return std::nullopt; // beyond the largest finite
    return sign_bit | (exp_field << mant_bits) | mant;
}

// The bits of the IEEE 754 binary value (exp_bits / mant_bits as float_bits_from_string's) of a hexadecimal text - the
// C99 "%a" form to_hex_float_string writes, read back - rounded to nearest, ties to even (more hex digits than the type
// keeps). The text (surrounding spaces ignored): [+|-] [0x|0X] hexdigits [. [hexdigits]] | [+|-] [0x|0X] . hexdigits,
// then [p|P [+|-] digits] (a binary exponent, decimal; none - 0); or [+|-] inf | infinity | nan in any case, as
// float_bits_from_string. nullopt - not such a text, or a finite value rounding beyond the type's largest one. A value
// below the least subnormal rounds to a signed zero.
inline std::optional<uint64_t> float_bits_from_hex_string(std::string_view text, int exp_bits, int mant_bits)
{
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);

    bool negative = false;
    if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
        negative = text.front() == '-';
        text.remove_prefix(1);
    }
    uint64_t const sign_bit = uint64_t{ negative ? 1u : 0u } << (exp_bits + mant_bits);
    uint64_t const exp_all_ones = (uint64_t{ 1 } << exp_bits) - 1;
    if (detail::equals_ignoring_case(text, "inf") || detail::equals_ignoring_case(text, "infinity")) {
        return sign_bit | (exp_all_ones << mant_bits);
    }
    if (detail::equals_ignoring_case(text, "nan")) {
        return sign_bit | (exp_all_ones << mant_bits) | (uint64_t{ 1 } << (mant_bits - 1));
    }
    if (text.size() >= 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) text.remove_prefix(2);

    auto hex_digit = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };

    // value = m * 2^e2: the digits while m has room for the next one (below 2^60), the rest only tell whether something
    // nonzero was cut (sticky: the rounding knows it isn't a tie)
    uint64_t m = 0;
    int64_t e2 = 0;
    bool sticky = false;
    size_t pos = 0, int_digits = 0, frac_digits = 0;
    for (int d; pos < text.size() && (d = hex_digit(text[pos])) >= 0; ++pos, ++int_digits) {
        if (m < (uint64_t{ 1 } << 60)) m = m * 16 + static_cast<uint64_t>(d);
        else { e2 += 4; sticky = sticky || d; }
    }
    if (pos < text.size() && text[pos] == '.') {
        ++pos;
        for (int d; pos < text.size() && (d = hex_digit(text[pos])) >= 0; ++pos, ++frac_digits) {
            if (m < (uint64_t{ 1 } << 60)) { m = m * 16 + static_cast<uint64_t>(d); e2 -= 4; }
            else sticky = sticky || d;
        }
    }
    if (!int_digits && !frac_digits) return std::nullopt;
    if (pos < text.size() && (text[pos] == 'p' || text[pos] == 'P')) {
        ++pos;
        bool exp_negative = false;
        if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) exp_negative = text[pos++] == '-';
        size_t const exp_begin = pos;
        int64_t e = 0;
        for (; pos < text.size() && text[pos] >= '0' && text[pos] <= '9'; ++pos) {
            if (e < 1000000) e = e * 10 + (text[pos] - '0'); // further on the value is a zero or too large anyway
        }
        if (pos == exp_begin) return std::nullopt;
        e2 += exp_negative ? -e : e;
    }
    if (pos != text.size()) return std::nullopt;
    if (!m) return sign_bit; // a zero

    int const p = mant_bits + 1; // the precision with the hidden bit
    int64_t const bias = (int64_t{ 1 } << (exp_bits - 1)) - 1;
    int64_t const emin = 1 - bias;
    int64_t const top = e2 + static_cast<int64_t>(std::bit_width(m)) - 1; // 2^top <= value < 2^(top + 1)
    if (top > bias) return std::nullopt; // at least 2^(emax + 1)
    int64_t lsb = (std::max)(top, emin) - (p - 1); // the weight of the result's last bit: a subnormal keeps emin's

    uint64_t qv;
    int64_t const shift = lsb - e2;
    if (shift <= 0) {
        qv = m << static_cast<unsigned>(-shift); // exact: at most p bits
    } else if (shift > 64) {
        qv = 0; // below half of the last bit: m < 2^64 <= 2^(shift - 1)
    } else {
        uint64_t const mask = shift == 64 ? ~uint64_t{ 0 } : (uint64_t{ 1 } << shift) - 1;
        uint64_t const rem = m & mask, half = uint64_t{ 1 } << (shift - 1);
        qv = shift == 64 ? 0 : m >> shift;
        if (rem > half || (rem == half && (sticky || (qv & 1)))) ++qv; // to nearest, ties to even
    }
    if (qv == (uint64_t{ 1 } << p)) { qv >>= 1; ++lsb; }

    uint64_t const hidden = uint64_t{ 1 } << (p - 1);
    uint64_t exp_field = 0, mant = qv;
    if (qv >= hidden) { // a normal one (a subnormal rounded up to the least normal too)
        exp_field = static_cast<uint64_t>(lsb + (p - 1) + bias);
        mant = qv - hidden;
    }
    if (exp_field >= exp_all_ones) return std::nullopt; // beyond the largest finite
    return sign_bit | (exp_field << mant_bits) | mant;
}

// float_bits_from_string as a value of the type
template <typename T>
requires(std::is_same_v<T, float16> || std::is_same_v<T, float> || std::is_same_v<T, double>)
inline std::optional<T> from_general_string(std::string_view text)
{
    if constexpr (std::is_same_v<T, float16>) {
        auto bits = float_bits_from_string(text, 5, 10);
        if (!bits) return std::nullopt;
        return float16::from_bits(static_cast<uint16_t>(*bits));
    } else if constexpr (std::is_same_v<T, float>) {
        auto bits = float_bits_from_string(text, 8, 23);
        if (!bits) return std::nullopt;
        return std::bit_cast<float>(static_cast<uint32_t>(*bits));
    } else {
        auto bits = float_bits_from_string(text, 11, 52);
        if (!bits) return std::nullopt;
        return std::bit_cast<double>(*bits);
    }
}

// float_bits_from_hex_string as a value of the type
template <typename T>
requires(std::is_same_v<T, float16> || std::is_same_v<T, float> || std::is_same_v<T, double>)
inline std::optional<T> from_hex_float_string(std::string_view text)
{
    if constexpr (std::is_same_v<T, float16>) {
        auto bits = float_bits_from_hex_string(text, 5, 10);
        if (!bits) return std::nullopt;
        return float16::from_bits(static_cast<uint16_t>(*bits));
    } else if constexpr (std::is_same_v<T, float>) {
        auto bits = float_bits_from_hex_string(text, 8, 23);
        if (!bits) return std::nullopt;
        return std::bit_cast<float>(static_cast<uint32_t>(*bits));
    } else {
        auto bits = float_bits_from_hex_string(text, 11, 52);
        if (!bits) return std::nullopt;
        return std::bit_cast<double>(*bits);
    }
}

}
